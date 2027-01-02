"""PathFactory schedules, correspondence, and analytic sweep normals."""

import ast
import math
import shutil
import subprocess

import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer

from analytic_extrude_test import _normals_at, _render, _ring, _triangle_set

from pythonopenscad.path import (
    Contour, CubicBezier, EllipticalArc, Line, Path, PathFactory, PathFactoryLayer, SourceAddress,
    SourceSegment,
)


class VariableSection(PathFactory):
    def __init__(self, extent=8, schedule=(0., .25, .5, .75, 1.)):
        self.extent = extent
        self.schedule = schedule

    def samples(self):
        return iter(self.schedule)

    def position(self, r):
        return self.extent * r

    def radius(self, r):
        return 2 + .3 * math.sin(math.tau * r)

    def segment_id(self, name, r):
        return name

    def layer(self, r):
        radius = self.radius(r)
        curve = EllipticalArc(6 + 0j, radius, radius * 1j, 0., math.pi)
        segments = tuple(SourceSegment.from_curve(self.segment_id(name, r), shape)
                         for name, shape in (("arc", curve), ("base", Line(curve.end, curve.start))))
        tol = .05 if r < .5 else .001
        return PathFactoryLayer(self.position(r), Path((Contour(segments),), tolerance=tol))

    def derivative(self, r, address):
        radius_prime = .3 * math.tau * math.cos(math.tau * r)
        if address.segment_id == self.segment_id("arc", r):
            theta = math.pi * address.t
            return radius_prime * math.cos(theta), radius_prime * math.sin(theta), self.extent
        return radius_prime * (2 * address.t - 1), 0., self.extent

    def boundaries(self, r):
        return {"crease": SourceAddress(self.segment_id("arc", r), 0., "right")}


class ClosedCurve(PathFactory):
    """Each outline is one closed curve, so its first and last addresses share a vertex."""

    def __init__(self, extent, pointed):
        self.extent = extent
        self.pointed = pointed

    def samples(self):
        return (0., .25, .5, .75, 1.)

    def stretch(self, r):
        return 1 + .3 * math.sin(math.tau * r), .6 * math.pi * math.cos(math.tau * r)

    def controls(self, sx, sy):
        return [x * sx + y * sy * 1j for x, y in ((-2, 0), (4, -5), (4, 5), (-2, 0))]

    def layer(self, r):
        s, _ = self.stretch(r)
        if self.pointed:
            curve = CubicBezier(*(6 + c for c in self.controls(s, 1 / s)))
        else:
            curve = EllipticalArc(6 + 0j, complex(2 * s), 3j / s, 0., math.tau)
        # Different tolerances give neighbouring layers different numbers of points.
        path = Path((Contour((SourceSegment.from_curve("only", curve),)),), tolerance=.05 if r < .5 else .002)
        return PathFactoryLayer(self.extent * r, path)

    def derivative(self, r, address):
        s, ds = self.stretch(r)
        sx, sy = ds, -ds / s**2
        if self.pointed:
            (x, y), = CubicBezier(*self.controls(sx, sy)).evaluate([address.t])
            return x, y, self.extent
        angle = math.tau * address.t
        return 2 * sx * math.cos(angle), 3 * sy * math.sin(angle), self.extent

    def seam(self, r, end):
        """Vertex, tangent and velocity of the curve's start (end=0) or end (end=1)."""
        curve = self.layer(r).outline.contours[0].segments[0].spans[0].curve
        (point,), (tangent,) = curve.evaluate([float(end)], direction="tangent")
        return point, tangent, self.derivative(r, SourceAddress("only", float(end)))


@pytest.mark.parametrize("rotational", [False, True])
@pytest.mark.parametrize("extent", [60, -60])
@pytest.mark.parametrize("pointed", [False, True])
def test_single_closed_curve_has_exact_normals_on_each_side_of_its_ends(pointed, extent, rotational):
    factory = ClosedCurve(extent, pointed)
    model = p.Rotate_Extrude(path=factory, _fn=72) if rotational else p.Linear_Extrude(path=factory)
    _, corners = _render(model)
    sides = {0: 0, 1: 0}
    for r in factory.samples():
        angle = math.radians(extent * r) if rotational else 0.
        radial, around = [math.cos(angle), math.sin(angle), 0.], [-math.sin(angle), math.cos(angle), 0.]
        across, up = (radial, [0., 0., 1.]) if rotational else ([1., 0., 0.], [0., 1., 0.])
        along = around if rotational else [0., 0., 1.]
        across, up, along = map(np.array, (across, up, along))
        expected = {}
        for end in sides:
            (x, y), (tx, ty), (dx, dy, step) = factory.seam(r, end)
            point = x * across + y * up + (0. if rotational else extent * r) * along
            sweep = dx * across + dy * up + (x * math.radians(step) if rotational else step) * along
            normal = np.cross(tx * across + ty * up, sweep)
            normal /= np.linalg.norm(normal) * np.sign(normal @ (ty * across - tx * up))
            expected[end] = normal
        if pointed:
            assert expected[0] @ expected[1] < .5
        else:
            np.testing.assert_allclose(expected[0], expected[1], atol=1e-12)
        at_seam = np.all(np.isclose(corners[..., :3], point, atol=1e-8), axis=-1)
        for triangle, mask in zip(corners[at_seam.any(axis=1)], at_seam[at_seam.any(axis=1)]):
            if abs(triangle[mask, 3:6] @ along).max() > 1 - 1e-9:
                continue  # an end cap
            # The curve starts upwards on an ellipse, and downwards on the pointed outline.
            height = ((triangle[:, :3] - point) @ up).sum()
            end = int((height > 0) == pointed)
            np.testing.assert_allclose(triangle[mask, 3:6][0], expected[end], atol=1e-7)
            sides[end] += 1
    assert min(sides.values()) >= 4


@pytest.mark.parametrize("extent", [8, -8])
def test_linear_factory_variable_density_preserves_crease_and_exact_normals(extent):
    factory = VariableSection(extent)
    coarse = factory.layer(0.).outline.offset(0).sample()[0][0]
    fine = factory.layer(.5).outline.offset(0).sample()[0][0]
    assert len(coarse) < len(fine)
    model = p.Linear_Extrude(path=factory, center=True)
    solid, corners = _render(model)
    assert model.height == extent
    assert solid.bounding_box()[2::3] == (-4, 4)
    target = (8., 0., 0.)
    normal = np.array([1., 0., .3 * math.tau / extent])
    normal /= np.linalg.norm(normal)
    normals = _normals_at(corners, target)
    assert any(np.allclose(n, normal, atol=1e-8) for n in normals)
    assert any(np.allclose(n, [0., -1., 0.], atol=1e-8) for n in normals)

    script = ast.parse(model.dumps()).body[0].value
    values = {arg.arg: ast.literal_eval(arg.value) for arg in script.keywords}
    assert _triangle_set(np.asarray(values["points"])[values["faces"]], 11) == (
        _triangle_set(corners[..., :3], 11)
    )


@pytest.mark.parametrize("extent", [120, 360, -360])
def test_rotational_factory_seam_and_exact_varying_normals(extent):
    factory = VariableSection(extent)
    model = p.Rotate_Extrude(path=factory)
    solid, corners = _render(model)
    assert model.angle == extent
    radius = factory.radius(.5)
    angle = math.radians(extent * .5)
    radial = np.array([math.cos(angle), math.sin(angle), 0.])
    orbital = np.array([-radial[1], radial[0], 0.])
    point = (6 + radius) * radial
    derivative = -.3 * math.tau
    axial_rate = math.radians(extent) * (6 + radius)
    wall = radial - (derivative / axial_rate) * orbital
    wall /= np.linalg.norm(wall)
    normals = _normals_at(corners, point)
    assert any(np.allclose(n, wall, atol=1e-8) for n in normals)
    assert any(np.allclose(n, [0., 0., -1.], atol=1e-8) for n in normals)
    if abs(extent) == 360:
        assert solid.genus() == 1


def test_named_crease_pins_when_curve_ids_change_and_unknown_derivative_falls_back():
    class Renamed(VariableSection):
        def segment_id(self, name, r):
            return f"{name}-{r}"

        def derivative(self, r, address):
            return None

    factory = Renamed(schedule=(0., .5, 1.))
    _, corners = _render(p.Linear_Extrude(path=factory))
    positions = np.unique(corners[..., 2])
    assert len(positions) >= len(factory.schedule)
    assert set(map(factory.position, factory.schedule)) <= set(positions)
    parameters = positions / factory.extent
    for a, b in zip(parameters, parameters[1:]):
        endpoints = np.array([[6 + factory.radius(r), 0., factory.position(r)] for r in (a, b)])
        matches = np.all(np.isclose(corners[:, :, None, :3], endpoints[None, None]), axis=-1)
        assert matches.any(axis=1).all(axis=1).any()
    vertices = corners[..., :3]
    faces = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    faces /= np.linalg.norm(faces, axis=1)[:, None]
    np.testing.assert_allclose(corners[..., 3:6], np.repeat(faces[:, None], 3, axis=1), atol=1e-8)


class Nested(VariableSection):
    def __init__(self, move_hole=False):
        super().__init__()
        self.move_hole = move_hole

    def layer(self, r):
        x = 7. if self.move_hole and r >= .5 else 2.
        outer = _ring("outer", (0j, 6 + 0j, 6 + 6j, 6j))
        hole = _ring("hole", (x + 2j, x + 1 + 2j, x + 1 + 3j, x + 3j))
        rings = (outer, hole) if r < .5 else (hole, outer)
        return PathFactoryLayer(self.position(r), Path(rings),
                                {"shell": SourceAddress("outer-0", .5),
                                 "opening": SourceAddress("hole-0", .5)})

    def boundaries(self, r):
        return {}

    def derivative(self, r, address):
        return 0., 0., self.extent


def test_named_contours_allow_reordering_and_require_fixed_nesting():
    solid, corners = _render(p.Linear_Extrude(path=Nested()))
    assert solid.genus() == 1
    assert solid.volume() == pytest.approx(8 * 35)
    np.testing.assert_allclose(_normals_at(corners, [2., 2., 0.]), [[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    with pytest.raises(ValueError, match="changes parent|check for discontinuities"):
        p.Linear_Extrude(path=Nested(move_hole=True)).dumps()


@pytest.mark.parametrize("schedule", [(0, .5), (.25, 1), (0, .5, .5, 1)])
def test_invalid_factory_schedule(schedule):
    with pytest.raises(ValueError, match="samples must strictly increase"):
        p.Linear_Extrude(path=VariableSection(schedule=schedule)).dumps()


def test_invalid_factory_features_and_endpoints():
    class InvalidFeature(VariableSection):
        def boundaries(self, r):
            return {"absent": SourceAddress("unknown", .5)}

    with pytest.raises(ValueError, match="Unknown PathFactory address"):
        p.Linear_Extrude(path=InvalidFeature()).dumps()
    with pytest.raises(ValueError, match="conflicts with explicit"):
        p.Linear_Extrude(path=VariableSection(), height=7)
    profile = p.ExtrusionProfile((SourceSegment.from_curve("wall", Line(0j, 8j)),))
    with pytest.raises(ValueError, match="cannot be combined"):
        p.Linear_Extrude(path=VariableSection(), profile=profile)

    class OpenSeam(VariableSection):
        def radius(self, r):
            return 2 + r

    with pytest.raises(ValueError, match="outlines at the seam"):
        p.Rotate_Extrude(path=OpenSeam(360)).dumps()

    class NamedSeam(VariableSection):
        def boundaries(self, r):
            return {"crease": SourceAddress("arc", .25 if r == 1 else 0.)}

    with pytest.raises(ValueError, match="features at the seam"):
        p.Rotate_Extrude(path=NamedSeam(360)).dumps()


def test_rotational_factory_refines_large_steps_and_rejects_axis_contact():
    solid, _ = _render(p.Rotate_Extrude(path=VariableSection(360, (0., .5, .75, 1.))))
    assert solid.genus() == 1

    class CrossAxis(VariableSection):
        def radius(self, r):
            return 6. + r

    with pytest.raises(ValueError, match="strictly on one side"):
        p.Rotate_Extrude(path=CrossAxis(120)).dumps()


def test_full_turn_keeps_both_one_sided_seam_derivatives():
    class SeamCrease(VariableSection):
        def radius(self, r):
            return 2 + .5 * r * (1 - r)

        def derivative(self, r, address):
            rate = .5 * (1 - 2 * r)
            if address.segment_id == "arc":
                t = math.pi * address.t
                return rate * math.cos(t), rate * math.sin(t), self.extent
            return rate * (2 * address.t - 1), 0., self.extent

    _, corners = _render(p.Rotate_Extrude(path=SeamCrease(360)))
    normals = _normals_at(corners, [8., 0., 0.])
    for sign in (-1, 1):
        expected = np.array([1., sign * .5 / (8 * math.tau), 0.])
        expected /= np.linalg.norm(expected)
        assert any(np.allclose(normal, expected, atol=1e-8) for normal in normals)


def test_linear_factory_twist_and_taper_use_physical_height_with_explicit_slices():
    class QuadraticHeight(VariableSection):
        def position(self, r):
            return self.extent * r**2

        def derivative(self, r, address):
            x, y, _ = super().derivative(r, address)
            return x, y, 2 * self.extent * r

    factory = QuadraticHeight(schedule=(0., .3, .5, 1.))
    model = p.Linear_Extrude(path=factory, slices=10, twist=35,
                             scale=(1.25, .75), center=True)
    _, corners = _render(model)

    def surface(r, t):
        fraction = r**2
        xy = (6 + factory.radius(r) * np.exp(1j * math.pi * t))
        xy *= np.exp(-1j * np.radians(35) * fraction)
        return np.array([xy.real * (1 + .25 * fraction),
                         xy.imag * (1 - .25 * fraction), 8 * fraction - 4])

    step = 1e-5
    dt = surface(.5, step) - surface(.5, -step)
    dr = surface(.5 + step, 0.) - surface(.5 - step, 0.)
    normal = np.cross(dt, dr)
    normal /= np.linalg.norm(normal)
    assert any(np.allclose(n, normal, atol=1e-8) for n in _normals_at(corners, surface(.5, 0.)))


def test_offset_boundary_layers_retain_join_address_and_use_its_derivative():
    from pythonopenscad.path import JoinAddress

    class VariableOffset(VariableSection):
        def layer(self, r):
            outline = Path((_ring("box", (2 + 0j, 5 + 0j, 5 + 3j, 2 + 3j)),), tolerance=.01)
            return PathFactoryLayer(self.position(r), outline.offset(.4 + .4 * r))

        def boundaries(self, r):
            join = next(piece.join_id for piece in self.layer(r).outline.rings[0]
                        if piece.join_id and piece.join_id.incoming.segment_id == "box-0")
            return {"joining-arc": JoinAddress(join, .42)}

        def derivative(self, r, address):
            velocity = self.layer(r).outline.frame(address).normal * .4
            return velocity.real, velocity.imag, self.extent

    factory = VariableOffset(schedule=(0., .5, 1.))
    # Retain the same generated join and angular parameter across offsets.
    address = factory.boundaries(0.)["joining-arc"]
    assert factory.boundaries(1.)["joining-arc"] == address
    layer = factory.layer(.5)
    frame = layer.outline.frame(address)
    _, corners = _render(p.Linear_Extrude(path=factory))
    point = [frame.position.real, frame.position.imag, layer.position]
    expected = np.array([frame.normal.real, frame.normal.imag, -.4 / factory.extent])
    expected /= np.linalg.norm(expected)
    assert any(np.allclose(n, expected, atol=1e-8) for n in _normals_at(corners, point))


def test_factory_rejects_features_that_change_cyclic_order():
    class Scrambled(VariableSection):
        def boundaries(self, r):
            parameters = (.2, .4, .6) if r < .5 else (.2, .6, .4)
            return {name: SourceAddress("arc", t) for name, t in zip("abc", parameters)}

    with pytest.raises(ValueError, match="features change cyclic order"):
        p.Linear_Extrude(path=Scrambled()).dumps()


class Notched(PathFactory):
    """A box whose right side has a V notch from one parameter to another."""

    def __init__(self, extent, begin, end, listed=True, schedule=(0., .5, 1.)):
        self.extent, self.begin, self.end = extent, begin, end
        self.listed, self.schedule = listed, schedule

    def samples(self):
        return self.schedule

    def notched(self, r):
        return self.begin <= r <= self.end

    def layer(self, r):
        side = ({"low": 10 + 0j, "in": 10 + 3j, "out": 9 + 5j, "high": 10 + 7j}
                if self.notched(r) else {"right": 10 + 0j})
        starts = {"bottom": 4 + 0j, **side, "top": 10 + 10j, "left": 4 + 10j}
        points = list(starts.values())
        edges = tuple(SourceSegment.from_curve(name, Line(a, b))
                      for name, a, b in zip(starts, points, points[1:] + points[:1]))
        return PathFactoryLayer(self.extent * r, Path((Contour(edges),)))

    def derivative(self, r, address):
        return None

    def corners(self, r):
        return {"tip": SourceAddress("out", 0.)} if self.listed and self.notched(r) else {}


@pytest.mark.parametrize("begin, end, beside", [
    (.4, 1., [0.]), (0., .6, [8.]), (.4, .6, [0., 8.]), (0., 1., []),
])
def test_corner_that_begins_or_ends_adds_a_point_to_the_adjacent_layer(begin, end, beside):
    solid, corners = _render(p.Linear_Extrude(path=Notched(8., begin, end)))
    vertices = np.unique(corners[..., :3].reshape(-1, 3).round(9), axis=0)
    added = vertices[np.all(np.isclose(vertices[:, :2], [10., 5.]), axis=1)]
    np.testing.assert_allclose(added[:, 2], beside)
    # Points stay on the layers.
    assert set(vertices[:, 2]) == {0., 4., 8.}
    assert solid.genus() == 0


def test_unlisted_corners_leave_the_mesh_unchanged():
    class Default(Notched):
        corners = PathFactory.corners

    default, unlisted = (_render(p.Linear_Extrude(path=factory))[1]
                         for factory in (Default(8., .4, .6), Notched(8., .4, .6, listed=False)))
    np.testing.assert_array_equal(default, unlisted)
    assert not np.any(np.all(np.isclose(default[..., :2], [10., 5.]), axis=-1))


@pytest.mark.parametrize("extent", [120., 360., -360.])
def test_rotational_corner_adds_points_away_from_the_seam(extent):
    schedule = tuple(i / 48 for i in range(49))

    def beside(factory):
        solid, corners = _render(p.Rotate_Extrude(path=factory))
        assert solid.genus() == (abs(extent) == 360.)
        xyz = np.unique(corners[..., :3].reshape(-1, 3).round(9), axis=0)
        xyz = xyz[np.isclose(np.hypot(xyz[:, 0], xyz[:, 1]), 10.) & np.isclose(xyz[:, 2], 5.)]
        angles = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0])) * math.copysign(1., extent)
        return sorted((angles % 360. * 48 / abs(extent)).round(6))

    assert beside(Notched(extent, .4, .6, schedule=schedule)) == [19., 29.]
    # The layers next to a full turn's seam must stay identical.
    at_start = beside(Notched(extent, .01, .1, schedule=schedule))
    assert at_start == ([5.] if abs(extent) == 360. else [0., 5.])


def test_corner_stays_between_pinned_features():
    class Pinned(Notched):
        def boundaries(self, r):
            return {"low": SourceAddress("bottom", 1.), "high": SourceAddress("top", 0.)}

    _, corners = _render(p.Linear_Extrude(path=Pinned(8., .4, 1.)))
    assert np.any(np.all(np.isclose(corners[..., :3], [10., 5., 0.]), axis=-1))


@pytest.mark.parametrize("selected, error, message", [
    ({"tip": SourceAddress("unknown", 0.)}, ValueError, "Unknown PathFactory address"),
    ({"": SourceAddress("bottom", 0.)}, ValueError, "corner names must be nonempty"),
    ({"tip": 3}, ValueError, "Invalid PathFactory address"),
    ([], TypeError, "corners must map corner names"),
])
def test_invalid_corners(selected, error, message):
    class Invalid(Notched):
        def corners(self, r):
            return selected

    with pytest.raises(error, match=message):
        p.Linear_Extrude(path=Invalid(8., .4, 1.)).dumps()


@pytest.mark.parametrize("rotational", [False, True])
def test_factory_scad_readback_matches_direct_solid(tmp_path, rotational):
    openscad = shutil.which("openscad")
    if openscad is None:
        pytest.skip("OpenSCAD executable unavailable")
    factory = VariableSection(360 if rotational else 8.)
    model = p.Rotate_Extrude(path=factory) if rotational else p.Linear_Extrude(path=factory)
    direct, _ = _render(model)
    scad, stl = tmp_path / "factory.scad", tmp_path / "factory.stl"
    model.write(scad)
    subprocess.run([openscad, "-o", str(stl), str(scad)], check=True, capture_output=True, timeout=30)
    readback = p.Import(str(stl)).renderObj(M3dRenderer()).get_solid_manifold()
    assert readback.genus() == direct.genus()
    assert readback.volume() == pytest.approx(direct.volume(), rel=2e-5)
