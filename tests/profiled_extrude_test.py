"""AnchorSCAD-style offset profiles through the Python OpenSCAD backend."""

import ast
import math
import shutil
import subprocess

import numpy as np
import pytest

from analytic_extrude_test import _normals_at, _render, _triangle_set

import pythonopenscad as p
from pythonopenscad.glb import write_glb
from pythonopenscad.m3dapi import M3dRenderer
from pythonopenscad.viewer.model import Model
from pythonopenscad_path import (
    Contour, CurveSpan, EllipticalArc, Line, Path, QuadraticBezier, SourceAddress, SourceSegment,
)
from components_test import read_glb


def segment(name, curve, t_range=(0., 1.)):
    return SourceSegment.from_curve(name, curve, t_range)


def chain(points, names=None):
    return tuple(segment(str(i) if names is None else names[i], Line(a, b))
                 for i, (a, b) in enumerate(zip(points, points[1:])))


def rectangle(x=10, width=10):
    return Path((Contour(chain((x, x + width, x + width + width * 1j, x + width * 1j, x))),),
                tolerance=.025)


def circle(center=0j, radius=3.):
    return Path((Contour(tuple(
        segment(str(i), EllipticalArc(center, radius, radius * 1j, i * math.pi, math.pi))
        for i in range(2)
    )),), tolerance=.02)


def test_rounded_box_collapses_arcs_at_each_end():
    centers = [25 + 14j, -25 + 14j, -25 - 14j, 25 - 14j]
    arcs = [EllipticalArc(c, 11, 11j, i * math.pi / 2, math.pi / 2)
            for i, c in enumerate(centers)]
    outline = Path((Contour(tuple(
        edge for i, arc in enumerate(arcs)
        for edge in (segment(f"corner-{i}", arc),
                     segment(f"side-{i}", Line(arc.end, arcs[(i + 1) % 4].start)))
    )),))
    lower = EllipticalArc(-11 + 11j, 11, 11j, -math.pi / 2, math.pi / 2)
    upper = EllipticalArc(-11 + 29j, 11, 11j, 0, math.pi / 2)
    profile = p.ExtrusionProfile((segment("lower", lower), segment("wall", Line(lower.end, upper.start)),
                                  segment("upper", upper)))
    part = p.Linear_Extrude(path=outline, profile=profile, profile_fn=9, path_fn=10)
    solid, corners = _render(part)
    vertices = np.unique(corners[..., :3].reshape(-1, 3), axis=0)
    assert np.unique(vertices[:, 2], return_counts=True)[1].tolist() == [4] + [44] * 18 + [4]
    assert solid.num_tri() == 1596
    assert part.height == 40
    assert solid.bounding_box() == pytest.approx((-36, -25, 0, 36, 25, 40))
    assert solid.volume() == pytest.approx(128713, rel=1e-4)


def test_ribbed_torus_matches_reference_sampling_and_volume():
    positions = np.linspace(0, 360, 577)
    points = np.sin(np.radians(24 * positions)) + 1j * positions
    part = p.Rotate_Extrude(path=circle(36 + 0j, 10), profile=p.ExtrusionProfile(chain(points)), path_fn=32)
    solid, corners = _render(part)
    xyz = corners[..., :3]
    x, y, z = np.moveaxis(xyz, -1, 0)
    radial = np.hypot(x, y)
    np.testing.assert_allclose(np.hypot(radial - 36, z), 10 + np.sin(24 * np.arctan2(y, x)),
                               atol=1e-9)
    assert solid.num_vert() == 576 * 64
    assert solid.num_tri() == 2 * 576 * 64
    assert solid.genus() == 1
    assert solid.volume() == pytest.approx(2 * np.pi**2 * 36 * 100.5, rel=.003)


@pytest.mark.parametrize("rotational", [False, True])
def test_profile_derivative_drives_supplied_normals(rotational, tmp_path):
    x = 8 if rotational else 0
    outline = circle(x + 0j)
    extent = -90 if rotational else 8
    curve = QuadraticBezier(0j, complex(2.4, .35 * extent), complex(.5, extent))
    profile = p.ExtrusionProfile((segment("bend", curve, (2., 4.)),))
    if rotational:
        part = p.Rotate_Extrude(path=outline, profile=profile, path_fn=12, profile_fn=4, _fn=12)
    else:
        part = p.Linear_Extrude(path=outline, profile=profile, path_fn=12, profile_fn=4,
                               twist=36, scale=(1.4, .65), slices=1, center=True)

    def surface(t, u):
        distance, position = curve.evaluate(u)
        radial, axial = x + (3 + distance) * np.cos(t), (3 + distance) * np.sin(t)
        if rotational:
            angle = np.radians(position)
            return np.array([radial * np.cos(angle), radial * np.sin(angle), axial])
        fraction = position / extent
        rotated = (radial + 1j * axial) * np.exp(-1j * np.radians(36 * fraction))
        return np.array([rotated.real * (1 + .4 * fraction), rotated.imag * (1 - .35 * fraction),
                         position - extent / 2])

    t, u, step = np.pi / 6, .5, 1e-6
    point = surface(t, u)
    dt = surface(t + step, u) - surface(t - step, u)
    du = surface(t, u + step) - surface(t, u - step)
    expected = np.cross(dt, du)
    expected /= np.linalg.norm(expected)
    solid, corners = _render(part)
    normal, = _normals_at(corners, point)
    np.testing.assert_allclose(normal, expected, atol=1e-8)

    position, derivative = profile.frame(SourceAddress("bend", 3.))
    exact_position, exact_derivative = curve.evaluate(.5, direction="derivative")
    np.testing.assert_allclose(position, exact_position)
    np.testing.assert_allclose(derivative, exact_derivative / 2)

    viewer = Model.from_manifold(solid)
    data = viewer.data.reshape(-1, viewer.stride)
    np.testing.assert_allclose(_normals_at(data[:, [0, 1, 2, 7, 8, 9]], point), [expected], atol=1e-6)
    output = tmp_path / "profile.glb"
    write_glb(part, output)
    glb, array = read_glb(output)
    primitive, = glb["meshes"][0]["primitives"]
    attr = primitive["attributes"]
    glb_data = np.column_stack((array(attr["POSITION"]), array(attr["NORMAL"])))
    np.testing.assert_allclose(_normals_at(glb_data, point), [expected], atol=1e-6)


@pytest.mark.parametrize("sign", [-1, 1])
def test_rotational_ledge_and_backtracking(sign):
    points = [0j, sign * 30j, -1 + sign * 30j, -2 + sign * 25j, -3 + sign * 50j]
    profile = p.ExtrusionProfile(chain(points, ("first", "ledge", "return", "last")))
    part = p.Rotate_Extrude(path=rectangle(), profile=profile, _fn=120)
    solid, corners = _render(part)
    assert solid.genus() == 0
    angle = sign * math.pi / 6
    radial = np.array([math.cos(angle), math.sin(angle), 0.])
    expected = [-.5, sign * math.sqrt(3) / 2, 0.]
    hits = _normals_at(corners, 19 * radial + [0, 0, 1])
    assert any(np.allclose(normal, expected, atol=1e-8) for normal in hits)
    point, derivative = profile.frame(SourceAddress("ledge", .5))
    np.testing.assert_allclose(point, [-.5, sign * 30])
    np.testing.assert_allclose(derivative, [-1, 0])


def test_twisted_groove_keeps_named_inset_corner_correspondence():
    angles = np.radians([-77, 43, 163, 283])
    outline_points = 300 * np.exp(1j * angles)
    outline = Path((Contour(chain(outline_points, ("front", "back", "left"))),), tolerance=.05)
    groove = EllipticalArc(-40 + 150j, 30, 30j, math.radians(-30), math.radians(-300))
    segments = (*chain((0j, 135j, groove.start), ("lower", "lip")), segment("groove", groove),
                *chain((groove.end, 165j, 300j), ("shelf", "upper")))
    profile = p.ExtrusionProfile(segments)
    part = p.Linear_Extrude(path=outline, profile=profile, profile_fn=60)
    plain, corners = _render(part)
    radii = 150 + np.r_[0., 0., groove.evaluate(np.linspace(0, 1, 61))[:, 0], 0., 0.]
    positions = np.r_[0., 135., groove.evaluate(np.linspace(0, 1, 61))[:, 1], 165., 300.]
    assert np.min(np.diff(positions)) < 0
    expected_volume = np.sqrt(3) * np.sum(np.diff(positions) *
        (radii[:-1]**2 + radii[:-1] * radii[1:] + radii[1:]**2))
    assert plain.volume() == pytest.approx(expected_volume)
    xyz = corners[..., :3]
    side = np.any(np.ptp(xyz[:, :, :2], axis=1) > 0, axis=1) & ~(
        np.all(xyz[..., 2] == 0, axis=1) | np.all(xyz[..., 2] == 300, axis=1))
    directions = np.exp(1j * np.arctan2(xyz[..., 1], xyz[..., 0]))
    indices = np.argmax((directions[..., None] * np.exp(-1j * angles[:3])).real, axis=-1)
    assert all(len(set(face)) == 2 for face in indices[side])

    part = p.Linear_Extrude(path=outline, profile=profile, profile_fn=60, twist=90, slices=360)
    twisted, _ = _render(part)
    assert twisted.volume() == pytest.approx(expected_volume, rel=.0002)


def test_negative_linear_reverse_and_twist_uses_physical_position():
    profile = p.ExtrusionProfile(chain((0j, -1j, -10j)), reverse=False)
    part = p.Linear_Extrude(path=rectangle(), profile=profile, twist=90, slices=4, scale=(2, 1))
    solid, corners = _render(part)
    assert part.height == -10
    heights = np.unique(corners[..., 2])
    np.testing.assert_allclose(heights, [-10, -7.75, -5.5, -3.25, -1, 0])
    a = np.radians(-9)
    assert _normals_at(corners, [11 * np.cos(a), 10 * np.sin(a), -1]).size
    reverse = p.ExtrusionProfile(chain((-10j, -1j, 0j)), reverse=True)
    other, _ = _render(p.Linear_Extrude(path=rectangle(), profile=reverse, twist=90, slices=4, scale=(2, 1)))
    assert other.volume() == pytest.approx(solid.volume())


@pytest.mark.parametrize("x", [-20, 10])
@pytest.mark.parametrize("extent", [-360, -90, 90, 360])
def test_rotation_winding_and_full_turn(x, extent):
    profile = p.ExtrusionProfile(chain((0j, -1 + extent * .5j, extent * 1j)))
    part = p.Rotate_Extrude(path=rectangle(x), profile=profile, _fn=32)
    solid, _ = _render(part)
    assert part.angle == extent and solid.volume() > 0
    assert solid.genus() == (1 if abs(extent) == 360 else 0)


def test_full_turn_preserves_one_sided_profile_normals_at_welded_seam():
    profile = p.ExtrusionProfile(chain((0j, 1 + 180j, 360j), ("out", "in")))
    part = p.Rotate_Extrude(path=circle(8 + 0j), profile=profile, path_fn=12, _fn=24)
    solid, corners = _render(part)
    assert solid.genus() == 1
    normals = _normals_at(corners, [11, 0, 0])
    drift = 1 / (11 * np.pi)
    expected = np.array([[1, -drift, 0], [1, drift, 0]])
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(normals, expected, atol=1e-8)


def test_sampling_precedence_and_knot_addresses():
    curve = QuadraticBezier(0j, -1 + 5j, 10j)
    for fn, profile_fn, segment_fn, count in (
        (6, None, None, 6), (7, 8, None, 8), (7, 8, {"edge": 9}, 9)
    ):
        profile = p.ExtrusionProfile((segment("edge", curve),), segment_fn=segment_fn)
        part = p.Linear_Extrude(path=rectangle(), profile=profile, profile_fn=profile_fn, _fn=fn)
        _, corners = _render(part)
        assert len(np.unique(corners[..., 2])) == count + 1
    left, right = (CurveSpan(Line(0j, 5j), (2, 4)), CurveSpan(Line(5j, -1 + 5j), (4, 8)))
    profile = p.ExtrusionProfile((SourceSegment("step", (left, right)),))
    np.testing.assert_allclose(profile.frame(SourceAddress("step", 4, "left"))[1], [0, 2.5])
    np.testing.assert_allclose(profile.frame(SourceAddress("step", 4, "right"))[1], [-.25, 0])


def test_miter_base_offset_and_faceted_square_fallback():
    path = rectangle(width=4).offset(.5)
    segments = chain((.5 + 0j, -.5 + 6j))
    part = p.Linear_Extrude(path=path, profile=p.ExtrusionProfile(segments, join="miter"))
    solid, corners = _render(part)
    assert solid.volume() == pytest.approx(152)
    assert solid.bounding_box() == pytest.approx((9, -1, 0, 15, 5, 6))
    assert len(_normals_at(corners, [9, -1, 0])) == 3

    square = p.Linear_Extrude(path=path, profile=p.ExtrusionProfile(segments, join="square"))
    _, corners = _render(square)
    a, b, c = corners[..., :3].transpose(1, 0, 2)
    unit = np.cross(b - a, c - a)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    np.testing.assert_allclose(corners[..., 3:6], np.broadcast_to(unit[:, None], corners[..., 3:6].shape))


def test_profile_scad_geometry_parity(tmp_path):
    profile = p.ExtrusionProfile(chain((0j, 25j, -.8 + 25j, -2 + 80j)))
    part = p.Rotate_Extrude(path=circle(8 + 0j), profile=profile, path_fn=12, _fn=24)
    solid, corners = _render(part)
    script = part.dumps()
    assert script.startswith("polyhedron(")
    args = {arg.arg: ast.literal_eval(arg.value) for arg in ast.parse(script).body[0].value.keywords}
    points, faces = np.asarray(args["points"]), np.asarray(args["faces"])
    assert len(points) == solid.num_vert()
    assert _triangle_set(points[faces], 12) == _triangle_set(corners[..., :3], 12)
    a, b, c = points[faces].transpose(1, 0, 2)
    assert np.einsum("ij,ij->", a, np.cross(b, c)) / 6 == pytest.approx(-solid.volume())
    if openscad := shutil.which("openscad"):
        scad, stl = tmp_path / "profile.scad", tmp_path / "profile.stl"
        part.write(scad)
        subprocess.run([openscad, "-o", str(stl), str(scad)], check=True, capture_output=True, timeout=30)
        readback = p.Import(str(stl)).renderObj(M3dRenderer()).get_solid_manifold()
        assert readback.volume() == pytest.approx(solid.volume(), rel=2e-5)


def test_profile_errors():
    profile = p.ExtrusionProfile(chain((0j, 35j)))
    with pytest.raises(ValueError, match="requires an analytic path"):
        p.Linear_Extrude(profile=profile)
    with pytest.raises(ValueError, match="conflicts"):
        p.Linear_Extrude(height=100, path=rectangle(), profile=profile)
    with pytest.raises(ValueError, match="conflicts"):
        p.Rotate_Extrude(angle=360, path=rectangle(), profile=profile)
    with pytest.raises(ValueError, match="positive integers"):
        p.Linear_Extrude(path=rectangle(), profile=profile, profile_fn=2.5)
    for points, message in [
        ((1j, 90j), "start"), ((0j, 361j), "one turn"),
        ((0j, .5 + 360j), "seam"), ((0j, 50j, 40j), "retraces"),
        ((0j, 20 + 30j), "axis"), ((0j, -6 + 30j), "outline"),
    ]:
        with pytest.raises(ValueError, match=message):
            p.Rotate_Extrude(path=rectangle(), profile=p.ExtrusionProfile(chain(points))).dumps()
