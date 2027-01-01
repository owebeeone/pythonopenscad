"""factory_deviations(): known distances, independent slices, and preconditions."""

from dataclasses import FrozenInstanceError
import math

import numpy as np
import pytest
import shapely

import pythonopenscad as p
from pythonopenscad.deviations import _closed, _farthest
from pythonopenscad.path import (
    Contour, EllipticalArc, JoinAddress, Line, Path, PathFactory, PathFactoryLayer, SourceAddress,
    SourceSegment,
)

from analytic_extrude_test import _render, _triangle_set
from factory_apex_test import ConeFactory
from factory_extrude_test import Nested, Notched, VariableSection


def contour(names, points):
    points = list(points)
    return Contour(tuple(SourceSegment.from_curve(name, Line(a, b))
                         for name, a, b in zip(names, points, points[1:] + points[:1])))


class Slot(PathFactory):
    """A box with a slot cut into its right side, to a depth that changes with r.

    The segments are renamed on every layer, so the library compares only the
    size of the box and does not add layers for the slot.
    """

    def __init__(self, depth=lambda r: 1 + 4 * r * r, extent=8., schedule=(0., 1.), hole=None, named=False):
        self.depth, self.extent, self.schedule, self.hole, self.named = depth, extent, schedule, hole, named

    def samples(self):
        return self.schedule

    def derivative(self, r, address):
        return None

    def layer(self, r):
        x = 20 - self.depth(r)
        names = [f"{name} {r}" for name in ("bottom", "low", "in", "floor", "out", "high", "top", "left")]
        contours = [contour(names, [4, 20, 20 + 6j, x + 6j, x + 14j, 20 + 14j, 20 + 20j, 4 + 20j])]
        rings = {"outline": SourceAddress(names[0], .5)}
        if self.hole:
            x = self.hole(r)
            sides = [f"hole {i} {r}" for i in range(4)]
            contours.append(contour(sides, [6 + 6j, 6 + 14j, x + 14j, x + 6j]))
            rings["hole"] = SourceAddress(sides[0], .5)
        return PathFactoryLayer(self.extent * r, Path(tuple(contours)), contours=rings if self.hole else {})

    def boundaries(self, r):
        return {"inner corner": SourceAddress(f"floor {r}", 0.)} if self.named else {}


@pytest.mark.parametrize("extent", [8., -8.])
@pytest.mark.parametrize("depth, side", [(lambda r: 1 + 4 * r * r, "missing"), (lambda r: 5 - 4 * r * r, "excess")])
def test_reports_a_known_distance_with_its_place_on_the_model_and_the_factory(depth, side, extent):
    # The slot is joined straight from 1 to 5 deep, so halfway it is 1 mm out.
    factory = Slot(depth, extent, named=True)
    report = p.Linear_Extrude(path=factory).factory_deviations(.1)
    found, = report.deviations
    assert report.layers == (0., 1.)
    assert found.distance == pytest.approx(1., abs=1e-9)
    assert found.side == side
    assert (found.r, found.position, found.between, found.contour) == (.5, extent / 2, (0., 1.), "outline")
    x, y, z = found.point
    assert x == pytest.approx(17.) and 6 <= y <= 14 and z == pytest.approx(extent / 2)
    # An end of the slot's floor is also the end of the side next to it.
    assert found.address.segment_id == "floor 0.5" or y in (6., 14.) and found.address.t in (0., 1.)
    true = factory.layer(found.r).outline.frame(found.address).position
    assert abs(complex(x, y) - true) == pytest.approx(found.distance)
    for corner in found.triangle:
        assert corner.r in found.between
        for address in corner.addresses:
            at = factory.layer(corner.r).outline.frame(address).position
            np.testing.assert_allclose(corner.point, (at.real, at.imag, extent * corner.r), atol=1e-9)
        place = SourceAddress(f"floor {corner.r}", 0.)
        named = any((a.segment_id, a.t) == (place.segment_id, 0.) for a in corner.addresses)
        assert corner.boundary == ("inner corner" if named else None)
        assert corner.corner is None


@pytest.mark.parametrize("size, side", [(lambda r: 8 + 4 * r * r, "missing"), (lambda r: 12 - 4 * r * r, "excess")])
def test_a_hole_that_is_too_large_is_missing_material(size, side):
    report = p.Linear_Extrude(path=Slot(lambda r: 2., hole=size)).factory_deviations(.1)
    found, = report.deviations
    assert (found.contour, found.side, found.distance) == ("hole", side, pytest.approx(1.))


def test_each_contour_and_pair_of_layers_gives_at_most_its_worst_place():
    factory = Slot(schedule=(0., .5, 1.), hole=lambda r: 8 + 4 * r * r)
    report = p.Linear_Extrude(path=factory).factory_deviations(.1)
    assert {(d.contour, d.between) for d in report.deviations} == {
        (name, pair) for name in ("outline", "hole") for pair in ((0., .5), (.5, 1.))}
    assert len(report.deviations) == 4
    assert [d.distance for d in report.deviations] == sorted((d.distance for d in report.deviations), reverse=True)
    assert all(d.distance == pytest.approx(.25) for d in report.deviations)
    # The same shape is clean at a tolerance that is just above the error.
    assert p.Linear_Extrude(path=factory).factory_deviations(.2501).deviations == ()
    assert len(p.Linear_Extrude(path=factory).factory_deviations(.2499).deviations) == 4


def test_a_feature_that_the_triangles_skip_is_found():
    # Between layers the factory has a thin fin. No point of the model is
    # far from the outline beside it, so only the other direction shows it.
    class Fin(Notched):
        def layer(self, r):
            points = [4, 10, 10 + 10j, 4 + 10j]
            names = [f"{name} {r}" for name in ("bottom", "right", "top", "left")]
            if self.notched(r):
                points[2:2] = [10 + 4.99j, 7 + 5j, 10 + 5.01j]
                names[2:2] = ["slit", "return", "upper"]
            return PathFactoryLayer(self.extent * r, Path((contour(names, points),)))

        def corners(self, r):
            return {}

    found, = p.Linear_Extrude(path=Fin(8., .4, .6, schedule=(0., 1.))).factory_deviations(.1).deviations
    assert (found.r, found.side) == (.5, "excess")
    assert found.distance == pytest.approx(3.)
    assert found.address.t in (0., 1.)


def _slice_distance(factory, report, solid, r, scale=1., turn=0.):
    layer = factory.layer(r)
    rings = [[sample.frame.position for piece in ring for sample in piece.sample(1e-4)[:-1]]
             for ring in layer.outline.offset(0).rings]
    true = [np.array([(z.real, z.imag) for z in ring]) * scale for ring in rings]
    angle = math.radians(turn)
    matrix = np.array([[math.cos(angle), math.sin(angle)], [-math.sin(angle), math.cos(angle)]])
    true = shapely.MultiLineString([np.vstack((ring, ring[:1])) @ matrix for ring in true])
    cut = shapely.MultiLineString([np.vstack((ring, ring[:1])) for ring in solid.slice(layer.position).to_polygons()])
    return shapely.hausdorff_distance(true, cut, densify=.002)


@pytest.mark.parametrize("make, options, scale, turn", [
    (lambda: Slot(), {}, lambda r: 1., lambda r: 0.),
    (lambda: Slot(hole=lambda r: 8 + 4 * r * r), {}, lambda r: 1., lambda r: 0.),
    (lambda: Notched(8., .4, 1., schedule=(0., .5, .7, 1.)), {}, lambda r: 1., lambda r: 0.),
    (lambda: Notched(8., 0., .6, listed=False), {}, lambda r: 1., lambda r: 0.),
    (lambda: VariableSection(), {"path_fn": 5}, lambda r: 1., lambda r: 0.),
    (lambda: Nested(), {"path_fn": 6}, lambda r: 1., lambda r: 0.),
    (lambda: Slot(), {"scale": 2., "twist": 30., "slices": 4}, lambda r: 1 + r, lambda r: -30 * r),
])
def test_linear_distances_match_independent_slices_of_the_solid(make, options, scale, turn):
    factory = make()
    model = p.Linear_Extrude(path=factory, **options)
    tolerance = .02
    report = model.factory_deviations(tolerance)
    solid, _ = _render(model)
    worst = {}
    for d in report.deviations:
        worst[d.between] = max(worst.get(d.between, (0., None)), (d.distance, d.r))
    assert worst or isinstance(factory, Nested)  # Its straight sides are exact.
    for a, b in zip(report.layers, report.layers[1:]):
        slices = {r: _slice_distance(factory, report, solid, r, scale(r), turn(r))
                  for r in (a + f * (b - a) for f in (.25, .5, .75))}
        expected = max(slices.values())
        if (a, b) in worst:
            distance, r = worst[a, b]
            assert distance == pytest.approx(expected, abs=.03 * tolerance)
            assert slices[r] == pytest.approx(expected, abs=.03 * tolerance)
        else:
            assert expected <= tolerance * 1.03


@pytest.mark.parametrize("extent", [120., 360., -360.])
def test_rotation_reports_the_flat_sides_between_layers(extent):
    # A constant outline is out by the sagitta of each step at its widest place.
    factory = Notched(extent, 0., 1., schedule=(0., .25, .5, .75, 1.))
    model = p.Rotate_Extrude(path=factory, _fn=8)
    report = model.factory_deviations(.1)
    layers = report.layers
    assert len(report.deviations) == len(layers) - 1
    for d in report.deviations:
        step = math.radians(abs(extent) * (d.between[1] - d.between[0]))
        assert d.distance == pytest.approx(10 * (1 - math.cos(step / 2)), abs=.002)
        assert d.side == "missing"
        assert d.position == pytest.approx(extent * d.r)
        x, y, _ = d.point
        assert math.hypot(x, y) == pytest.approx(10 * math.cos(step / 2), abs=.002)
        assert math.cos(math.atan2(y, x) - math.radians(d.position)) == pytest.approx(1.)
    assert report.sampling == p.SweepSampling(fn=8, fa=p.POSC_GLOBALS._fa, fs=p.POSC_GLOBALS._fs)


@pytest.mark.parametrize("extent", [360., -360.])
def test_a_full_turn_ends_at_one_and_not_at_zero(extent):
    factory = Notched(extent, 0., 1., schedule=tuple(i / 8 for i in range(9)))
    report = p.Rotate_Extrude(path=factory, _fn=8).factory_deviations(.1)
    assert all(a < b for a, b in (d.between for d in report.deviations))
    last, = (d for d in report.deviations if d.between[1] == 1.)
    assert {corner.r for corner in last.triangle} == {last.between[0], 1.}
    for corner in last.triangle:
        for address in corner.addresses:
            at = factory.layer(corner.r).outline.frame(address).position
            angle = math.radians(extent * corner.r)
            np.testing.assert_allclose(
                corner.point, (at.real * math.cos(angle), at.real * math.sin(angle), at.imag), atol=1e-9)


@pytest.mark.parametrize("model", [
    lambda: p.Linear_Extrude(path=Slot(), twist=20., slices=3),
    lambda: p.Linear_Extrude(path=Notched(-8., .4, .6), center=True),
    lambda: p.Rotate_Extrude(path=Notched(360., 0., 1.), _fn=8),
])
def test_reported_triangles_are_triangles_of_the_model(model):
    model = model()
    _, corners = _render(model)
    solid = _triangle_set(corners[..., :3], 9)
    report = model.factory_deviations(.05)
    assert report.deviations
    for d in report.deviations:
        assert _triangle_set(np.array([[corner.point for corner in d.triangle]]), 9) <= solid


def test_named_corners_are_reported_by_name():
    found = p.Linear_Extrude(path=Notched(8., .4, 1.)).factory_deviations(.1).deviations[0]
    named = [corner for corner in found.triangle if corner.corner == "tip"]
    assert named
    assert all(("out", 0.) in [(a.segment_id, a.t) for a in corner.addresses] for corner in named)
    assert "corner 'tip'" in str(found)


def test_join_addresses_of_an_offset_outline_are_reported():
    class Rounded(Notched):
        def layer(self, r):
            layer = super().layer(r)
            return PathFactoryLayer(layer.position, layer.outline.offset(2. + r * 0))

    factory = Rounded(8., 2., 3.)
    report = p.Linear_Extrude(path=factory, path_fn=1).factory_deviations(.1)
    found = next(d for d in report.deviations if isinstance(d.address, JoinAddress))
    at = factory.layer(found.r).outline.frame(found.address).position
    assert abs(complex(*found.point[:2]) - at) == pytest.approx(found.distance, abs=.002)
    # A quarter turn of radius 2 drawn as one chord.
    assert found.distance == pytest.approx(2 * (1 - math.sqrt(.5)), abs=.002)
    assert "join " in str(found)


def test_a_coarse_outline_tolerance_neither_hides_errors_nor_prevents_the_check():
    class Coarse(VariableSection):
        def layer(self, r):
            curve = EllipticalArc(0j, 10., 10j, 0., math.pi)
            segments = tuple(SourceSegment.from_curve(name, shape)
                             for name, shape in (("arc", curve), ("base", Line(-10, 10))))
            return PathFactoryLayer(8. * r, Path((Contour(segments),), tolerance=5.))

        def derivative(self, r, address):
            return None

    model = p.Linear_Extrude(path=Coarse())
    _, corners = _render(model)
    points = np.unique(corners[..., :2].reshape(-1, 2).round(9), axis=0)
    angles = np.sort(np.arctan2(points[:, 1], points[:, 0]))
    sagitta = 10 * (1 - math.cos(np.diff(angles).max() / 2))
    assert model.factory_deviations(.1).deviations == ()
    found = model.factory_deviations(.02).deviations
    assert sagitta > .04 and found and all(d.distance == pytest.approx(sagitta, abs=.003) for d in found)


def test_flat_ledges_and_end_caps_are_not_measured():
    class Step(Notched):
        def layer(self, r):
            position, half = {0.: (0., 8), .5: (4., 8), .75: (4., 5), 1.: (8., 5)}.get(
                r, (8 * r if r < .5 else 4. if r < .75 else 4 + 16 * (r - .75), 8 if r <= .5 else 5))
            if .5 < r < .75:
                half = 8 - 12 * (r - .5)
            points = [-half - half * 1j, half - half * 1j, half + half * 1j, -half + half * 1j]
            return PathFactoryLayer(position, Path((contour("abcd", points),)))

        def corners(self, r):
            return {}

    report = p.Linear_Extrude(path=Step(8., 0, 0, schedule=(0., .5, .75, 1.))).factory_deviations(.01)
    assert {.5, .75} <= set(report.layers)
    assert report.deviations == ()


def test_the_check_repeats_and_leaves_the_model_alone():
    model = p.Linear_Extrude(path=Slot(), twist=20., slices=3)
    before = model.dumps()
    report = model.factory_deviations(.05)
    assert model.factory_deviations(.05) == report
    assert model.dumps() == before
    with pytest.raises(FrozenInstanceError):
        report.tolerance = 1.


def test_sampling_and_printing():
    model = p.Linear_Extrude(path=Slot(schedule=tuple(i / 30 for i in range(31))), slices=2, path_fs=2.5)
    report = model.factory_deviations(.0005)
    assert report.sampling.slices == 2 and report.sampling.path_fs == 2.5 and report.sampling.fa is None
    lines = str(report).splitlines()
    assert lines[0].startswith(f"{len(report.deviations)} deviations over 0.0005 mm, {len(report.layers)} layers")
    assert "slices=2" in lines[0] and "path_fs=2.5" in lines[0]
    assert lines[-1] == f"and {len(report.deviations) - 20} smaller ones in .deviations"
    clean = str(p.Linear_Extrude(path=Slot(lambda r: 2.)).factory_deviations())
    assert clean.startswith("No deviations over 0.1 mm, 2 layers")


@pytest.mark.parametrize("tolerance", [0, -1., math.nan, math.inf, None, "0.1", True])
def test_tolerance_must_be_a_positive_number(tolerance):
    with pytest.raises(ValueError, match="tolerance must be a positive number"):
        p.Linear_Extrude(path=Slot()).factory_deviations(tolerance)


def test_only_a_path_factory_can_be_measured():
    plain = Slot().layer(0.).outline
    for model in (p.Linear_Extrude(height=3, path=plain), p.Linear_Extrude(height=3)(p.Square(2)),
                  p.Rotate_Extrude(path=plain)):
        with pytest.raises(ValueError, match="needs a PathFactory"):
            model.factory_deviations()


@pytest.mark.parametrize("tips", ["start", "end", "both"])
def test_apexes_are_rejected(tips):
    model = p.Linear_Extrude(path=ConeFactory(tips))
    model.dumps()
    with pytest.raises(ValueError, match="does not support .* apex"):
        model.factory_deviations()


def test_an_extrusion_that_does_not_build_raises_its_own_error():
    class Crossing(Slot):
        def boundaries(self, r):
            names = ("bottom", "top", "left") if r == 0. else ("top", "bottom", "left")
            return {key: SourceAddress(f"{name} {r}", 0.) for key, name in zip("abc", names)}

    model = p.Linear_Extrude(path=Crossing())
    with pytest.raises(ValueError, match="cyclic order"):
        model.dumps()
    with pytest.raises(ValueError, match="cyclic order"):
        model.factory_deviations()


def test_farthest_point_matches_a_dense_search():
    random = np.random.default_rng(5)
    for _ in range(40):
        a, b = (_closed(random.uniform(0, 10, (n, 2))) for n in random.integers(3, 9, 2))
        slack = .001
        distance, i, fraction, j = _farthest(a, b, 0., slack)
        t = np.linspace(0, 1, 4001)[:, None]
        dense = np.vstack([s[0] + t * (s[1] - s[0]) for s in a])
        target = shapely.MultiLineString(list(b))
        expected = shapely.distance(target, shapely.points(dense)).max()
        assert expected - slack - 1e-9 <= distance <= expected + .003
        point = shapely.Point(a[i, 0] + fraction * (a[i, 1] - a[i, 0]))
        assert shapely.LineString(b[j]).distance(point) == pytest.approx(distance)
        # With a floor, it only promises whether the floor is exceeded.
        assert (_farthest(a, b, expected + .01, slack)[0] <= expected + .01)
        assert (_farthest(a, b, expected - .01, slack)[0] > expected - .01)
