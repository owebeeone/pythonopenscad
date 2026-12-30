"""Independent outline, profile-stroke, and sweep tessellation."""

import math

import numpy as np
import pytest

import pythonopenscad as p
from analytic_extrude_test import _normals_at, _render, _ring

path_api = pytest.importorskip("pythonopenscad.path")
if not hasattr(path_api, "Path") or not hasattr(path_api.Line, "sample_parameters"):
    pytest.skip("Requires the local curve sampling API", allow_module_level=True)

from pythonopenscad.path import (
    Contour, CubicBezier, EllipticalArc, Line, Path, PathFactory, PathFactoryLayer,
    SourceAddress, SourceSegment,
)
from pythonopenscad._extrusion_profile import _sample_profile


def circle(center=8 + 0j, radius=2.):
    return Path((Contour((SourceSegment.from_curve(
        "circle", EllipticalArc(center, radius, radius * 1j, 0., math.tau)
    ),)),))


@pytest.mark.parametrize("rotational", [False, True])
def test_outline_arc_settings_and_count_precedence(rotational):
    if rotational:
        build = lambda **options: p.Rotate_Extrude(path=circle(), angle=90., _fn=12, **options)
        wall_intervals = 3
    else:
        build = lambda **options: p.Linear_Extrude(path=circle(), height=4., slices=2, **options)
        wall_intervals = 2

    for sampling, count in (
        ({"path_fa": 30}, 12),
        ({"path_fs": math.pi / 2}, 8),
        ({"path_fa": 30, "path_fs": math.pi / 2}, 8),
        ({"path_fn": 6, "path_fa": 2, "path_fs": .02}, 6),
    ):
        solid, corners = _render(build(**sampling))
        assert solid.num_tri() == 2 * count * wall_intervals + 2 * (count - 2)
        if not rotational:
            np.testing.assert_allclose(_normals_at(corners, [10., 0., 2.]), [[1., 0., 0.]])


@pytest.mark.parametrize("rotational", [False, True])
def test_angle_refines_spline_outline_for_both_extrusions(rotational):
    curve = CubicBezier(4 + 0j, 5 + 0j, 6 - 3j, 7 - 3j)
    outline = Path((Contour((
        SourceSegment.from_curve("s", curve, (2., 9.)),
        SourceSegment.from_curve("right", Line(curve.end, 7 + 2j)),
        SourceSegment.from_curve("top", Line(7 + 2j, 4 + 2j)),
        SourceSegment.from_curve("left", Line(4 + 2j, curve.start)),
    )),))
    if rotational:
        build = lambda fa: p.Rotate_Extrude(path=outline, angle=60, _fn=12, path_fa=fa)
    else:
        build = lambda fa: p.Linear_Extrude(path=outline, height=4., path_fa=fa)
    coarse, _ = _render(build(60))
    fine, _ = _render(build(10))
    assert fine.num_tri() > coarse.num_tri()


def test_smooth_offset_arc_uses_widest_layer_and_keeps_analytic_frames():
    outline = circle()
    profile = p.ExtrusionProfile((SourceSegment.from_curve("flare", Line(0j, 1 + 4j)),))
    # Largest outline radius is 3, giving 12 fragments with this length.
    solid, corners = _render(p.Linear_Extrude(path=outline, profile=profile, path_fs=math.pi / 2))
    assert solid.num_tri() == 44
    wall = corners[np.ptp(corners[..., 2], axis=1) > 0]
    normal, = _normals_at(wall, [11., 0., 4.])
    np.testing.assert_allclose(normal, np.array([1., 0., -.25]) / math.hypot(1., .25), atol=1e-8)


def test_profile_arc_settings_and_local_count_precedence():
    profile = p.ExtrusionProfile((SourceSegment.from_curve(
        "bend", EllipticalArc(4 + 0j, 2, 2j, math.pi, -math.pi / 2), (2., 9.),
    ),))
    assert len(_sample_profile(profile, None, 80, math.inf, fa=45)) == 2
    assert len(_sample_profile(profile, None, 80, math.inf, fs=math.pi / 4)) == 4
    assert len(_sample_profile(profile, 3, 80, math.inf, fa=2, fs=.01)) == 3
    overridden = p.ExtrusionProfile(profile.segments, segment_fn={"bend": 5})
    assert len(_sample_profile(overridden, 3, 80, math.inf, fa=2, fs=.01)) == 5
    solid, _ = _render(p.Linear_Extrude(path=circle(), profile=profile,
                                        path_fn=10, profile_fs=math.pi / 4, _fn=80))
    assert solid.num_tri() == 2 * 10 * 4 + 2 * (10 - 2)


@pytest.mark.parametrize("rotational", [False, True])
def test_profile_spline_length_and_angle_are_independent_of_sweep(rotational):
    curve = CubicBezier(0j, 0 + 2j, 2 + 6j, 2 + 8j)
    profile = p.ExtrusionProfile((SourceSegment.from_curve("sweep", curve, (2., 7.)),))
    if rotational:
        build = lambda **options: p.Rotate_Extrude(path=circle(), profile=profile, path_fn=12,
                                                   _fn=12, **options)
    else:
        build = lambda **options: p.Linear_Extrude(path=circle(), profile=profile, path_fn=12, **options)
    coarse, _ = _render(build(profile_fs=8.))
    fine, _ = _render(build(profile_fs=.6))
    assert fine.num_tri() > coarse.num_tri()
    precise_angle, _ = _render(build(profile_fa=2))
    assert precise_angle.num_tri() > coarse.num_tri()
    explicit, _ = _render(build(profile_fn=5))
    overridden, _ = _render(build(profile_fn=5, profile_fa=1, profile_fs=.02))
    assert overridden.num_tri() == explicit.num_tri()


def test_factory_outline_settings_reach_context_and_preserve_named_addresses():
    class CircleFactory(PathFactory):
        def samples(self):
            return (0., 1.)

        def additional_samples(self, context):
            self.context = context
            return (.5,)

        def layer(self, r):
            return PathFactoryLayer(4 * r, circle())

        def derivative(self, r, address):
            return 0., 0., 4.

        def boundaries(self, r):
            return {"pinned": SourceAddress("circle", .137)}

    factory = CircleFactory()
    solid, corners = _render(p.Linear_Extrude(path=factory, path_fa=30, path_fs=1.5))
    assert (factory.context.path_fn, factory.context.path_fa, factory.context.path_fs) == (None, 30., 1.5)
    z = np.unique(corners[..., 2])
    assert z.tolist() == [0., 2., 4.]
    xy = 8 + 2 * np.exp(1j * math.tau * .137)
    normal, = _normals_at(corners, [xy.real, xy.imag, 2.])
    assert normal == pytest.approx([math.cos(math.tau * .137), math.sin(math.tau * .137), 0.], abs=1e-8)
    # Nine circular fragments and one explicitly named interior address.
    assert solid.num_tri() == 2 * 10 * 2 + 2 * (10 - 2)


@pytest.mark.parametrize("constructor", [p.Linear_Extrude, p.Rotate_Extrude])
def test_split_settings_validate_values_and_require_their_analytic_input(constructor):
    for key in ("path_fa", "path_fs", "profile_fa", "profile_fs"):
        with pytest.raises(ValueError, match="finite and positive"):
            constructor(**{key: math.inf})
        with pytest.raises(ValueError, match="finite and positive"):
            constructor(**{key: 0})
    with pytest.raises(ValueError, match="require an analytic path"):
        constructor(path_fs=.25)
    with pytest.raises(ValueError, match="require an analytic profile"):
        constructor(path=circle(), profile_fa=20)
    assert "polyhedron" not in constructor()(p.Square(2).translate([3, 0])).dumps()


@pytest.mark.parametrize("join", ["miter", "square"])
def test_profile_offsets_keep_length_samples_on_polygon_joins(join):
    outline = Path((_ring("box", (4 + 0j, 8 + 0j, 8 + 4j, 4 + 4j)),))
    profile = p.ExtrusionProfile((SourceSegment.from_curve("wall", Line(.5 + 0j, .5 + 4j)),),
                                 join=join)
    coarse, _ = _render(p.Linear_Extrude(path=outline, profile=profile))
    fine, _ = _render(p.Linear_Extrude(path=outline, profile=profile, path_fs=.65))
    assert fine.num_tri() > coarse.num_tri()
    assert fine.volume() == pytest.approx(coarse.volume(), rel=1e-10)


def test_length_sampling_preserves_welded_axis_vertices():
    outline = Path((_ring("axis", (0j, 3 + 0j, 3 + 4j, 4j)),))
    model = p.Rotate_Extrude(path=outline, angle=90, _fn=12, path_fs=.8)
    fine, _ = _render(model)
    coarse, _ = _render(p.Rotate_Extrude(path=outline, angle=90, _fn=12))
    assert fine.genus() == 0
    assert fine.volume() == pytest.approx(coarse.volume(), rel=1e-10)
