"""Adaptive factory schedules in physical height and angle."""

import ast
import math

import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, RendererState
from pythonopenscad.render_cache import RenderCache

from factory_extrude_test import _normals_at, _render, _ring, _triangle_set

path_api = pytest.importorskip("pythonopenscad.path")
if not hasattr(path_api, "PathFactorySamplingContext"):
    pytest.skip("Requires the local PathFactory sampling API", allow_module_level=True)

from pythonopenscad.path import Path, PathFactory, PathFactoryLayer, SourceAddress


class SquareSweep(PathFactory):
    def __init__(self, extent=10., center=0j, schedule=(0., 1.)):
        self.extent = extent
        self.center = center
        self.schedule = schedule

    def samples(self):
        return self.schedule

    def position(self, r):
        return self.extent * r

    def outline(self, r):
        c = self.center
        return Path((_ring("square", (c - 1 - 1j, c + 1 - 1j, c + 1 + 1j, c - 1 + 1j)),))

    def layer(self, r):
        return PathFactoryLayer(self.position(r), self.outline(r))

    def derivative(self, r, address):
        return 0., 0., self.extent


def test_endpoint_only_factory_twists_with_refined_layers_and_exact_normals():
    model = p.Linear_Extrude(path=SquareSweep(), twist=90.)
    solid, corners = _render(model)
    heights = np.unique(corners[..., 2])
    assert len(heights) == 17
    assert heights[[0, -1]] == pytest.approx((0., 10.))
    assert solid.volume() == pytest.approx(40., rel=.04)

    def point(r, y):
        z = np.exp(-.5j * np.pi * r) * (1 + 1j * y)
        return np.array([z.real, z.imag, 10 * r])

    target = point(.5, -1)
    dt = point(.5, -.99) - target
    dr = point(.50001, -1) - point(.49999, -1)
    expected = np.cross(dt, dr)
    expected /= np.linalg.norm(expected)
    assert any(np.allclose(normal, expected, atol=1e-8) for normal in _normals_at(corners, target))

    script = ast.parse(model.dumps()).body[0].value
    mesh = {arg.arg: ast.literal_eval(arg.value) for arg in script.keywords}
    assert _triangle_set(np.asarray(mesh["points"])[mesh["faces"]], 11) == (
        _triangle_set(corners[..., :3], 11)
    )


def test_context_and_explicit_slices_preserve_factory_breaks_and_feature_pins():
    class ContextSection(SquareSweep):
        def additional_samples(self, context):
            self.context = context
            return (.3, .75)

        def boundaries(self, r):
            return {"crease": SourceAddress("square-1", .4)}

    section = ContextSection(schedule=(0., .15, 1.))
    model = p.Linear_Extrude(path=section, slices=4, scale=(2.5, .2), _fn=12)
    solid, corners = _render(model)
    context = section.context
    assert (context.mode, context.extent, context.twist) == ("linear", 10., 0.)
    assert context.scale == (2.5, .2)
    assert (context.slices, context.fn, context.fa, context.fs) == (4, 12, None, None)
    assert context.tolerance == section.outline(0.).tolerance
    vertices = corners[..., :3]
    heights = (0., 1.5, 2.5, 3., 5., 7.5, 10.)
    assert np.unique(vertices[..., 2]) == pytest.approx(heights)
    for a, b in zip(heights, heights[1:]):
        targets = np.array([[1 + 1.5 * z / 10, -.2 * (1 - .8 * z / 10), z] for z in (a, b)])
        matches = np.all(np.isclose(vertices[:, :, None], targets[None, None]), axis=-1)
        assert matches.any(axis=1).all(axis=1).any()
    assert solid.volume() == pytest.approx(40 * (1 + (1.5 - .8) / 2 - 1.5 * .8 / 3))


class QuadraticHeight(SquareSweep):
    def position(self, r):
        return self.extent * r**2

    def derivative(self, r, address):
        return 0., 0., 2 * self.extent * r


def test_nonuniform_parameterization_alone_does_not_add_layers_to_straight_taper():
    _, corners = _render(p.Linear_Extrude(path=QuadraticHeight(), scale=(3., .15)))
    assert np.unique(corners[..., 2]).tolist() == [0., 10.]


def test_quadratic_height_twist_uses_physical_fraction_at_inserted_layers():
    model = p.Linear_Extrude(path=QuadraticHeight(), twist=90., scale=(2.5, .2), slices=4)
    _, corners = _render(model)
    heights = np.unique(corners[..., 2])
    assert len(heights) > 5
    assert {0., .625, 2.5, 5.625, 10.} <= set(heights)
    # Compare corners against the outline placed at its actual height.
    for height in heights:
        fraction = height / 10.
        points = corners[..., :3][corners[..., 2] == height, :2]
        points /= np.array([1. + 1.5 * fraction, 1. - .8 * fraction])
        unturned = (points[:, 0] + 1j * points[:, 1]) * np.exp(.5j * np.pi * fraction)
        np.testing.assert_allclose(np.abs(unturned.real), 1.)
        np.testing.assert_allclose(np.abs(unturned.imag), 1.)


def test_endpoint_only_rotation_honors_tessellation_and_render_cache(monkeypatch):
    class ContextSection(QuadraticHeight):
        def additional_samples(self, context):
            self.context = context
            return ()

    section = ContextSection(-120., center=8.)
    model = p.Rotate_Extrude(path=section, _fa=22., _fs=.4)
    parent = p.Union()(model)
    renderer = M3dRenderer(state=RendererState(cache=RenderCache(keep=True)))
    monkeypatch.setattr(p.POSC_GLOBALS, "_fn", 12)
    coarse = parent.renderObj(renderer).get_solid_manifold()
    context = section.context
    assert (context.mode, context.extent, context.twist) == ("rotational", -120., 0.)
    assert (context.fn, context.fa, context.fs) == (12, 22., .4)
    monkeypatch.setattr(p.POSC_GLOBALS, "_fn", 48)
    fine = parent.renderObj(renderer).get_solid_manifold()
    assert fine.num_tri() > coarse.num_tri()
    assert section.context.fn == 48
    assert parent.renderObj(renderer).get_solid_manifold().num_tri() == fine.num_tri()


def test_coincident_heights_allow_a_ledge_when_the_outline_moves():
    class Ledge(SquareSweep):
        def position(self, r):
            return 16 * r if r <= .25 else 4. if r <= .5 else 4. + 12 * (r - .5)

        def outline(self, r):
            radius = 1. + r
            return Path((_ring("square", (-radius - radius * 1j, radius - radius * 1j,
                                          radius + radius * 1j, -radius + radius * 1j)),))

        def derivative(self, r, address):
            return None

    schedule = (0., .25, .5, 1.)
    solid, corners = _render(p.Linear_Extrude(path=Ledge(schedule=schedule)))
    assert solid.volume() > 0
    assert np.unique(corners[..., 2]).tolist() == [0., 4., 10.]

    class Repeated(Ledge):
        outline = SquareSweep.outline

    with pytest.raises(ValueError, match="coincident layers with identical outlines"):
        p.Linear_Extrude(path=Repeated(schedule=schedule)).dumps()


def test_discontinuous_physical_position_reports_bounded_refinement_failure():
    class Jump(SquareSweep):
        def position(self, r):
            return 2 * r + (8. if r >= .5 else 0.)

    with pytest.raises(ValueError, match="refine sweep interval .*check for discontinuities"):
        p.Linear_Extrude(path=Jump(), twist=90.).dumps()
