"""Factory apex geometry, limiting normals, and export."""

import ast
import math
import shutil
import subprocess

import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad._analytic_extrude import scad_mesh
from pythonopenscad.glb import write_glb
from pythonopenscad.m3dapi import M3dRenderer
from pythonopenscad.viewer.model import Model

from analytic_extrude_test import _normals_at, _render, _ring, _triangle_set
from components_test import read_glb

path_api = pytest.importorskip("pythonopenscad.path")
if not hasattr(path_api, "PathFactoryApex"):
    pytest.skip("Requires the local PathFactory apex API", allow_module_level=True)

from pythonopenscad.path import (
    Contour, EllipticalArc, Path, PathFactory, PathFactoryApex, PathFactoryLayer, SourceSegment,
)


RADIUS = 4.
HEIGHT = 6.
SAMPLES = 64


class ConeFactory(PathFactory):
    def __init__(self, tips="end", *, extent=HEIGHT, center=0j, schedule=(0., .5, 1.)):
        self.tips = tips
        self.extent = extent
        self.center = center
        self.schedule = schedule

    def samples(self):
        return self.schedule

    def layer(self, r):
        if (r == 0 and self.tips != "end") or (r == 1 and self.tips != "start"):
            return PathFactoryApex(self.extent * r, self.center)
        if self.tips == "both":
            scale = 1 - abs(2 * r - 1)
        else:
            scale = r if self.tips == "start" else 1 - r
        radius = RADIUS * scale
        curve = EllipticalArc(self.center, radius, radius * 1j, 0., math.tau)
        ring = Contour((SourceSegment.from_curve("round", curve),))
        return PathFactoryLayer(self.extent * r, Path((ring,), tolerance=radius * .003))

    def derivative(self, r, address):
        if self.tips == "both" and r == .5:
            return None
        if self.tips == "both":
            rate = 2 * RADIUS if r < .5 else -2 * RADIUS
        else:
            rate = RADIUS if self.tips == "start" else -RADIUS
        theta = math.tau * address.t
        return rate * math.cos(theta), rate * math.sin(theta), self.extent

    def apex_tangent(self, r, address):
        theta = math.tau * address.t
        return complex(-math.sin(theta), math.cos(theta))


def _sampled_volume():
    return SAMPLES * RADIUS**2 * math.sin(math.tau / SAMPLES) * HEIGHT / 6


def _same_normals(actual, expected, tolerance=1e-7):
    assert actual.shape == expected.shape
    distances = np.linalg.norm(actual[:, None] - expected[None, :], axis=-1)
    assert np.max(np.min(distances, axis=1)) < tolerance
    assert np.unique(np.argmin(distances, axis=1)).size == len(expected)


def _linear_normals(slope):
    theta = (np.arange(SAMPLES) + .5) * (math.tau / SAMPLES)
    directions = np.column_stack((np.cos(theta), np.sin(theta), np.full(SAMPLES, slope)))
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def _one_geometric_apex(solid, apex):
    vertices, faces = scad_mesh(solid)
    indices, = np.where(np.all(vertices == apex, axis=1))
    apex_index, = indices
    assert np.count_nonzero(faces == apex_index) == SAMPLES


@pytest.mark.parametrize("tips,extent,schedule", [
    ("end", HEIGHT, (0., .5, 1.)),
    ("start", HEIGHT, (0., 1.)),
    ("end", -HEIGHT, (0., 1.)),
    ("both", HEIGHT, (0., .5, 1.)),
])
def test_linear_true_cone_has_one_geometric_apex_at_each_pointed_end(tips, extent, schedule):
    factory = ConeFactory(tips, extent=extent, schedule=schedule)
    solid, corners = _render(p.Linear_Extrude(path=factory))
    assert solid.genus() == 0
    assert solid.volume() == pytest.approx(_sampled_volume())
    if tips == "end" and extent > 0:
        native = p.Cylinder(h=HEIGHT, r1=RADIUS, r2=0., _fn=SAMPLES)
        assert solid.volume() == pytest.approx(native.renderObj(M3dRenderer()).get_solid_manifold().volume())
    if tips != "start":
        apex = (0., 0., extent)
        _one_geometric_apex(solid, apex)
        rate = RADIUS * (2 if tips == "both" else 1)
        _same_normals(_normals_at(corners, apex), _linear_normals(rate / extent))
    if tips != "end":
        apex = (0., 0., 0.)
        _one_geometric_apex(solid, apex)
        rate = RADIUS * (2 if tips == "both" else 1)
        _same_normals(_normals_at(corners, apex), _linear_normals(-rate / extent))
    if tips != "both":
        z = extent if tips == "start" else 0
        cap = np.all(corners[:, :, 2] == z, axis=1)
        assert np.count_nonzero(cap) == SAMPLES - 2
        cap_sign = np.sign(extent) * (1 if tips == "start" else -1)
        assert np.all(corners[cap, :, 3:6] == (0, 0, cap_sign))


def test_apex_without_limiting_tangent_falls_back_to_its_face_normals():
    class FlatTip(ConeFactory):
        apex_tangent = PathFactory.apex_tangent

    solid, corners = _render(p.Linear_Extrude(path=FlatTip()))
    _one_geometric_apex(solid, (0., 0., HEIGHT))
    at_tip = np.all(corners[..., :3] == (0., 0., HEIGHT), axis=2)
    triangles = corners[at_tip.any(axis=1)]
    a, b, c = triangles[..., :3].transpose(1, 0, 2)
    directions = np.cross(b - a, c - a)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    np.testing.assert_allclose(corners[at_tip, 3:6], directions, atol=1e-10)


@pytest.mark.parametrize("angle,center,tips", [(90., 12., "end"), (-90., 12., "start"),
                                             (90., -12., "end"), (-90., -12., "end")])
def test_partial_rotation_supports_off_axis_terminal_apex(angle, center, tips):
    factory = ConeFactory(tips, extent=angle, center=center)
    solid, corners = _render(p.Rotate_Extrude(path=factory))
    theta = np.deg2rad(angle if tips == "end" else 0.)
    radial = np.array([np.cos(theta), np.sin(theta), 0.])
    orbital = np.array([-radial[1], radial[0], 0.])
    vertical = np.array([0., 0., 1.])
    point = center * radial
    vertices, _ = scad_mesh(solid)
    apex, = vertices[np.linalg.norm(vertices - point, axis=1) < 1e-10]
    _one_geometric_apex(solid, apex)
    t = (np.arange(SAMPLES) + .5) * (math.tau / SAMPLES)
    cosine, sine = np.cos(t)[:, None], np.sin(t)[:, None]
    rate = RADIUS if tips == "start" else -RADIUS
    tangent = -sine * radial + cosine * vertical
    swept = rate * (cosine * radial + sine * vertical) + center * np.deg2rad(angle) * orbital
    expected = -np.sign(center * angle) * np.cross(tangent, swept)
    expected /= np.linalg.norm(expected, axis=1)[:, None]
    _same_normals(_normals_at(corners, apex), expected)


def test_apex_normals_are_preserved_in_viewer_and_glb_and_reverse_for_csg(tmp_path):
    model = p.Linear_Extrude(path=ConeFactory())
    cube = p.Cube((12., 12., 10.)).translate((-6., -6., -2.))
    cavity = p.Difference()(cube, model)
    expected = _linear_normals(RADIUS / HEIGHT)
    for name, shape, sign in (("cone", model, 1), ("cavity", cavity, -1)):
        solid, corners = _render(shape)
        if name == "cavity":
            assert solid.volume() == pytest.approx(1440. - _sampled_volume())
        apex = (0., 0., HEIGHT)
        _one_geometric_apex(solid, apex)
        _same_normals(_normals_at(corners, apex), sign * expected)
        viewer = Model.from_manifold(solid)
        data = viewer.data.reshape(-1, viewer.stride)
        tip_data = data[np.all(data[:, :3] == apex, axis=1), 7:10]
        _same_normals(np.unique(tip_data, axis=0), sign * expected)

        output = tmp_path / f"{name}.glb"
        write_glb(shape, output)
        document, array = read_glb(output)
        primitive, = document["meshes"][0]["primitives"]
        attributes = primitive["attributes"]
        tip = np.all(array(attributes["POSITION"]) == apex, axis=1)
        _same_normals(array(attributes["NORMAL"])[tip], sign * expected)
        assert np.count_nonzero(tip[array(primitive["indices"])]) == SAMPLES


def test_apex_scad_export_and_native_readback_match_direct_mesh(tmp_path):
    model = p.Linear_Extrude(path=ConeFactory())
    solid, corners = _render(model)
    args = ast.parse(model.dumps()).body[0].value.keywords
    values = {kw.arg: ast.literal_eval(kw.value) for kw in args}
    points = np.asarray(values["points"])
    assert np.count_nonzero(np.all(points == (0., 0., HEIGHT), axis=1)) == 1
    assert _triangle_set(points[values["faces"]], 11) == _triangle_set(corners[..., :3], 11)
    if openscad := shutil.which("openscad"):
        scad, stl = tmp_path / "cone.scad", tmp_path / "cone.stl"
        model.write(scad)
        subprocess.run([openscad, "-o", str(stl), str(scad)], check=True, capture_output=True, timeout=30)
        readback = p.Import(str(stl)).renderObj(M3dRenderer()).get_solid_manifold()
        assert readback.volume() == pytest.approx(solid.volume(), rel=2e-5)


def test_invalid_apex_configurations():
    class InteriorApex(ConeFactory):
        def layer(self, r):
            return PathFactoryApex(self.extent * r, 0j) if r == .5 else super().layer(r)

    class TwoContours(ConeFactory):
        def layer(self, r):
            if r == 1:
                return super().layer(r)
            outer = _ring("outer", (-4 - 4j, 4 - 4j, 4 + 4j, -4 + 4j))
            inner = _ring("inner", (-2 - 2j, 2 - 2j, 2 + 2j, -2 + 2j))
            return PathFactoryLayer(self.extent * r, Path((outer, inner)))

    with pytest.raises(ValueError, match="only valid at a sweep endpoint"):
        p.Linear_Extrude(path=InteriorApex()).dumps()
    with pytest.raises(ValueError, match="at least one regular section"):
        p.Linear_Extrude(path=ConeFactory("both", schedule=(0., 1.))).dumps()
    with pytest.raises(ValueError, match="exactly one contour"):
        p.Linear_Extrude(path=TwoContours()).dumps()
    with pytest.raises(ValueError, match="full-turn .* apex"):
        p.Rotate_Extrude(path=ConeFactory(extent=360., center=12.)).dumps()
    with pytest.raises(ValueError, match="strictly on one side"):
        p.Rotate_Extrude(path=ConeFactory(extent=90.)).dumps()


def test_off_center_linear_apex_and_its_normals_follow_twist_and_taper():
    center, twist = 2 + 1j, 35.
    scale = np.array([1.4, .8])
    model = p.Linear_Extrude(path=ConeFactory(center=center), twist=twist, scale=scale, center=True)
    solid, corners = _render(model)
    angle = math.radians(-twist)
    theta = (np.arange(SAMPLES) + .5) * (math.tau / SAMPLES)

    def surface(r):
        xy = np.exp(1j * angle * r) * (center + RADIUS * (1. - r) * np.exp(1j * theta))
        factors = 1. + r * (scale - 1.)
        return np.column_stack((factors[0] * xy.real, factors[1] * xy.imag,
                                np.full(SAMPLES, HEIGHT * (r - .5))))

    point = surface(1.)[0]
    vertices, _ = scad_mesh(solid)
    apex, = vertices[np.linalg.norm(vertices - point, axis=1) < 1e-10]
    _one_geometric_apex(solid, apex)
    xy_tangent = 1j * np.exp(1j * (angle + theta))
    tangent = np.column_stack((scale[0] * xy_tangent.real, scale[1] * xy_tangent.imag, np.zeros(SAMPLES)))
    direction = np.cross(tangent, surface(1.000001) - surface(.999999))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    _same_normals(_normals_at(corners, apex), direction)
