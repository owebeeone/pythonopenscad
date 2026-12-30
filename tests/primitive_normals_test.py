"""Analytic primitive shading through the direct renderer and GLB."""

import manifold3d as m3d
import numpy as np
import pytest

from pythonopenscad import Color, Cylinder, Scale, Sphere
from pythonopenscad.glb import write_glb
from pythonopenscad.m3dapi import M3dRenderer
from pythonopenscad.viewer.model import Model

from components_test import read_glb
from path_normals_test import _assert_same_triangles


def _render(node):
    return node.renderObj(M3dRenderer()).get_solid_manifold()


def _corners(solid):
    assert solid.status() == m3d.Error.NoError
    mesh = solid.to_mesh64()
    assert (mesh.run_flags & 2).all()
    return mesh.vert_properties[mesh.tri_verts]


def test_coarse_sphere_uses_exact_radial_normals_without_changing_triangles():
    sphere = Sphere(r=2, _fn=12)
    solid = _render(sphere)
    corners = _corners(solid)
    _assert_same_triangles(solid, m3d.Manifold.sphere(radius=2, quality=12))
    assert len(solid.to_mesh64().merge_from_vert) == 0
    np.testing.assert_allclose(corners[..., 3:6], corners[..., :3] / 2, atol=1e-12)

    factors = np.array([-2., 3., .5])
    transformed = _corners(_render(Scale(factors)(sphere)))
    expected = transformed[..., :3] / factors**2
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    np.testing.assert_allclose(transformed[..., 3:6], expected, atol=1e-12)


@pytest.mark.parametrize("low, high", [(2, 2), (2, .5), (.5, 2), (2, 0), (0, 2)])
@pytest.mark.parametrize("center", [False, True])
def test_axial_primitive_normals_and_cap_creases(low, high, center):
    height, segments = 4, 7
    solid = _render(Cylinder(h=height, r1=low, r2=high, center=center, _fn=segments))
    _assert_same_triangles(solid, m3d.Manifold.cylinder(height, low, high, segments, center))
    corners = _corners(solid)
    xyz, normals = corners[..., :3], corners[..., 3:6]
    cap = np.ptp(xyz[..., 2], axis=1) == 0.
    assert cap.sum() == (segments - 2) * (int(low > 0) + int(high > 0))
    bottom = -height / 2 if center else 0.
    np.testing.assert_array_equal(normals[cap, :, :2], 0.)
    expected_cap = np.where(xyz[cap, :, 2] == bottom, -1., 1.)
    np.testing.assert_array_equal(normals[cap, :, 2], expected_cap)

    side_xyz, side_normals = xyz[~cap], normals[~cap]
    radius = np.linalg.norm(side_xyz[..., :2], axis=-1)
    regular = radius > 0.
    expected_xy = side_xyz[..., :2][regular] / radius[regular, None]
    length = np.hypot(height, low - high)
    np.testing.assert_allclose(side_normals[..., :2][regular], expected_xy * height / length, atol=1e-12)
    np.testing.assert_allclose(side_normals[..., 2], (low - high) / length, atol=1e-12)

    if low == 0 or high == 0:
        assert np.count_nonzero(~regular) == segments
        for face, directions, on_ring in zip(side_xyz, side_normals, regular):
            # For a regular tessellation, the chord midpoint and the angular
            # midpoint point in the same direction from the axis.
            midpoint = face[on_ring, :2].mean(axis=0)
            expected_tip = midpoint / np.linalg.norm(midpoint) * height / length
            np.testing.assert_allclose(directions[~on_ring, :2], [expected_tip], atol=1e-12)
        assert len(np.unique(np.round(side_normals[~regular], 12), axis=0)) == segments
        assert solid.num_vert() == segments + 1


def test_pointed_cone_corner_normals_reach_viewer_and_glb(tmp_path):
    model = Color([.1, .4, .7, .8])(Cylinder(h=4, r1=2, r2=0, _fn=7))
    solid = _render(model)
    mesh_corners = _corners(solid).reshape(-1, 10)
    tip = np.array([0., 0., 4.])
    aim = np.all(mesh_corners[:, :3] == tip, axis=1)
    tip_normals = mesh_corners[aim, 3:6]
    viewer = Model.from_manifold(solid)
    assert viewer.provided_normal_coverage() == (True, False)
    view_data = viewer.data.reshape(-1, viewer.stride)
    offset = viewer.normal_offset
    np.testing.assert_allclose(view_data[aim, offset:offset+3], tip_normals, atol=1e-7)

    path = tmp_path / "pointed.glb"
    write_glb(model, path)
    doc, array = read_glb(path)
    primitive, = doc["meshes"][0]["primitives"]
    attributes = primitive["attributes"]
    indices = array(primitive["indices"]).ravel()
    positions = array(attributes["POSITION"])[indices]
    normals = array(attributes["NORMAL"])[indices]
    exported_tip = normals[np.all(positions == tip, axis=1)]
    assert len(exported_tip) == len(tip_normals) == 7
    np.testing.assert_allclose(np.max(tip_normals @ exported_tip.T, axis=1), 1., atol=1e-7)
