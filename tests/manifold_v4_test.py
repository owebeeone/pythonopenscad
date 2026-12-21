"""Headless coverage of the Manifold 4 API and property layout."""
import io

import manifold3d as m3d
import numpy as np
import pytest
from stl import mesh

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, manifold_to_stl
from pythonopenscad.viewer.model import Model


def render(model):
    return model.renderObj(M3dRenderer()).get_solid_manifold()


@pytest.mark.parametrize('model, volume', [
    (p.Cube([2, 3, 4]), 24),
    (p.Cube(2) - p.Cube(1), 7),
    (p.Cube(2) + p.Cube(2).translate([1, 0, 0]), 12),
    (p.Cube(2) * p.Cube(2).translate([1, 0, 0]), 4),
    (p.Cube([2, 3, 4]).scale([2, 1, 1]).rotate([0, 0, 90]).translate([4, 5, 6]), 48),
    (p.Polygon([[0, 0], [2, 0], [2, 3], [0, 3]]).linear_extrude(height=4), 24),
    (p.Square(2).offset(delta=1).linear_extrude(height=2), 32),
    (p.Cube([2, 3, 4]).projection().linear_extrude(height=2), 12),
])
def test_volume_and_export(model, volume):
    solid = render(model)
    assert solid.status() == m3d.Error.NoError
    assert solid.volume() == pytest.approx(volume, rel=1e-5)
    output = io.BytesIO()
    manifold_to_stl(solid, 'model.stl', file_obj=output)
    output.seek(0)
    exported = mesh.Mesh.from_file('model.stl', fh=output)
    assert len(exported.vectors) > 0
    assert abs(exported.get_mass_properties()[0]) == pytest.approx(volume, rel=1e-5)


@pytest.mark.parametrize('model', [
    p.Sphere(r=2, _fn=32),
    p.Cylinder(h=4, r=2, _fn=32),
    p.Square(1).translate([2, 0, 0]).rotate_extrude(angle=90, _fn=32),
    p.Circle(r=2, _fn=32).offset(r=1, _fn=32).linear_extrude(height=2),
])
def test_curved_models(model):
    solid = render(model)
    assert solid.status() == m3d.Error.NoError
    assert solid.volume() > 0


def test_normals_color_and_viewer_layout():
    solid = render(p.Color([0.2, 0.4, 0.6, 0.5])(p.Cube([2, 3, 4])))
    original = solid.to_mesh().vert_properties
    rotated = solid.rotate([17, 23, 41]).to_mesh().vert_properties
    np.testing.assert_allclose(original[:, 6:10], np.tile([0.2, 0.4, 0.6, 0.5], (len(original), 1)))
    np.testing.assert_allclose(rotated[:, 6:10], original[:, 6:10])
    np.testing.assert_allclose(np.linalg.norm(rotated[:, 3:6], axis=1), 1, atol=1e-6)
    assert not np.allclose(original[:, 3:6], rotated[:, 3:6])
    viewer_model = Model.from_manifold(solid)
    data = viewer_model.data.reshape(-1, 10)
    np.testing.assert_allclose(data[:, 3:7], np.tile([0.2, 0.4, 0.6, 0.5], (len(data), 1)))
    np.testing.assert_allclose(np.linalg.norm(data[:, 7:10], axis=1), 1, atol=1e-6)
    assert viewer_model.has_alpha_lt1


def test_mesh_tolerance_and_colors():
    source = m3d.Manifold.cube([2, 3, 4]).to_mesh()
    solid = M3dRenderer()._mesh(source.vert_properties, source.tri_verts, tolerance=1e-5).get_solid_manifold()
    assert solid.volume() == pytest.approx(24)
    props = solid.to_mesh().vert_properties
    np.testing.assert_allclose(props[:, 6:10], np.tile(M3dRenderer().color_prop, (len(props), 1)))


def test_explicit_fragment_count_matches_scad():
    cylinder = p.Cylinder(h=10, r=3, _fn=64)
    assert '$fn=64' in str(cylinder)
    expected = 10 * 32 * 9 * np.sin(2 * np.pi / 64)
    assert render(cylinder).volume() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("r1,r2", [(0, 3), (3, 0)])
def test_cone_fragment_count_matches_scad(r1, r2):
    cone = p.Cylinder(h=6, r1=r1, r2=r2, _fn=32)
    assert "$fn=32" in str(cone)
    base_area = 16 * 3**2 * np.sin(2 * np.pi / 32)
    assert render(cone).volume() == pytest.approx(base_area * 6 / 3, rel=1e-6)


def test_global_fragment_count(monkeypatch):
    monkeypatch.setattr(p.base.POSC_GLOBALS, '_fn', 32)
    assert p.Cylinder(h=2, r=1).get_fn_fa_fs_args()['fn'] == 32
    assert p.Cylinder(h=2, r=1, _fn=64).get_fn_fa_fs_args()['fn'] == 64


@pytest.mark.parametrize('legacy_transform', [False, True])
def test_mesh_legacy_colors_and_run_transforms(legacy_transform):
    source = m3d.Manifold.cube([2, 3, 4]).as_original().translate([4, 5, 6]).to_mesh()
    xyz = source.vert_properties[:, :3]
    rgba = np.tile([0.2, 0.4, 0.6, 0.5], (len(xyz), 1))
    run_transform = source.run_transform
    assert run_transform.shape[-2:] == (3, 4)
    if legacy_transform:
        run_transform = run_transform.swapaxes(-1, -2)
    solid = M3dRenderer()._mesh(
        np.column_stack((xyz, rgba)), source.tri_verts,
        merge_from_vert=source.merge_from_vert, merge_to_vert=source.merge_to_vert,
        run_index=source.run_index, run_original_id=source.run_original_id,
        run_transform=run_transform,
    ).get_solid_manifold()
    assert solid.volume() == pytest.approx(24)
    props = solid.to_mesh().vert_properties
    np.testing.assert_allclose(props[:, 6:10], np.tile(rgba[0], (len(props), 1)))


def test_empty_viewer_model():
    assert Model.from_manifold(m3d.Manifold()).num_points == 0


def test_mesh_rejects_incomplete_color_data():
    source = m3d.Manifold.cube([2, 3, 4]).to_mesh()
    incomplete = np.column_stack((source.vert_properties, np.zeros(len(source.vert_properties))))
    with pytest.raises(ValueError, match='Mesh vertices'):
        M3dRenderer()._mesh(incomplete, source.tri_verts)


def test_mesh_removes_degenerate_triangles():
    source = m3d.Manifold.cube([2, 3, 4]).to_mesh()
    vertices, triangles = source.vert_properties, source.tri_verts
    a, b, c = triangles[0]
    midpoint = len(vertices)
    vertices = np.vstack((vertices, (vertices[a] + vertices[b]) / 2))
    triangles = np.vstack((triangles[1:], [a, midpoint, c], [midpoint, b, c],
                           [a, b, midpoint])).astype(np.uint32)
    solid = M3dRenderer()._mesh(vertices, triangles).get_solid_manifold()
    assert solid.volume() == pytest.approx(24)
    mesh_data = solid.to_mesh()
    faces = mesh_data.vert_properties[mesh_data.tri_verts, :3]
    doubled_areas = np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1)
    assert np.all(doubled_areas > 0)
