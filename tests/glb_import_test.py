"""Static GLB scenes through the direct renderer."""
import json
import struct

import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad.glb import write_glb
from pythonopenscad.m3dapi import M3dRenderer
from pythonopenscad.viewer.model import Model
from components_test import read_glb


def render(model):
    return model.renderObj(M3dRenderer()).get_solid_manifold()


def edit(path, change):
    data = path.read_bytes()
    length, = struct.unpack_from("<I", data, 12)
    doc = json.loads(data[20:20+length])
    body = data[20+length:]
    change(doc)
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20+len(text)+len(body),
                                 len(text), b"JSON") + text + body)


@pytest.mark.parametrize("model", [
    p.Cylinder(h=4, r=2, _fn=12), p.Cylinder(h=3, r1=2, r2=0, _fn=9),
    p.Sphere(r=2, _fn=12), p.Cube(2),
])
def test_corner_roundtrip(tmp_path, model):
    original = p.Color([.1, .4, .7, .8])(model)
    path = tmp_path / "shape.GLB"
    write_glb(original, path)
    imported = p.Import(str(path))
    solid = render(imported)
    before = render(original)
    assert solid.volume() == pytest.approx(before.volume())
    assert solid.num_vert() == before.num_vert()
    assert Model.from_manifold(solid).provided_normal_coverage() == (True, False)
    mesh = solid.to_mesh64()
    corners = mesh.vert_properties[mesh.tri_verts].reshape(-1, 10)
    expected = before.to_mesh64()
    for vertex in expected.vert_properties[expected.tri_verts].reshape(-1, 10):
        assert np.isclose(corners, vertex, atol=5e-6).all(axis=1).any()
    write_glb(imported, path)
    doc, array = read_glb(path)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    assert len(array(attrs["NORMAL"])) == len(array(attrs["POSITION"]))


def test_transform_and_instances(tmp_path):
    path = tmp_path / "scene.glb"
    write_glb(p.Sphere(r=1, _fn=12), path)

    def change(doc):
        doc["nodes"][0].update(scale=[-2, 3, .5], rotation=[0, 0, .70710678, .70710678])
        doc["nodes"].append(dict(mesh=0, translation=[10, 0, 0]))
        doc["nodes"][1]["children"].append(2)
    edit(path, change)
    solid = render(p.Import(str(path)))
    assert solid.bounding_box() == pytest.approx((-3, -2, -1, 11, 2, 1))
    assert len(solid.decompose()) == 2
    data = solid.to_mesh64().vert_properties
    part = data[data[:, 0] < 5]
    normals = part[:, :3] / np.array([9, 4, .25])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    np.testing.assert_allclose(part[:, 3:6], normals, atol=1e-6)


def test_native_units_and_axis_conversion(tmp_path):
    path = tmp_path / "scene.glb"
    write_glb(p.Cube([1, 2, 3]), path)
    edit(path, lambda doc: doc["nodes"][1].pop("matrix"))
    result = render(p.Import(str(path)))
    assert result.bounding_box() == pytest.approx((0, -3000, 0, 1000, 0, 2000))


def test_split_materials_and_missing_normals(tmp_path):
    path = tmp_path / "scene.glb"
    write_glb(p.Cube(2), path)

    def change(doc):
        part = doc["meshes"][0]["primitives"][0]
        part["attributes"].pop("NORMAL", None)
        indices = doc["accessors"][part["indices"]]
        indices["count"] = 18
        doc["accessors"].append(dict(indices, byteOffset=72))
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": rgba}}
                            for rgba in ([1, 0, 0, 1], [0, 0, 1, 1])]
        doc["meshes"][0]["primitives"].append(
            dict(part, indices=len(doc["accessors"])-1, material=1))
    edit(path, change)
    model = p.Import(str(path))
    mesh = render(model).to_mesh64()
    assert set(map(tuple, np.round(mesh.vert_properties[:, 6:9], 5))) == {(1, 0, 0), (0, 0, 1)}
    corners = mesh.vert_properties[mesh.tri_verts]
    assert np.max(np.ptp(corners[:, :, 3:6], axis=1)) == 0
    assert render(p.Difference()(model, p.Cube(1))).volume() == pytest.approx(7)


@pytest.mark.parametrize("change", [
    lambda d: d.update(animations=[{}]),
    lambda d: d["nodes"][1].update(children=[1]),
    lambda d: d["bufferViews"][0].update(byteLength=1),
    lambda d: d["meshes"][0]["primitives"][0].update(mode=1),
    lambda d: d["nodes"][0].update(scale=[1, 0, 0]),
    lambda d: d["accessors"][d["meshes"][0]["primitives"][0]["indices"]].update(count=3),
])
def test_invalid_or_unsupported(tmp_path, change):
    path = tmp_path / "bad.glb"
    write_glb(p.Cube(1), path)
    edit(path, change)
    with pytest.raises(ValueError, match="GLB"):
        render(p.Import(str(path)))
