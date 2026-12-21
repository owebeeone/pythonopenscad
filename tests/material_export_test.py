from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
import pythonopenscad as p
from pythonopenscad.materials import Material
from pythonopenscad.posc_main import PoscMainRunner, PoscModel, Viewer
from pythonopenscad.threemf import write_3mf


def fixture():
    def region(i, name, physical=True):
        material = SimpleNamespace(name=name, kind=SimpleNamespace(physical=physical))
        descriptor = SimpleNamespace(get_material=lambda: material)
        return p.Translate([10*i, 0, 0])(p.Cube(10)).setDescriptor(descriptor)

    return p.LazyUnion()(
        p.Module("group")(region(0, "Rigid & tough")),
        region(1, "Flexible"),
        region(2, "Rigid & tough"),
        region(3, "Guides", False),
    ).setMetadataName("Housing")


def test_material_file(tmp_path, monkeypatch):
    path = tmp_path / "assembly"
    monkeypatch.setattr("sys.argv", ["example", "--3mf", "--no-view", "--output-base", str(path)])
    PoscMainRunner([fixture()], "example.py").run()
    with ZipFile(path.with_suffix(".3mf")) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    assert [m.get("name") for m in root.findall(".//{*}base")] == ["Rigid & tough", "Flexible"]
    objects = root.findall(".//{*}object")
    helper = objects.pop()
    assert helper.get("name") == "Guides" and helper.get("type") == "other"
    assert helper.get("pid") is None
    assert [o.get("pindex") for o in objects] == ["0", "1", "0", None]
    assert objects[-1].get("name") == "Housing"
    assert len(root.findall(".//{*}component")) == 3
    assert len(root.findall(".//{*}item")) == 1
    assert [min(float(v.get("x")) for v in o.findall(".//{*}vertex"))
            for o in objects[:-1]] == [0, 10, 20]


def test_material_visibility():
    models = PoscModel(fixture(), "housing").get_viewer_models()
    viewer = object.__new__(Viewer)
    viewer.models = models
    viewer.title = "Test"
    viewer._set_materials(models)
    assert viewer.material_names == ("Rigid & tough", "Flexible")
    assert not viewer.use_coalesced_models
    assert viewer._material_key(b"1")
    assert [m.material_name for m in viewer._visible_models()] == ["Flexible", None]
    assert viewer._material_key(b"]")
    assert viewer._material_key(b"m")
    assert "Flexible (hidden)" in viewer._material_title()
    assert len(viewer._visible_models()) == 1
    assert viewer._material_key(b"0")
    assert len(viewer._visible_models()) == 4
    assert not viewer._material_key(b"w")


def test_standalone_material(tmp_path):
    obj = p.Cube(2).setDescriptor(Material("Seal"))
    model = p.LazyUnion()(obj)
    assert PoscModel(model, "part").get_viewer_models()[0].material_name == "Seal"
    write_3mf(model, tmp_path / "seal.3mf")
    with pytest.raises(ValueError, match="No printable"):
        write_3mf(p.LazyUnion()(), tmp_path / "empty.3mf")


def test_four_material_package_and_topology(tmp_path):
    from collections import Counter
    import numpy as np

    names = ["Nylon", "Steel", "Bronze", "Rubber"]
    model = p.LazyUnion()(*(
        p.Translate([i * 2, 0, 0])(p.Color("blue")(p.Cube(2))).setDescriptor(Material(name))
        for i, name in enumerate(names)
    ))
    path = tmp_path / "four.3mf"
    write_3mf(model, path)
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        types = ET.fromstring(archive.read("[Content_Types].xml"))
        assert types.find("{*}Default[@Extension='model']").get("ContentType") == (
            "application/vnd.ms-package.3dmanufacturing-3dmodel+xml")
        rel = ET.fromstring(archive.read("_rels/.rels")).find("{*}Relationship")
        assert rel.get("Type") == "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
        root = ET.fromstring(archive.read(rel.get("Target").lstrip("/")))
    assert root.tag == "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}model"
    assert root.get("unit") == "millimeter"
    resources = root.find("{*}resources")
    by_id = {node.get("id"): node for node in resources}
    assert len(by_id) == len(resources)
    item, = root.findall("{*}build/{*}item")
    assembly = by_id[item.get("objectid")]
    components = assembly.findall("{*}components/{*}component")
    assert len(components) == 4
    for i, component in enumerate(components):
        obj = by_id[component.get("objectid")]
        material = by_id[obj.get("pid")][int(obj.get("pindex"))]
        assert material.get("name") == obj.get("name") == names[i]
        assert material.get("displaycolor") == "#0000FF"
        vertices = np.array([[float(v.get(k)) for k in "xyz"]
                             for v in obj.findall(".//{*}vertex")])
        assert np.isfinite(vertices).all()
        assert vertices[:, 0].min() == i * 2
        edges = Counter()
        volume = 0
        for tri in obj.findall(".//{*}triangle"):
            face = [int(tri.get(k)) for k in ("v1", "v2", "v3")]
            assert len(set(face)) == 3 and min(face) >= 0 and max(face) < len(vertices)
            edges.update(zip(face, face[1:] + face[:1]))
            a, b, c = vertices[face]
            volume += np.dot(a, np.cross(b, c)) / 6
        assert volume == pytest.approx(8)
        assert all(count == edges[b, a] == 1 for (a, b), count in edges.items())


def test_unnamed_boolean_omits_helpers(tmp_path):
    path = tmp_path / "solid.3mf"
    shape = p.Difference()(p.Cube(5), p.Translate([1, 1, -1])(p.Cube([3, 3, 7])))
    write_3mf(p.LazyUnion()(shape, p.Cube(9).add_modifier(p.DISABLE),
                            p.Cube(10).add_modifier(p.TRANSPARENT)), path)
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    mesh, = root.findall(".//{*}mesh")
    assert len(mesh.findall(".//{*}triangle")) > 12
    assert not root.findall(".//{*}basematerials")
    assert not root.findall(".//{*}object[@pid]")


@pytest.mark.parametrize("model", [
    p.Square(2),
    p.Cube(1).add_modifier(p.DISABLE),
    p.Union()(p.Cube(1).setDescriptor(Material("A")), p.Cube(2).setDescriptor(Material("B"))),
])
def test_invalid_export_preserves_destination(tmp_path, model):
    path = tmp_path / "existing.3mf"
    path.write_bytes(b"existing project")
    with pytest.raises(ValueError):
        write_3mf(model, path)
    assert path.read_bytes() == b"existing project"


def test_xdatatrees_round_trip(tmp_path):
    from lxml import etree
    from anchorscad_lib.threemf.schema import SPEC

    path = tmp_path / "round-trip.3mf"
    write_3mf(fixture(), path)
    with ZipFile(path) as archive:
        root = etree.fromstring(archive.read("3D/3dmodel.model"))
    document, _ = SPEC.deserialize(root)
    assert [m.name for m in document.resources.materials.entries] == ["Rigid & tough", "Flexible"]
    assert document.resources.objects[0].mesh.triangles.triangles.shape == (12, 3)
    restored = etree.fromstring(etree.tostring(SPEC.serialize(document)))
    assert etree.tostring(restored, method="c14n") == etree.tostring(root, method="c14n")


@pytest.mark.parametrize("selection", ["nested", "direct", "disabled"])
def test_material_selection_matches_renderer(tmp_path, selection):
    selected = p.Translate([3, 0, 0])(p.Cube(2).add_modifier(p.SHOW_ONLY))
    last = p.Cube(3).setDescriptor(Material("last"))
    if selection == "direct":
        last.add_modifier(p.SHOW_ONLY)
    if selection == "disabled":
        selected.add_modifier(p.DISABLE)
    obj = p.LazyUnion()(p.Cube(1).setDescriptor(Material("first")),
                        selected.setDescriptor(Material("selected")), last)
    path = tmp_path / "selection.3mf"
    write_3mf(obj, path)
    expected = {"direct": ["last"], "nested": ["selected"], "disabled": ["first", "last"]}[selection]
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    assert [n.get("name") for n in root.findall(".//{*}base")] == expected
    assert [m.material_name for m in PoscModel(obj, "assembly").get_viewer_models()] == expected


@pytest.mark.parametrize("background", [False, True])
def test_standalone_reference(tmp_path, background):
    anchor = p.Cube([8, 8, 30]).setDescriptor(Material("Anchor", physical=False))
    if background:
        anchor.add_modifier(p.TRANSPARENT)
    translated = p.Translate([40, 0, 0])(anchor)
    model = p.LazyUnion()(p.Cube(10), translated)
    path = tmp_path / "references.3mf"
    write_3mf(model, path, slicer_references=True)
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    base, ref = root.findall("{*}build/{*}item")
    assert base.get("printable", "1") == "1" and ref.get("printable") == "0"
    helper = root.find(".//{*}object[@name='Anchor']")
    assert helper.get("id") == ref.get("objectid")
    assert min(float(v.get("x")) for v in helper.findall(".//{*}vertex")) == 40
    assert all(c.get("objectid") != helper.get("id") for c in root.findall(".//{*}component"))
    with pytest.raises(ValueError, match="No printable"):
        write_3mf(translated, path)


def test_slicer_reference_cli(tmp_path, monkeypatch):
    path = tmp_path / "mixed"
    monkeypatch.setattr("sys.argv", ["example", "--3mf", "--slicer-references",
                                    "--no-view", "--output-base", str(path)])
    PoscMainRunner([fixture()], "example.py").run()
    with ZipFile(path.with_suffix(".3mf")) as archive:
        doc = ET.fromstring(archive.read("3D/3dmodel.model"))
    ref = doc.find("{*}build/{*}item[@printable='0']")
    assert ref.get("objectid") == doc.find(".//{*}object[@name='Guides']").get("id")
