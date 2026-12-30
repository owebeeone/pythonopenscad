"""3MF build instances through the public geometry importer."""
import shutil
import subprocess
from zipfile import ZipFile

import pytest
from lxml import etree
from anchorscad_lib.threemf import schema
import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer
from pythonopenscad.threemf import write_3mf


def render(model):
    return model.renderObj(M3dRenderer()).get_solid_manifold()


def assembly(tmp_path, items, *, unit="millimeter", part="3D/3dmodel.model", edit=None):
    path = tmp_path / "assembly.3MF"
    write_3mf(p.Cube([2, 3, 4]), path)
    with ZipFile(path) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    root = etree.fromstring(contents.pop("3D/3dmodel.model"))
    root.set("unit", unit)
    build = root.find("{*}build")
    build.clear()
    for attrs in items:
        etree.SubElement(build, f"{{{schema.ns.xml}}}item", **attrs)
    if edit:
        edit(root)
    contents[part] = etree.tostring(root)
    contents["_rels/.rels"] = contents["_rels/.rels"].replace(b"3D/3dmodel.model", part.encode())
    with ZipFile(path, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    return p.Import(str(path))


def item(x, **kwargs):
    return dict(objectid="3", transform=f"1 0 0 0 1 0 0 0 1 {x} 0 0", **kwargs)


def test_union_instances_and_boolean(tmp_path):
    model = assembly(tmp_path, [item(0), item(1), item(10, printable="0")])
    result = render(model)
    assert result.volume() == pytest.approx(60)
    assert len(result.decompose()) == 2
    assert result.bounding_box() == pytest.approx((0, 0, 0, 12, 3, 4))
    assert render(p.Difference()(model, p.Cube(1))).volume() == pytest.approx(59)


def test_nested_component_placement_and_units(tmp_path):
    def nest(root):
        root.find(".//{*}component").set("transform", "1 0 0 0 1 0 0 0 1 2 0 0")
        obj = etree.SubElement(root.find("{*}resources"), f"{{{schema.ns.xml}}}object", id="4")
        components = etree.SubElement(obj, f"{{{schema.ns.xml}}}components")
        etree.SubElement(components, f"{{{schema.ns.xml}}}component", objectid="3",
                         transform="0 1 0 -1 0 0 0 0 1 0 0 0")
    model = assembly(tmp_path, [dict(item(5), objectid="4")], edit=nest,
                     unit="centimeter", part="3D/assembly.model")
    assert render(model).bounding_box() == pytest.approx((20, 20, 0, 50, 40, 40))


def test_reflection(tmp_path):
    model = assembly(tmp_path, [dict(item(0), transform="-1 0 0 0 1 0 0 0 1 0 0 0")])
    assert render(model).volume() == pytest.approx(24)
    assert render(model).bounding_box()[0] == -2


def test_bad_indices(tmp_path):
    def corrupt(root):
        root.find(".//{*}triangle").set("v1", "9999")
    with pytest.raises(ValueError, match="Invalid 3MF mesh"):
        render(assembly(tmp_path, [item(0)], edit=corrupt))


def test_openscad_parity(tmp_path):
    openscad = shutil.which("openscad")
    if not openscad:
        pytest.skip("OpenSCAD executable unavailable")
    # Use direct build references for this comparison. OpenSCAD 2026.06.12
    # adds a unit of Z to an identity component wrapping the same mesh.
    model = assembly(tmp_path, [dict(item(x), objectid="2") for x in (0, 1, 10)])
    scad, stl = tmp_path / "build.scad", tmp_path / "build.stl"
    model.write(scad)
    subprocess.run([openscad, "-o", str(stl), str(scad)], check=True, capture_output=True, timeout=30)
    reference = render(p.Import(str(stl)))
    assert render(model).volume() == pytest.approx(reference.volume())
    assert render(model).bounding_box() == pytest.approx(reference.bounding_box())


def test_written_assembly_roundtrip(tmp_path):
    path = tmp_path / "roundtrip.3mf"
    original = p.Cube([4, 5, 6]).translate([1, 2, -3])
    write_3mf(original, path)
    result = render(p.Import(str(path)))
    assert result.bounding_box() == pytest.approx(render(original).bounding_box())
    assert result.volume() == pytest.approx(120)


def test_unbuilt_resource_is_ignored(tmp_path):
    def unused(root):
        from copy import deepcopy
        resources = root.find("{*}resources")
        mesh = deepcopy(resources.find("{*}object"))
        mesh.set("id", "4")
        for v in mesh.findall(".//{*}vertex"):
            v.set("x", str(float(v.get("x")) + 100))
        resources.append(mesh)
    assert render(assembly(tmp_path, [item(0)], edit=unused)).volume() == pytest.approx(24)
