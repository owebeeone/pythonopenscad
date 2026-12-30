import sys
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PIL import Image
from stl import mesh

import pythonopenscad as p
from pythonopenscad import resources
from pythonopenscad.materials import Material


def test_scad_only_and_invalid_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "export_regions", lambda _: pytest.fail("Unexpected render"))
    path = tmp_path / "test.scad"
    assert p.generate_resources(p.Square(1), scad=path) == {"scad": path}
    assert "square" in path.read_text()
    with pytest.raises(ValueError):
        p.generate_resources(p.Cube(1))
    with pytest.raises(ValueError):
        p.generate_resources(p.Cube(1), png=path, scad=path)


def test_shared_render(tmp_path, monkeypatch):
    render = Mock(wraps=resources.export_regions)
    monkeypatch.setattr(resources, "export_regions", render)
    preview = Mock()
    monkeypatch.setattr(resources, "_write_png", preview)
    obj = p.LazyUnion()(p.Cube(2).setDescriptor(Material("Body")),
                        p.Cube(4).setDescriptor(Material("Reference", False)))
    out = p.generate_resources(obj, png=tmp_path / "part.png", stl=tmp_path / "part.stl",
                               three_mf=tmp_path / "part.3mf", scad=tmp_path / "part.scad")
    render.assert_called_once_with(obj)
    assert len(preview.call_args.args[0]) == 2
    assert mesh.Mesh.from_file(str(out["stl"])).get_mass_properties()[0] == pytest.approx(8)
    with ZipFile(out["three_mf"]) as archive:
        assert b"Reference" in archive.read("3D/3dmodel.model")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows bitmap context")
def test_no_window_all_outputs(tmp_path, monkeypatch):
    from OpenGL import GLUT, WGL
    monkeypatch.setattr(GLUT, "glutCreateWindow", lambda *_: pytest.fail("Created a window"))
    paths = {fmt: tmp_path / ("part." + ext) for fmt, ext in
             [("png", "png"), ("stl", "stl"), ("three_mf", "3mf"), ("scad", "scad")]}
    for axes in (False, True):
        assert p.generate_resources(p.Cube(2), **paths, width=321, height=240, axes=axes) == paths
        assert not WGL.wglGetCurrentContext()
        with Image.open(paths["png"]) as image:
            assert image.size == (321, 240)
            assert image.getpixel((160, 120)) != image.getpixel((0, 0))
            pixels = image.tobytes()
        if not axes:
            plain = pixels
        else:
            assert plain != pixels


def test_preview_stl_selects_exact_reference_names(tmp_path):
    obj = p.LazyUnion()(
        p.Cube(1).setDescriptor(Material("plate")),
        p.Cube(1).translate([2, 0, 0]).setDescriptor(Material("anchor", False)),
        p.Cube(1).translate([4, 0, 0]).setDescriptor(Material("an", False)))
    for names, expected in [((), 1), ("anchor", 3), (("anchor",), 3)]:
        path = tmp_path / "preview.stl"
        p.generate_resources(obj, stl=path, stl_references=names)
        assert mesh.Mesh.from_file(str(path)).x.max() == expected


def test_3mf_corner_colours_for_references_and_solids(tmp_path):
    from xml.etree import ElementTree as ET
    import manifold3d as m3d
    from pythonopenscad.threemf import write_3mf_regions

    solid = m3d.Manifold.cube().set_properties(
        7, lambda pt, _: [0, 0, 0, pt[0], 0, 1 - pt[0], 1])
    path = tmp_path / "mixed.3mf"
    write_3mf_regions([("plate", True, solid), ("anchor", False, solid)], path)
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    groups = {group.get("id"): [c.get("color") for c in group]
              for group in root.findall(".//{*}colorgroup")}
    for name in ("plate", "anchor"):
        obj = root.find(f".//{{*}}object[@name='{name}']")
        xs = [float(v.get("x")) for v in obj.findall(".//{*}vertex")]
        assert len(xs) == 8
        for tri in obj.findall(".//{*}triangle"):
            for i in (1, 2, 3):
                index = int(tri.get(f"p{i}", tri.get("p1")))
                expected = "#FF0000" if xs[int(tri.get(f"v{i}"))] else "#0000FF"
                assert groups[tri.get("pid")][index] == expected
