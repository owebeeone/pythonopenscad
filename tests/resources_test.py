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
