"""DXF input through the public Import node."""

import math

import ezdxf
import manifold3d as m3d
import pytest

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, RenderContextCrossSection, manifold_to_stl


def test_import_dxf_layer_and_extrude(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = "cut profile.DXF"
    drawing = ezdxf.new("R2010", units=1)
    model = drawing.modelspace()
    model.add_lwpolyline([(0, 0), (20, 0), (20, 20), (0, 20)], close=True,
                        dxfattribs={"layer": "CUT"})
    model.add_circle((10, 10), 4, dxfattribs={"layer": "CUT"})
    model.add_text("engraving external to the cut profile", dxfattribs={"layer": "NOTES"})
    drawing.saveas(path)

    node = p.Import(file=path, layer="CUT", convexity=4)
    renderer = M3dRenderer()
    profile = node.renderObj(renderer)
    assert isinstance(profile, RenderContextCrossSection)
    assert profile.get_bbox() == pytest.approx((0, 0, 20, 20))
    solid = p.Linear_Extrude(height=2)(node).renderObj(renderer).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    assert solid.bounding_box() == pytest.approx((0, 0, 0, 20, 20, 2))
    assert solid.volume() == pytest.approx(2 * (400 - math.pi * 4**2), abs=.4)
    source = str(node)
    assert 'file="cut profile.DXF"' in source
    assert 'layer="CUT"' in source
    assert "convexity=4" in source
    assert not p.Import(file=path, layer="missing").renderObj(renderer).get_solids()
    assert not p.Import(file=path, layer="cut").renderObj(renderer).get_solids()


def test_disabled_dxf_does_not_read_missing_file(tmp_path):
    node = p.Import(str(tmp_path / "missing.dxf"))
    renderer = M3dRenderer()
    with pytest.raises(FileNotFoundError):
        node.renderObj(renderer)
    assert not node.add_modifier(p.DISABLE).renderObj(renderer).get_solids()


def test_import_dxf_block_with_spline_and_hatch_hole(tmp_path):
    path = tmp_path / "curved-profile.dxf"
    drawing = ezdxf.new()
    drawing.layers.new("CUT")
    block = drawing.blocks.new("curved-profile")
    block.add_open_spline([(0, 0), (5, 10), (10, 0)], degree=2)
    block.add_line((10, 0), (0, 0))
    hatch = block.add_hatch()
    hatch.paths.add_edge_path().add_arc((5, 2), 1, 0, 360)
    model = drawing.modelspace()
    model.add_blockref("curved-profile", (12, 3), dxfattribs={"layer": "CUT"})
    drawing.saveas(path)

    node = p.Import(str(path), layer="CUT")
    renderer = M3dRenderer()
    solid = p.Linear_Extrude(height=3)(node).renderObj(renderer).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    assert solid.bounding_box() == pytest.approx((12, 3, 0, 22, 8, 3))
    assert solid.volume() == pytest.approx(100 - 3 * math.pi, abs=.4)
    mesh_path = tmp_path / "curved-profile.stl"
    manifold_to_stl(solid, str(mesh_path))
    imported = p.Import(str(mesh_path)).renderObj(renderer).get_solid_manifold()
    assert imported.volume() == pytest.approx(solid.volume(), rel=1e-6)
    assert 'layer="CUT"' in str(node)
