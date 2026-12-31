import json

import pytest

import pythonopenscad as p
from pythonopenscad.materials import Material


def test_solid():
    m = p.Cube([2, 3, 4]).translate([1, 0, -1]).measure()
    assert (m.min, m.max, m.size, m.center) == ((1, 0, -1), (3, 3, 3), (2, 3, 4), (2, 1.5, 1))
    assert m.volume == pytest.approx(24) and m.area is None and m.pieces == 1
    assert str(m) == "x 1..3  y 0..3  z -1..3  volume 24 mm^3  pieces 1"
    with pytest.raises(AttributeError):
        m.volume = 3


def test_text_hides_rounding_noise():
    text = str(p.Cube(2, center=True).rotate([90, 0, 0]).translate([1, 1, 1]).measure())
    assert text == "x 0..2  y 0..2  z 0..2  volume 8 mm^3  pieces 1"


def test_pieces():
    cube = p.Cube(1)
    assert (cube + cube.translate([2, 0, 0])).measure().pieces == 2
    assert (cube + cube.translate([.5, 0, 0])).measure().pieces == 1


def test_flat_shape():
    m = (p.Square([4, 2]) - p.Square(1)).measure()
    assert m.dimensions == 2 and m.size == (4, 2) and m.volume is None
    assert m.area == pytest.approx(7)
    assert m.to_dict() == {"dimensions": 2, "min": [0, 0], "max": [4, 2], "size": [4, 2],
                           "center": [2, 1], "area": 7, "pieces": 1}
    assert "area 7 mm^2" in str(m)


def test_empty():
    m = (p.Cube(1) - p.Cube(3, center=True)).measure()
    assert (m.min, m.center, m.size, m.volume, m.pieces) == (None, None, (0, 0, 0), 0, 0)
    assert str(m) == "empty, volume 0 mm^3, pieces 0"
    json.dumps(m.to_dict(), allow_nan=False)


def test_mixed_dimensions():
    with pytest.raises(ValueError, match="separately"):
        p.LazyUnion()(p.Cube(1), p.Square(1)).measure()


def assembly():
    return p.LazyUnion()(
        p.Cube(2).setDescriptor(Material("Body")),
        p.Cube(1).translate([5, 0, 0]).setDescriptor(Material("Body")),
        p.Cube(1).translate([2, 0, 0]).setDescriptor(Material("Lid")),
        p.Cube(50).setDescriptor(Material("Guide", False)))


def test_materials_and_references(tmp_path):
    m = assembly().measure()
    assert m.volume == pytest.approx(10) and m.size == (6, 2, 2) and m.pieces == 2
    assert list(m.materials) == ["Body", "Lid"] and list(m.references) == ["Guide"]
    assert m.materials["Body"].volume == pytest.approx(9) and m.materials["Body"].pieces == 2
    assert m.references["Guide"].size == (50, 50, 50)
    with p.RenderSession() as session:
        assert session.measure(assembly()) == m
    with pytest.raises(RuntimeError):
        session.measure(p.Cube(1))


def test_json_matches_with_and_without_a_mesh_file(tmp_path):
    alone, shared = tmp_path / "alone.json", tmp_path / "shared.json"
    assert p.generate_resources(assembly(), measurements=alone) == {"measurements": alone}
    p.generate_resources(assembly(), measurements=shared, stl=tmp_path / "a.stl")
    data = json.loads(alone.read_text(encoding="utf-8"))
    assert data == json.loads(shared.read_text(encoding="utf-8"))
    assert data == {"format": "pythonopenscad-measurements", "version": 1, "units": "mm",
                    **assembly().measure().to_dict()}
    p.generate_resources(p.Square(3), measurements=alone, scad=tmp_path / "a.scad")
    assert json.loads(alone.read_text(encoding="utf-8"))["area"] == 9
