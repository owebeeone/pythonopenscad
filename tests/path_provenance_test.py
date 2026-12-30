import sys

import pytest

import pythonopenscad as p

path = pytest.importorskip("pythonopenscad_path")
if not hasattr(path, "SourceLocation"):
    pytest.skip("requires Path provenance", allow_module_level=True)


def outline():
    vertices = (2, 4, 4+2j, 2+2j, 2)
    return path.Path((path.Contour(tuple(
        path.SourceSegment.from_curve(str(i), path.Line(a, b))
        for i, (a, b) in enumerate(zip(vertices, vertices[1:])))),))


@pytest.mark.parametrize("make", [p.Linear_Extrude, p.Rotate_Extrude, p.linear_extrude, p.rotate_extrude])
def test_use_sites(make, monkeypatch):
    shape = outline()
    line = sys._getframe().f_lineno
    first = make(10, path=shape)
    second = make(10, path=shape)
    assert first.provenance == path.SourceLocation(__file__, line+1)
    assert second.provenance == path.SourceLocation(__file__, line+2)
    assert first == second
    monkeypatch.setattr(path, "capture_provenance", lambda: pytest.fail("recaptured"))
    supplied = path.SourceLocation("model.py", 42)
    adapted = make(10, path=shape, provenance=supplied)
    assert adapted.provenance is supplied
    assert make(10, path=shape, provenance=None).provenance is None
    assert adapted.dumps() == first.dumps()
    assert "model.py" not in adapted.dumps()


def test_profile_location():
    edge = path.SourceSegment.from_curve("side", path.Line(0j, 5j))
    line = sys._getframe().f_lineno
    profile = p.ExtrusionProfile((edge,))
    assert profile.provenance == path.SourceLocation(__file__, line+1)
    assert profile == p.ExtrusionProfile((edge,), provenance=None)


def test_svg_split_intervals(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "docs/interactive"))
    from diagram import diagram
    from xml.etree import ElementTree

    def rectangle(name, a, b):
        points = (a, complex(b.real, a.imag), b, complex(a.real, b.imag), a)
        return path.Contour(tuple(
            path.SourceSegment.from_curve(name+str(i), path.Line(x, y))
            for i, (x, y) in enumerate(zip(points, points[1:]))))

    # Expansion merges the smaller box into the middle of the long upper edge.
    original = path.Path((rectangle("long", 0j, 12+3j), rectangle("tab", 5+4j, 7+6j)))
    links = {s.id: "#" + s.id for contour in original.contours for s in contour.segments}
    links[None] = "#offset"
    svg = ElementTree.fromstring(diagram(original.offset(.8), links))
    groups = [a for a in svg if a.get("data-edges") == "long2"]
    assert len(groups) == 1
    parts = groups[0].findall("{*}path")
    assert len(parts) == 2
    ranges = sorted(tuple(map(float, part.get("data-range").split())) for part in parts)
    assert ranges[0][1] < ranges[1][0]
    assert all(part.get("d").startswith("M") for part in parts)
