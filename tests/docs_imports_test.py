"""Execute the import guide and standalone gists without an OpenGL display."""
from pathlib import Path
import re
import runpy
import sys

from PIL import Image
import pytest

from pythonopenscad import Import
from pythonopenscad.m3dapi import M3dRenderer

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/gists_imports"


def read_solid(filename):
    return Import(filename).renderObj(M3dRenderer()).get_solid_manifold()


@pytest.mark.parametrize("title,output,bounds", [
    ("Import a static GLB", "placed.glb", (6, -4, 0, 14, 4, 8)),
    ("Import a 3MF assembly", "bored.3mf", (-18, -18, 0, 18, 18, 14)),
    ("Heightmaps", "peak.stl", (-1, -1, -1, 1, 1, 4)),
])
def test_import_guide(tmp_path, monkeypatch, title, output, bounds):
    monkeypatch.chdir(tmp_path)
    guide = (ROOT / "docs/site/guides/importing.md").read_text(encoding="utf8")
    section = guide.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]
    source, = re.findall(r"^```python\n(.*?)^```", section, re.M | re.S)
    exec(compile(source, "importing.md", "exec"), {})
    assert read_solid(output).bounding_box() == pytest.approx(bounds)


@pytest.mark.parametrize("name,output", [
    ("glb_roundtrip", "placed.glb"), ("three_mf", "flanges.3mf"), ("heightmap", "ridges.glb"),
])
def test_import_gist(tmp_path, monkeypatch, name, output):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [name])
    runpy.run_path(str(EXAMPLES / f"{name}.py"), run_name="__main__")
    solid = read_solid(output)
    assert solid.volume() > 0
    if name == "glb_roundtrip":
        assert solid.bounding_box() == pytest.approx((5, -15, 0, 35, 15, 28))
        assert (solid.to_mesh64().run_flags & 2).all()
    elif name == "three_mf":
        assert [part.genus() for part in solid.decompose()] == [7, 7]
    else:
        left, right = sorted(solid.decompose(), key=lambda part: part.bounding_box()[0])
        assert left.bounding_box()[5] == pytest.approx(right.bounding_box()[5], abs=15/510)
    with Image.open(EXAMPLES / f"{name}.png") as image:
        assert image.size == (800, 600)
        assert image.convert("L").getextrema()[0] < 150
