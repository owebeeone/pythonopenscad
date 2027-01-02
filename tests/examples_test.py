"""Every shipped part runs and still has the measurements in its docstring."""
import importlib
from pathlib import Path
import pkgutil
import re
import runpy

import pytest

import pythonopenscad as p
from pythonopenscad import resources
from pythonopenscad.examples import parts

ROOT = Path(__file__).resolve().parents[1]
NAMES = [m.name for m in pkgutil.iter_modules(parts.__path__)]
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def numbers(text):
    return [float(v) for v in NUMBER.findall(text.replace("..", " "))]


@pytest.mark.parametrize("name", NAMES)
def test_part(name, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    # The pictures need a graphics context. Everything else runs as written.
    monkeypatch.setattr(resources, "_write_png", lambda *_: None)
    module = runpy.run_module(f"{parts.__name__}.{name}", run_name="__main__")
    only, = module["PYTHONOPENSCAD_MODELS"]
    assert only is module["model"]
    printed = capsys.readouterr().out.splitlines()
    block = module["__doc__"].split("Prints::\n\n")[1]
    recorded = [line.strip() for line in block.splitlines() if line.strip()]
    if name == "house_number":
        # The shape of the digits depends on the installed fonts.
        printed, recorded = ([line.split("volume")[0] for line in lines[:1]] for lines in (printed, recorded))
    assert len(printed) == len(recorded)
    for got, expected in zip(printed, recorded):
        assert NUMBER.sub("#", got) == NUMBER.sub("#", expected)
        assert numbers(got) == pytest.approx(numbers(expected), rel=1e-3, abs=1e-3)
    assert any(path.suffix in (".stl", ".3mf", ".glb") for path in tmp_path.iterdir())


def test_index_and_pictures():
    listed = set(re.findall(r"``(\w+)``", parts.__doc__)) - {"model", "PYTHONOPENSCAD_MODELS"}
    assert listed == set(NAMES)
    if (ROOT / "assets/parts").is_dir():
        assert {f.stem for f in (ROOT / "assets/parts").glob("*.png")} == set(NAMES)


def test_materials_do_not_overlap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("screw_box", "house_number", "screwdriver_handle", "warning_sign", "sensor_board", "led_strip"):
        measured = importlib.import_module(f"{parts.__name__}.{name}").model.measure()
        total = sum(m.volume for m in measured.materials.values())
        assert total == pytest.approx(measured.volume, rel=1e-6), name


def test_gists_list_their_models():
    for source in (Path(p.__file__).parent / "examples").glob("gists_*/*.py"):
        if source.name != "__init__.py":
            assert re.search(r"^PYTHONOPENSCAD_MODELS = \[\w+", source.read_text(encoding="utf-8"), re.M), source


def test_packaged_gists_match_the_repository():
    if not (ROOT / "examples").is_dir():
        pytest.skip("Repository only")
    package = Path(p.__file__).parent / "examples"
    for source in (ROOT / "examples").glob("gists_*/*.py"):
        assert (package / source.relative_to(ROOT / "examples")).read_text() == source.read_text(), source
