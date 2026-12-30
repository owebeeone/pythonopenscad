"""Check the reference diagrams against the vertices used by each sweep."""
from pathlib import Path
import runpy

import pytest

from pythonopenscad import path

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not path.supports_extrusion() or not hasattr(path, "SourceLocation"),
    reason="requires analytic sweeps and source locations")


@pytest.mark.parametrize("kind,count", [("profile", 22), ("factory", 33)])
def test_reference_sections(kind, count, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "docs/interactive"))
    from layers import checked_layers

    source = ROOT / f"examples/gists_paths/{kind}.py"
    model = runpy.run_path(str(source))["model"]
    layers = checked_layers(model, kind)
    assert len(layers) == count
    assert all(layer.driver.provenance.filename == str(source) for layer in layers)
    assert all(layer.boundary.bounds() for layer in layers)
    assert layers[0].position == 0
    if kind == "profile":
        assert [section.position for section in layers[10:12]] == [3, 3]
        assert [section.value for section in layers[10:12]] == [.6, .2]
        assert layers[-1].position == 8
    else:
        assert set(model.path.samples()) < {layer.value for layer in layers}
        assert layers[-1].position == 150
        assert layers[0].boundary.bounds()[1] == (6, 2)
        assert layers[-1].boundary.bounds()[1] == (10, 5)
