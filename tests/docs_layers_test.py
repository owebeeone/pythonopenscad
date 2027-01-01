"""Check the reference diagrams against the vertices used by each sweep."""
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]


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


def test_sweep_guide_examples_render_independently():
    import re

    page = (ROOT / "docs/site/guides/curves.md").read_text(encoding="utf8")
    guide = page.split("## Extrude an analytic path\n", 1)[1].split("\n## ", 1)[0]
    examples = re.findall(r"^```python\n(.*?)^```", guide, re.M | re.S)
    assert len(examples) == 5
    for source, models in zip(examples, (("tapered", "sector"), ("part",), ("cone",), ("rough", "smooth"), ("part",))):
        namespace = {}
        exec(compile(source, "curves.md", "exec"), namespace)
        for name in models:
            assert namespace[name]._build_path({}).volume() > 0
