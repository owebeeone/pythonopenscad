"""The public geometry namespace must share types with the sweep implementation."""

import subprocess
import sys

import pytest

from pythonopenscad import path


def test_public_types_are_shared():
    native = pytest.importorskip("pythonopenscad_path")
    if not hasattr(native, "Path"):
        pytest.skip("requires analytic Path")
    for name in path.__all__:
        if name != "supports_extrusion":
            assert getattr(path, name) is getattr(native, name)
    if hasattr(native, "PathFactorySamplingContext"):
        assert path.PathFactorySamplingContext is native.PathFactorySamplingContext
        assert path.PathFactory is native.PathFactory


def test_without_lofter(monkeypatch):
    monkeypatch.setitem(sys.modules, "pythonopenscad_lofter", None)
    assert not path.supports_extrusion()
    assert path.Line(0j, 1j).end == 1j


def test_converter_only_installation():
    subprocess.run([sys.executable, "-c", """
import sys
sys.modules["pythonopenscad_path"] = None
sys.modules["pythonopenscad_lofter"] = None
from pythonopenscad import path
from pythonopenscad.path import Line, EllipticalArc, QuadraticBezier, CubicBezier
assert not path.supports_extrusion()
assert not hasattr(path, "Path")
assert Line is path.Line
assert Line(0j, 2j).evaluate(.5).tolist() == [0., 1.]
"""], check=True)
