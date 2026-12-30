"""Public geometry types come from the same bundle as the sweep implementation."""
import subprocess
import sys

from pythonopenscad import _path_import, path


def test_public_types_are_shared():
    for name in _path_import.__all__:
        assert getattr(path, name) is getattr(_path_import, name)


def test_external_packages_cannot_override_bundle():
    subprocess.run([sys.executable, "-c", """
import sys
from types import ModuleType
foreign = sys.modules["pythonopenscad_path"] = ModuleType("pythonopenscad_path")
foreign.Path = object
sys.modules["pythonopenscad_lofter"] = None
from pythonopenscad import path, Linear_Extrude
assert path.supports_extrusion()
assert path.Path is not foreign.Path
points = (0j, 1+0j, 1j, 0j)
edges = tuple(path.SourceSegment.from_curve(str(i), path.Line(a, b))
              for i, (a, b) in enumerate(zip(points, points[1:])))
outline = path.Path((path.Contour(edges),))
assert Linear_Extrude(path=outline, height=2)._build_path({}).volume() > 0
"""], check=True)
