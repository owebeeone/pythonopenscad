"""Exact outlines for ``Linear_Extrude(path=...)`` and ``Rotate_Extrude(path=...)``.

Points are complex numbers, ``x + y*1j``. Each curve starts where the previous
one ends, and the last one returns to the start. A slot 24 long and 8 wide::

    import math
    from pythonopenscad import Linear_Extrude
    from pythonopenscad.path import Contour, EllipticalArc, Line, Path, SourceSegment

    curves = (
        Line(-8-4j, 8-4j), EllipticalArc(8+0j, 4, 4j, -math.pi / 2, math.pi),
        Line(8+4j, -8+4j), EllipticalArc(-8+0j, 4, 4j, math.pi / 2, math.pi),
    )
    segments = tuple(SourceSegment.from_curve(f"edge-{i}", curve) for i, curve in enumerate(curves))
    slot = Path((Contour(segments),))
    part = Linear_Extrude(height=2, path=slot)

The arguments of ``EllipticalArc`` are the center, the x and y axes, the start
angle and the sweep, which is how far the arc turns and not where it ends. Both
angles are in radians. A circle of radius r has the axes ``r`` and ``r * 1j``.
Pass ``slot.offset(1.5)`` as the path to move the outline outward.
"""
from ._path_import import *
from ._path_import import __all__ as _exports

__all__ = [*_exports, "supports_extrusion"]

# Show the public import location in signatures and help.
for _name in _exports:
    if isinstance(globals()[_name], type):
        globals()[_name].__module__ = __name__
del _name


def supports_extrusion():
    """Retained for clients that also support older converter-only installations."""
    return True
