"""Pump gasket with exact arcs.

Shows an outline built from lines and arcs instead of short segments, and
offsetting it to make an opening with an even border.

Prints::

    x -40..40  y -25..25  z 0..2  volume 3980.14 mm^3  pieces 1
"""
import math

from pythonopenscad import Linear_Extrude, generate_resources
from pythonopenscad.path import Contour, EllipticalArc, Line, Path, SourceSegment

LENGTH, WIDTH, CORNER = 80, 50, 14
BORDER, THICKNESS = 10, 2
BOLT = 2.1   # Radius of the bolt holes.


def contour(name, *curves):
    """One closed loop. Each curve starts where the previous one ends."""
    return Contour(tuple(SourceSegment.from_curve(f"{name}-{i}", curve) for i, curve in enumerate(curves)))


def corner(x, y, start):
    # Center, x axis, y axis, start angle, and how far it turns, in radians.
    return EllipticalArc(complex(x, y), CORNER, CORNER * 1j, start, math.pi / 2)


# Points are complex numbers, x + y*1j. This goes counterclockwise.
x, y = LENGTH / 2, WIDTH / 2
a, b = x - CORNER, y - CORNER
outline = Path((contour(
    "edge",
    Line(complex(-a, -y), complex(a, -y)), corner(a, -b, -math.pi / 2),
    Line(complex(x, -b), complex(x, b)), corner(a, b, 0),
    Line(complex(a, y), complex(-a, y)), corner(-a, b, math.pi / 2),
    Line(complex(-x, b), complex(-x, -b)), corner(-a, -b, math.pi),
),))

middle = BORDER / 2
bolts = Path(tuple(
    contour(f"bolt-{i}", EllipticalArc(center, BOLT, BOLT * 1j, 0, math.tau))
    for i, center in enumerate((x - middle, (y - middle) * 1j, middle - x, (middle - y) * 1j))
))


def cutter(path):
    return Linear_Extrude(height=THICKNESS + 2, path=path).translate([0, 0, -1])


# A negative offset moves the outline inward, and keeps its corners round.
model = Linear_Extrude(height=THICKNESS, path=outline) - cutter(outline.offset(-BORDER)) - cutter(bolts)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="gasket.stl", glb="gasket.glb", png="gasket.png", axes=False)
    print(model.measure())
