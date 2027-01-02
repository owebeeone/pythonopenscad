"""Pen grip whose outline changes along its length.

Shows a ``PathFactory``, which supplies an exact outline for every height. This
one starts round, spreads into an oval for the fingers, and ends round.

Prints::

    x -9..9  y -6.5..6.5  z 0..40  volume 3915.25 mm^3  pieces 1
"""
import math

from pythonopenscad import Cylinder, Linear_Extrude, generate_resources
from pythonopenscad.path import Contour, EllipticalArc, Path, PathFactory, PathFactoryLayer, SourceSegment

LENGTH = 40
END = 6.5            # Radius at both ends.
WIDER, FLATTER = 2.5, 0.7
PEN = 4.2            # Radius of the pen, with clearance.


class Grip(PathFactory):
    """An oval that depends on r, which runs from 0 at the bottom to 1 at the top."""

    def samples(self):
        return 0.0, 0.5, 1.0   # Heights that must be included. Others are added as needed.

    def layer(self, r):
        swell = math.sin(math.pi * r)
        oval = EllipticalArc(0j, END + WIDER * swell, (END - FLATTER * swell) * 1j, 0.0, math.tau)
        # The default tolerance of 0.0001 mm would add far more layers than a printer can use.
        outline = Path((Contour((SourceSegment.from_curve("wall", oval),)),), tolerance=0.01)
        return PathFactoryLayer(LENGTH * r, outline)

    def derivative(self, r, address):
        """How a point on the wall moves as r grows, for smooth shading."""
        angle, change = math.tau * address.t, math.pi * math.cos(math.pi * r)
        return WIDER * change * math.cos(angle), -FLATTER * change * math.sin(angle), LENGTH


bore = Cylinder(h=LENGTH + 2, r=PEN, _fn=96).translate([0, 0, -1])
model = Linear_Extrude(path=Grip(), path_fn=96) - bore
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="pen_grip.stl", glb="pen_grip.glb", png="pen_grip.png", axes=False)
    print(model.measure())
