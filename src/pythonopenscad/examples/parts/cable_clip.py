"""Cable clip: a snap-in clip that screws to a desk or wall.

Shows how to fuse solids by overlapping them, cut right through a surface, and
check that the result is one piece.

Prints::

    x 0..34  y 0..12  z 0..10.4602  volume 1506.33 mm^3  pieces 1
"""
from pythonopenscad import Cube, Cylinder, generate_resources

CABLE = 6      # Cable diameter.
WALL = 2
WIDTH = 12     # Along the cable.
BASE = 3       # Thickness of the base.
HOOP_X, SCREW_X = 9, 26

bore_z = BASE + CABLE / 2


def along_y(radius, start, length):
    """A cylinder on the cable's axis."""
    return Cylinder(h=length, r=radius, _fn=64).rotate([-90, 0, 0]).translate([HOOP_X, start, bore_z])


# The hoop reaches 2 mm into the base, so they fuse instead of only touching.
body = Cube([34, WIDTH, BASE]) + along_y(CABLE / 2 + WALL, 0, WIDTH)

# Each cut starts before the surface and ends after it.
bore = along_y(CABLE / 2, -1, WIDTH + 2)
mouth = Cube([CABLE * 0.75, WIDTH + 2, 20]).translate([HOOP_X - CABLE * 0.375, -1, bore_z])
screw = Cylinder(h=BASE + 2, r=2, _fn=48).translate([SCREW_X, WIDTH / 2, -1])
countersink = Cylinder(h=2.01, r1=2, r2=4, _fn=48).translate([SCREW_X, WIDTH / 2, BASE - 2])

model = body - bore - mouth - screw - countersink
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="cable_clip.stl", png="cable_clip.png", axes=False)
    print(model.measure())
