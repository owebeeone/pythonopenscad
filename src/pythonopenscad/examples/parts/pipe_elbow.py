"""Pipe elbow: a hollow 90 degree bend with straight ends.

Shows a partial ``rotate_extrude``, and building the outside and the inside
separately so that the bore stays clear all the way through.

Prints::

    x -18..42  y -18..42  z -12..12  volume 11469.2 mm^3  pieces 1
"""
from pythonopenscad import Circle, Cylinder, generate_resources

BORE, WALL = 10, 2     # Inner radius, and wall thickness.
BEND = 30              # From the centre of the bend to the middle of the pipe.
STRAIGHT = 18


def pipe(radius, extra=0):
    """A solid bend with straight ends, longer by ``extra`` at each end."""
    # The profile's distance from x=0 becomes its distance from the z axis.
    bend = Circle(r=radius, _fn=64).translate([BEND, 0, 0]).rotate_extrude(angle=90, _fn=128)
    # Overlap the bend by 0.5 mm so that the pieces fuse.
    straight = Cylinder(h=STRAIGHT + extra + 0.5, r=radius, _fn=64)
    first = straight.rotate([90, 0, 0]).translate([BEND, 0.5, 0])
    second = straight.rotate([0, -90, 0]).translate([0.5, BEND, 0])
    return bend + first + second


# Subtracting one finished tube from another would leave a wall inside the bore.
model = pipe(BORE + WALL) - pipe(BORE, extra=1)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="pipe_elbow.stl", png="pipe_elbow.png", axes=False)
    print(model.measure())
