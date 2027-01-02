"""Spiral planter: a twisted, flared pot with a drain hole.

Shows ``twist``, ``scale`` and ``slices``, an even wall with ``offset``, and how
to leave a floor in a twisted shape.

Prints::

    x -39.9112..39.9112  y -40.997..40.997  z 0..80  volume 63206 mm^3  pieces 1
"""
from pythonopenscad import Circle, Cube, Cylinder, Union, generate_resources

HEIGHT, WALL, FLOOR = 80, 2.4, 3
LOBES = 10

petals = Union()(*[Circle(r=8, _fn=48).translate([24, 0, 0]).rotate([0, 0, 360 * i / LOBES]) for i in range(LOBES)])
outline = Circle(r=26, _fn=96) + petals


def twisted(shape):
    # More slices make the twist smoother. Go above the rim, to trim it later.
    return shape.linear_extrude(height=HEIGHT + 5, twist=60, scale=1.3, slices=85)


# Moving the cavity up would turn it out of step with the outside. Extrude both
# from z=0, and take the floor out of the cavity instead.
below_floor = Cube([200, 200, FLOOR]).translate([-100, -100, 0])
cavity = twisted(outline.offset(r=-WALL)) - below_floor
above_rim = Cube([200, 200, 20]).translate([-100, -100, HEIGHT])
drain = Cylinder(h=FLOOR + 2, r=4, _fn=48).translate([0, 0, -1])

model = twisted(outline) - cavity - above_rim - drain
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="spiral_planter.stl", png="spiral_planter.png", axes=False)
    print(model.measure())
