"""Rotating rings: a gyroscope toy that prints already assembled.

Shows a revolved profile, a gap that keeps moving parts apart, and using the
number of pieces to check that nothing has fused.

Each ring is a slice of a hollow ball. The ring inside it is wider at the
middle than the opening at the top, so it can spin but not fall out.

Prints::

    x -30..30  y -30..30  z 0..14  volume 30094.5 mm^3  pieces 4
"""
from pythonopenscad import Circle, Square, Union, generate_resources

HEIGHT = 14
WALL = 4
GAP = 0.4   # Raise this if the rings stick together on your printer.
OUTER, RINGS = 30, 4


def ring(radius):
    """The right half of a slice through the ring, turned around the z axis."""
    slab = Square([radius + 1, HEIGHT]).translate([0, -HEIGHT / 2, 0])
    shell = Circle(r=radius, _fn=128) - Circle(r=radius - WALL, _fn=128)
    return (shell * slab).rotate_extrude(_fn=128)


radii = [OUTER - i * (WALL + GAP) for i in range(RINGS)]
model = Union()(*[ring(r) for r in radii]).translate([0, 0, HEIGHT / 2])
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="rotating_rings.stl", png="rotating_rings.png", axes=False)
    print(model.measure())
    assert model.measure().pieces == RINGS
