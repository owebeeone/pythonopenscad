"""Electronics box with a lid that screws on.

Shows rounded corners with ``Hull``, hollowing, blind holes, a lid with
clearance, and two named parts in one 3MF file. It also checks that the closed
lid doesn't collide with the base.

Prints::

    x -35..35  y -25..83  z 0..25  volume 30515.8 mm^3  pieces 2
    Collision: 0.0 mm^3
"""
from pythonopenscad import Cube, Cylinder, Hull, LazyUnion, RenderSession, Union
from pythonopenscad.materials import Material

LENGTH, WIDTH, HEIGHT = 70, 50, 25   # Outside, without the lid.
WALL, FLOOR, CORNER = 2, 2, 5
LID, LIP, CLEARANCE = 2.5, 2, 0.25
POST = 4                             # Radius of the screw posts.
PILOT, SCREW = 1.25, 1.7             # Radii for M3 self-tapping screws.


def rounded_block(length, width, height, radius):
    """A block centred in x and y, with rounded vertical edges."""
    x, y = length / 2 - radius, width / 2 - radius
    corner = Cylinder(h=height, r=radius, _fn=48)
    return Hull()(*[corner.translate([sx * x, sy * y, 0]) for sx in (-1, 1) for sy in (-1, 1)])


def at_screws(shape):
    x, y = LENGTH / 2 - CORNER - 0.5, WIDTH / 2 - CORNER - 0.5
    return Union()(*[shape.translate([sx * x, sy * y, 0]) for sx in (-1, 1) for sy in (-1, 1)])


outside = rounded_block(LENGTH, WIDTH, HEIGHT, CORNER)
cavity = rounded_block(LENGTH - 2 * WALL, WIDTH - 2 * WALL, HEIGHT, CORNER - WALL).translate([0, 0, FLOOR])
posts = at_screws(Cylinder(h=HEIGHT, r=POST, _fn=48))
# These stop 10 mm down, so the floor stays closed.
pilots = at_screws(Cylinder(h=11, r=PILOT, _fn=24).translate([0, 0, HEIGHT - 10]))
# Add the posts after hollowing the box, then drill them.
base = outside - cavity + posts - pilots

# The lid is modelled closed, on top of the base. Its lip locates it inside.
gap = 2 * (WALL + CLEARANCE)
plate = rounded_block(LENGTH, WIDTH, LID, CORNER).translate([0, 0, HEIGHT])
lip = rounded_block(LENGTH - gap, WIDTH - gap, LIP + 1, CORNER - WALL).translate([0, 0, HEIGHT - LIP])
lip -= rounded_block(LENGTH - gap - 3, WIDTH - gap - 3, LIP + 2, 1.5).translate([0, 0, HEIGHT - LIP - 1.5])
around_posts = at_screws(Cylinder(h=LIP + 1, r=POST + CLEARANCE, _fn=48).translate([0, 0, HEIGHT - LIP - 1]))
screws = at_screws(Cylinder(h=LID + 2, r=SCREW, _fn=24).translate([0, 0, HEIGHT - 1]))
lid = plate + (lip - around_posts) - screws

# Turn the lid over so that its flat face is on the bed, beside the base.
lid_to_print = lid.translate([0, 0, -HEIGHT - LID]).rotate([180, 0, 0]).translate([0, WIDTH + 8, 0])

model = LazyUnion()(
    base.color("steelblue").setDescriptor(Material("Shell", part="Base")),
    lid_to_print.color("steelblue").setDescriptor(Material("Shell", part="Lid")),
)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    # The session shares the finished shapes between these files.
    with RenderSession() as session:
        session.generate_resources(model, three_mf="screw_box.3mf", png="screw_box.png", axes=False)
        session.generate_resources(base, stl="screw_box_base.stl")
        session.generate_resources(lid_to_print, stl="screw_box_lid.stl")
        print(session.measure(model))
        print("Collision:", round(session.measure(base * lid).volume, 3) + 0.0, "mm^3")
