"""Flat-pack phone stand: two sides and two braces that slot together.

Shows tabs and slots with a clearance, one shape used several times, parts laid
flat for printing, and the same parts assembled to check that they fit.

Prints::

    x 0..120  y 0..190  z 0..4  volume 44362.6 mm^3  pieces 4
    Collision: 0.0 mm^3
"""
from pythonopenscad import Cube, Polygon, Square, generate_resources

T = 4            # Thickness of every part.
CLEARANCE = 0.2  # Total, across each slot.
WIDTH = 60       # Between the sides.
TAB = 20
# The corner of each slot in the side view, and whether it stands upright.
LOW, HIGH = (36, 5), (53, 42)

profile = Polygon([(0, 0), (85, 0), (58, 90), (48, 90), (22, 12), (5, 12), (5, 22), (0, 22)])
low_slot = Square([TAB + CLEARANCE, T + CLEARANCE]).translate([*LOW, 0])
high_slot = Square([T + CLEARANCE, TAB + CLEARANCE]).translate([*HIGH, 0])
side = (profile - low_slot - high_slot).linear_extrude(height=T)

# The wide middle stops the sides, and the tabs pass through them.
brace = Cube([TAB + 10, WIDTH, T]).translate([-5, 0, 0]) + Cube([TAB, WIDTH + 2 * T, T]).translate([0, -T, 0])

# Everything flat on the bed.
model = (side + side.translate([0, 100, 0])
         + brace.translate([95, T, 0]) + brace.translate([95, 100 + T, 0]))

# Stand the sides up: the side view's y becomes z, and its thickness runs along y.
upright = side.rotate([90, 0, 0])
sides = upright + upright.translate([0, WIDTH + T, 0])
half = CLEARANCE / 2
low_brace = brace.translate([LOW[0] + half, 0, LOW[1] + half])
high_brace = brace.rotate([0, -90, 0]).translate([HIGH[0] + T + half, 0, HIGH[1] + half])
assembled = sides + low_brace + high_brace
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="phone_stand.stl")
    generate_resources(assembled, png="phone_stand.png", axes=False)
    print(model.measure())
    print("Collision:", round((sides * (low_brace + high_brace)).measure().volume, 3) + 0.0, "mm^3")
