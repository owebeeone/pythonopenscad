"""Drill jig made to fit an existing part.

Shows importing a solid, sizing a new part from its measurements, cutting a
pocket with clearance, and a reference that is displayed but never printed.
Writes ``bracket.stl``, in place of your own file.

Prints::

    x -4.2..64.2  y -4.2..34.2  z 0..14  volume 25029 mm^3  pieces 1
"""
from pythonopenscad import Cube, Cylinder, Import, LazyUnion, generate_resources
from pythonopenscad.materials import Material

WALL, TOP, CLEARANCE = 4, 8, 0.2
HOLES = [(10, 15), (50, 15)]     # From the part's lower left corner.
DRILL = 2.55                     # Radius of the drill, with clearance.

# A plain plate, away from the origin as imported parts often are.
generate_resources(Cube([60, 30, 6]).translate([100, 40, 0]), stl="bracket.stl")

part = Import("bracket.stl")
box = part.measure()
part = part.translate([-value for value in box.min])   # Lower left corner to the origin.
length, width, height = box.size

grow = WALL + CLEARANCE
block = Cube([length + 2 * grow, width + 2 * grow, height + TOP]).translate([-grow, -grow, 0])
# The jig drops over the part. Extend the pocket below the open side.
pocket = Cube([length + 2 * CLEARANCE, width + 2 * CLEARANCE, height + 1]).translate([-CLEARANCE, -CLEARANCE, -1])
jig = block - pocket
for x, y in HOLES:
    jig -= Cylinder(h=height + TOP + 2, r=DRILL, _fn=48).translate([x, y, -1])
# An opening in one side lets the swarf out and shows that the part is seated.
jig -= Cube([20, WALL + 3, height]).translate([length / 2 - 10, -grow - 1, -1])

# physical=False keeps the part out of the STL, and marks it as a reference elsewhere.
model = LazyUnion()(
    jig.color("orange").setDescriptor(Material("Jig")),
    part.translate([0, 0, -20]).color("silver").setDescriptor(Material("Part", physical=False)),
)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="drill_jig.stl", three_mf="drill_jig.3mf", png="drill_jig.png", axes=False)
    print(model.measure())
