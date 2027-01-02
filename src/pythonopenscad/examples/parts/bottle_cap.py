"""Push-on bottle cap with a ridged grip.

Shows features spaced evenly around a circle, and how ``_fn`` sets smoothness
where it matters.

Prints::

    x -17.6..17.6  y -17.5036..17.5036  z 0..14  volume 5009.02 mm^3  pieces 1
"""
from pythonopenscad import Cylinder, Union, generate_resources

NECK = 28        # Outside diameter of the bottle's neck.
CLEARANCE = 0.3
WALL, TOP, HEIGHT = 2.4, 2, 14
RIDGES = 30

inner = NECK / 2 + CLEARANCE
outer = inner + WALL

body = Cylinder(h=HEIGHT, r=outer, _fn=128)
# Turning a shape after moving it carries it around the z axis.
ridge = Cylinder(h=HEIGHT - 2, r=0.9, _fn=16).translate([outer, 0, 0])
ridges = Union()(*[ridge.rotate([0, 0, 360 * i / RIDGES]) for i in range(RIDGES)])

# Printed upside down: the closed top is on the bed.
model = body + ridges - Cylinder(h=HEIGHT, r=inner, _fn=128).translate([0, 0, TOP])
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="bottle_cap.stl", png="bottle_cap.png", axes=False)
    print(model.measure())
