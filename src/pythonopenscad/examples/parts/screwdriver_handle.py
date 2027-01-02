"""Screwdriver handle with a hard core and a soft grip.

Shows one material wrapped around another, and how to cut the same hole through
both. The core has priority: the grip gives way wherever they would overlap.

Subtract each hole from every material that it passes through, and do it last.
This looks reasonable, but fills the hole with grip material::

    core = rod - lanyard
    grip = sleeve - core        # Wrong: core has no material in the hole.

For more than a few such rules, use AnchorSCAD, which keeps holes and the
priorities of parts and materials separate until the end.

Prints::

    x -14..14  y -14..14  z 0..100  volume 51499.7 mm^3  pieces 1
    Overlap: 0.0 mm^3
"""
from pythonopenscad import Circle, Cylinder, LazyUnion, Union, generate_resources
from pythonopenscad.materials import Material

LENGTH, GRIP_START, GRIP_END = 100, 8, 92
CORE, GRIP = 9, 14     # Radii.

# Whole shapes first, without holes.
rod = Cylinder(h=LENGTH, r=CORE, _fn=96) + Cylinder(h=GRIP_START, r=GRIP, _fn=96)
flutes = Union()(*[Circle(r=4, _fn=48).translate([GRIP + 2, 0, 0]).rotate([0, 0, 60 * i]) for i in range(6)])
sleeve = (Circle(r=GRIP, _fn=96) - flutes).linear_extrude(height=GRIP_END - GRIP_START).translate([0, 0, GRIP_START])

# The holes: a hexagonal socket for the shaft, and one across for a lanyard.
socket = Cylinder(h=61, r=3.7, _fn=6).translate([0, 0, LENGTH - 60])
lanyard = Cylinder(h=40, r=2.5, _fn=48).translate([0, 0, -20]).rotate([90, 0, 0]).translate([0, 0, 18])

core = rod - socket - lanyard
grip = sleeve - rod - socket - lanyard

model = LazyUnion()(
    core.color("orange").setDescriptor(Material("Hard")),
    grip.color([0.15, 0.15, 0.15]).setDescriptor(Material("Soft")),
)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, three_mf="screwdriver_handle.3mf", png="screwdriver_handle.png", axes=False)
    print(model.measure())
    print("Overlap:", round((core * grip).measure().volume, 3) + 0.0, "mm^3")
