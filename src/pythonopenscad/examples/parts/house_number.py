"""House number in two colours.

Shows text, and two materials in one 3MF file that a multi-material printer or
a slicer can assign to separate filaments. The exact size of the number depends
on the fonts that are installed.

Prints::

    x -60..60  y -35..35  z 0..6  volume 34994.8 mm^3  pieces 1
    Number: x -31.1719..31.1719  y -20.9473..20.9473  z 4..6  volume 1736.67 mm^3  pieces 2
"""
from pythonopenscad import Cylinder, Hull, LazyUnion, Text, Union, generate_resources
from pythonopenscad.materials import Material

LENGTH, WIDTH, PLATE, RAISED = 120, 70, 4, 2

corner = Cylinder(h=PLATE, r=8, _fn=64)
x, y = LENGTH / 2 - 8, WIDTH / 2 - 8
plate = Hull()(*[corner.translate([sx * x, sy * y, 0]) for sx in (-1, 1) for sy in (-1, 1)])
screws = Union()(*[Cylinder(h=PLATE + 2, r=2.2, _fn=32).translate([sx * (LENGTH / 2 - 7), 0, -1]) for sx in (-1, 1)])
plate -= screws

# The number starts exactly where the plate ends: the materials touch without overlapping.
number = Text("42", size=60, halign="center", valign="center", _fn=48)
number = number.linear_extrude(height=RAISED).translate([0, 0, PLATE])

# LazyUnion keeps the regions separate. Union would merge them into one material.
model = LazyUnion()(
    plate.color("navy").setDescriptor(Material("Plate")),
    number.color("white").setDescriptor(Material("Number")),
)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, three_mf="house_number.3mf", glb="house_number.glb", png="house_number.png", axes=False)
    size = model.measure()
    print(size)
    print("Number:", size.materials["Number"])
