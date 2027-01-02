"""Sensor board with labelled components.

Shows ``Component``, which names one thing in a model and attaches data to it.
A component can have several materials, and a material can appear in several
components. GLB and 3MF files store the names and data for viewers and scripts.

Prints::

    x 0..40  y 0..26  z 0..3.4  volume 1712.15 mm^3  pieces 1
"""
from pythonopenscad import Color, Component, Cube, Cylinder, LazyUnion, Union, generate_resources
from pythonopenscad.materials import Material

BOARD = [40, 26, 1.6]
COLOURS = {"Board": "darkgreen", "Plastic": [0.12, 0.12, 0.14], "Metal": "silver", "Ceramic": "tan"}


def region(shape, material, component):
    """One material of one component."""
    return Color(COLOURS[material])(shape).setDescriptor(Material(material, component=component))


def on_board(shape, x, y):
    return shape.translate([x, y, BOARD[2]])


def chip(component, x, y):
    """A chip with four leads on each side."""
    leads = Union()(*[Cube([1.5, 0.5, 0.3]).translate([side, 0.6 + 1.2 * i, 0]) for side in (-1.5, 6) for i in range(4)])
    return [region(on_board(Cube([6, 5, 1.8]), x, y), "Plastic", component),
            region(on_board(leads, x, y), "Metal", component)]


def capacitor(component, x, y):
    ends = Cube([0.6, 2, 1.4]) + Cube([0.6, 2, 1.4]).translate([2.6, 0, 0])
    return [region(on_board(Cube([2, 2, 1.4]).translate([0.6, 0, 0]), x, y), "Ceramic", component),
            region(on_board(ends, x, y), "Metal", component)]


pcb = Cube(BOARD)
for x in (3.5, BOARD[0] - 3.5):
    pcb -= Cylinder(h=4, r=1.6, _fn=32).translate([x, BOARD[1] - 3.5, -1])

# The id is unique in the model, the label is for people, and the data is up to you.
model = LazyUnion()(
    region(pcb, "Board", Component("pcb", "Board", {"layers": 2})),
    *chip(Component("sensor/U1", "U1", {"part": "Temperature sensor", "volts": 3.3}), 17, 10),
    *capacitor(Component("sensor/C1", "C1", {"value": "100nF"}), 9, 7),
    *capacitor(Component("sensor/C2", "C2", {"value": "10uF"}), 9, 12),
).setMetadataName("Sensor board")
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, glb="sensor_board.glb", three_mf="sensor_board.3mf", png="sensor_board.png", axes=False)
    print(model.measure())
