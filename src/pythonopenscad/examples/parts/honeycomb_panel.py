"""Honeycomb wall panel, and a hook that plugs into it.

Shows a staggered hexagon grid, one shared size with a clearance so that two
parts fit, and drawing a side view to extrude.

Mount the panel with its x axis pointing up. The hook lies on its side, so that
its layers run along the arm instead of across it.

Prints::

    x -38..87.6418  y 0..110.4  z 0..19.6  volume 39877.6 mm^3  pieces 2
"""
import math

from pythonopenscad import Cube, Cylinder, Polygon, Union, generate_resources

CELL = 20        # Hole size between opposite flat sides.
WALL = 3         # Between neighbouring holes.
DEPTH = 8
CLEARANCE = 0.2  # On every side of the plug.
COLUMNS, ROWS = 4, 4


def hexagon(across_flats, height):
    """A hexagonal prism with corners on the x axis and flat sides facing y."""
    # Cylinder radii reach the corners, which are farther out than the flat sides.
    return Cylinder(h=height, r=across_flats / math.sqrt(3), _fn=6)


pitch = CELL + WALL
column_step = pitch * math.sqrt(3) / 2
holes = [
    hexagon(CELL, DEPTH + 2).translate([(i + 0.7) * column_step, (j + 0.65 + 0.5 * (i % 2)) * pitch, -1])
    for i in range(COLUMNS) for j in range(ROWS)
]
plate = Cube([(COLUMNS + 0.4) * column_step, (ROWS + 0.8) * pitch, DEPTH])
panel = plate - Union()(*holes)

# Turn the plug onto a flat side: its corners still point along x.
plug_size = CELL - 2 * CLEARANCE
plug = hexagon(plug_size, DEPTH + 1).rotate([-90, 0, 0]).translate([0, 0, plug_size / 2])
side_view = Polygon([
    (-14, DEPTH), (14, DEPTH), (14, DEPTH + 4), (-4, DEPTH + 4),    # The stop against the panel.
    (-4, DEPTH + 28), (6, DEPTH + 28), (6, DEPTH + 33),             # The tip.
    (-10, DEPTH + 33), (-10, DEPTH + 4), (-14, DEPTH + 4),          # Back under the arm.
])
hook = plug + side_view.linear_extrude(height=12)

model = panel + hook.translate([-24, 0, 0])
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(panel, stl="honeycomb_panel.stl")
    generate_resources(hook, stl="honeycomb_hook.stl")
    generate_resources(model, png="honeycomb_panel.png", axes=False)
    print(model.measure())
