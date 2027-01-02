"""Coaster with a logo engraved from an SVG drawing.

Shows how to import a drawing of unknown size and position, then centre it and
scale it to fit by measuring it. Writes ``logo.svg``, in place of your own file.

Prints::

    x -45..45  y -45..45  z 0..6.5  volume 31094.6 mm^3  pieces 1
"""
from pathlib import Path

from pythonopenscad import Cylinder, Import, generate_resources

DIAMETER, THICKNESS = 90, 5
LOGO, ENGRAVE = 56, 1.2     # Largest side of the logo, and its depth.

Path("logo.svg").write_text("""\
<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300" viewBox="0 0 400 300">
  <path fill-rule="evenodd" d="M200 20 L320 90 L320 210 L200 280 L80 210 L80 90 Z
                               M200 60 L286 110 L286 190 L200 240 L114 190 L114 110 Z"/>
  <path d="M200 95 L250 180 L150 180 Z"/>
</svg>
""", encoding="utf-8")

logo = Import("logo.svg")
size = logo.measure()
# Move the middle to the origin first, so that scaling keeps it there.
centred = logo.translate([-size.center[0], -size.center[1], 0]).scale(LOGO / max(size.size))
engraving = centred.linear_extrude(height=ENGRAVE + 1).translate([0, 0, THICKNESS - ENGRAVE])

model = Cylinder(h=THICKNESS + 1.5, r=DIAMETER / 2, _fn=128)
# Lower everything inside the rim, then engrave it.
model -= Cylinder(h=5, r=DIAMETER / 2 - 2, _fn=128).translate([0, 0, THICKNESS])
model = (model - engraving).color("peru")
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, stl="logo_coaster.stl", png="logo_coaster.png", axes=False)
    print(model.measure())
