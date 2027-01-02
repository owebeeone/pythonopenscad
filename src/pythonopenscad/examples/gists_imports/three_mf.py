"""Import a two-piece 3MF assembly and drill the same pattern in both flanges."""
import math
import sys

from pythonopenscad import Color, Cylinder, Import, LazyUnion, generate_resources

# Keep the two blanks separate in the file and leave a gap between them.
blank = Cylinder(h=4, r=18, _fn=64)
assembly = LazyUnion()(blank, blank.translate([0, 0, 10]))
generate_resources(assembly, three_mf="blanks.3mf")

stock = Import("blanks.3mf")
bore = Cylinder(h=16, r=7, _fn=48).translate([0, 0, -1])
drilled = stock - bore
for i in range(6):
    angle = math.tau * i / 6
    hole = Cylinder(h=16, r=2, _fn=24)
    drilled = drilled - hole.translate([13 * math.cos(angle), 13 * math.sin(angle), -1])
model = Color("steelblue")(drilled)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, three_mf="flanges.3mf", axes=False,
                       png="three_mf.png" if "--png" in sys.argv else None)
