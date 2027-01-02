"""Reimport a coloured beacon with smooth walls and sharp rims."""
import sys

from pythonopenscad import Color, Cylinder, Import, LazyUnion, generate_resources


def section(z, height, bottom, top, colour):
    wall = Cylinder(h=height, r1=bottom, r2=top, _fn=32)
    return Color(colour)(wall.translate([0, 0, z]))


beacon = LazyUnion()(
    section(0, 3, 15, 15, "midnightblue"),
    section(3, 8, 12, 10, "lightseagreen"),
    section(11, 2, 11, 11, "orange"),
    section(13, 7, 10, 8, "lightseagreen"),
    section(20, 2, 10, 10, "midnightblue"),
    section(22, 6, 10, 0, "orange"),
)
generate_resources(beacon, glb="beacon.glb")
model = Import("beacon.glb").translate([20, 0, 0])
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, glb="placed.glb", axes=False,
                       png="glb_roundtrip.png" if "--png" in sys.argv else None)
