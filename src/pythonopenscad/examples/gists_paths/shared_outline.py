"""Run this file to export two sweeps of the same outline in this directory."""
from math import pi, tau

from pythonopenscad import Linear_Extrude, Rotate_Extrude, generate_resources
from pythonopenscad.path import Contour, CubicBezier, EllipticalArc, Line, Path, QuadraticBezier, SourceSegment

bottom = SourceSegment.from_curve("base", Line(3, 7))
right = SourceSegment.from_curve("right", CubicBezier(7, 7.8+0.6j, 6.8+1j, 7+2j))
arch = SourceSegment.from_curve("arch", EllipticalArc(5+2j, 2, 2j, 0, pi))
left = SourceSegment.from_curve("left", QuadraticBezier(3+2j, 2+1j, 3))
hole = SourceSegment.from_curve("bore", EllipticalArc(5+2j, 0.9, 0.9j, 0, -tau))

outside = Contour((bottom, right, arch, left))
outline = Path((outside, Contour((hole,))), tolerance=0.01)

expanded = outline.offset(0.25)
linear = Linear_Extrude(height=9, twist=35, slices=20, path=expanded)
sector = Rotate_Extrude(angle=115, _fn=96, path=expanded)
PYTHONOPENSCAD_MODELS = [linear, sector]

if __name__ == "__main__":
    for name, model in (("linear", linear), ("sector", sector)):
        generate_resources(model, glb=name + ".glb", scad=name + ".scad")
