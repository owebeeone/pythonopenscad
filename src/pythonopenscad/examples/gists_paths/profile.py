"""A rounded plinth. Offset is X, physical height is Y in the profile."""
from pythonopenscad import ExtrusionProfile, Linear_Extrude, generate_resources
from pythonopenscad.path import Contour, Line, Path, QuadraticBezier, SourceSegment

front = SourceSegment.from_curve("front", Line(0j, 5))
right = SourceSegment.from_curve("right", Line(5, 5+3j))
back = SourceSegment.from_curve("back", Line(5+3j, 3j))
left = SourceSegment.from_curve("left", Line(3j, 0j))
outline = Path((Contour((front, right, back, left)),), tolerance=0.01)

foot = SourceSegment.from_curve("foot", QuadraticBezier(1.3, 1.3+2j, 0.6+3j))
ledge = SourceSegment.from_curve("ledge", Line(0.6+3j, 0.2+3j))
rim = SourceSegment.from_curve("rim", QuadraticBezier(0.2+3j, 0.2+7j, 1.4+8j))
profile = ExtrusionProfile((foot, ledge, rim))
model = Linear_Extrude(path=outline, profile=profile, profile_fn=10, path_fn=8)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, glb="profile.glb", scad="profile.scad")
