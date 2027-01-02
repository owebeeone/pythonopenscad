"""Rotate a section whose outer wall moves and leans as it rises."""
from pythonopenscad import Rotate_Extrude, generate_resources
from pythonopenscad.path import Contour, Line, Path, PathFactory, PathFactoryLayer, SourceSegment


class Flare(PathFactory):
    def samples(self):
        return (0., 0.25, 0.5, 0.75, 1.)

    def layer(self, r):
        a, b = 4+0j, 6+r+0j
        c, d = 6 + 4*r*r + (2+3*r)*1j, 4 + (2+3*r)*1j
        floor = SourceSegment.from_curve("floor", Line(a, b))
        outer = SourceSegment.from_curve("outer", Line(b, c))
        roof = SourceSegment.from_curve("roof", Line(c, d))
        inner = SourceSegment.from_curve("inner", Line(d, a))
        section = Path((Contour((floor, outer, roof, inner)),), tolerance=0.01)
        return PathFactoryLayer(150*r, section)

    def derivative(self, r, address):
        t = address.t
        dx, dy = {"floor": (t, 0), "outer": (1-t + 8*r*t, 3*t),
                  "roof": (8*r*(1-t), 3), "inner": (0, 3*(1-t))}[address.segment_id]
        return dx, dy, 150


model = Rotate_Extrude(path=Flare(), _fn=48)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, glb="factory.glb", scad="factory.scad")
