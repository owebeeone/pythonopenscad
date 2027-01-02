"""Warning sign in three colours with a flush surface.

Shows inlays: the same 2D shape cuts a pocket in one material and fills it with
another. It also uses ``offset`` to make an even border.

Prints::

    x -56..56  y -6..92.6025  z 0..4  volume 24969.6 mm^3  pieces 1
"""
from pythonopenscad import Circle, Hull, LazyUnion, Polygon, generate_resources
from pythonopenscad.materials import Material

SIDE, CORNER = 100, 6
BACK, FACE, INLAY = 2, 2, 1    # The inlay is part of the face's thickness.

tall = SIDE * 3 ** 0.5 / 2
dot = Circle(r=CORNER, _fn=64)
triangle = Hull()(*[dot.translate([x, y, 0]) for x, y in ((-SIDE / 2, 0), (SIDE / 2, 0), (0, tall))])

border = triangle.offset(r=-2) - triangle.offset(r=-7)
stroke = Polygon([(-5, 56), (5, 56), (3, 22), (-3, 22)])
mark = stroke + Circle(r=4.5, _fn=48).translate([0, 11, 0])
symbols = border + mark

top = BACK + FACE
back = triangle.linear_extrude(height=BACK)
inlay = symbols.linear_extrude(height=INLAY).translate([0, 0, top - INLAY])
# The pocket is the inlay made taller, so that it cuts cleanly through the surface.
pocket = symbols.linear_extrude(height=INLAY + 1).translate([0, 0, top - INLAY])
face = triangle.linear_extrude(height=FACE).translate([0, 0, BACK]) - pocket

model = LazyUnion()(
    back.color("white").setDescriptor(Material("White")),
    face.color("gold").setDescriptor(Material("Yellow")),
    inlay.color([0.1, 0.1, 0.1]).setDescriptor(Material("Black")),
)
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, three_mf="warning_sign.3mf", png="warning_sign.png", axes=False)
    print(model.measure())
