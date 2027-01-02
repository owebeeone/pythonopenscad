"""
rotate_extrude_example.py: A PythonOpenSCAD example gist.

Note: This file was automatically generated.

A minimal example of `Rotate_Extrude`.

Creates a 3D object by turning a 2D shape around the z axis.

    The shape's x becomes the distance from the axis, and its y the height::

        Rotate_Extrude()(Square([2, 10]).translate([8, 0]))

    To keep curves exact, give an analytic outline as ``path=`` instead of a
    shape. See ``help(pythonopenscad.path)``.
    

Converts to an OpenScad "rotate_extrude" primitive.
See OpenScad `rotate_extrude docs <http://en.wikibooks.org/wiki/OpenSCAD_User_Manual/Using_the_2D_Subsystem#Rotate_Extrude>` for more information.
Args:
    angle: The total angle to extrude. Default 360.0
    convexity: A convexity value used for preview mode to aid rendering.
    _fa (converts to $fa): minimum angle (in degrees) of each segment 
    _fs (converts to $fs): minimum length of each segment 
    _fn (converts to $fn): fixed number of segments. Overrides $fa and $fs 
    path: A Path, OffsetBoundary or PathFactory in place of children.
    profile: Open analytic offset profile.
    profile_fn: Subdivisions per curved profile span.
    path_fn: Subdivisions per curved outline piece.
    path_fa: Outline angle setting in degrees.
    path_fs: Outline length setting.
    profile_fa: Profile angle setting in degrees.
    profile_fs: Profile length setting.
---
How to run this example:

- To view in the interactive viewer:
  python -m pythonopenscad.examples.gists_transforms.rotate_extrude_example --view

- To generate a .stl file:
  python -m pythonopenscad.examples.gists_transforms.rotate_extrude_example --stl --no-view --no-scad

- To generate a .scad file (the default action for this script):
  python -m pythonopenscad.examples.gists_transforms.rotate_extrude_example --no-view --scad
---

The equivalent OpenSCAD code:

```openscad
rotate_extrude(angle=270.0, $fn=128) {
  translate(v=[5.0, 0.0, 0.0]) {
    circle(r=2.0);
  }
}

```
"""

# 1. Import the necessary components from the library.
from pythonopenscad import Circle, Rotate_Extrude, Translate
from pythonopenscad.posc_main import posc_main

# 2. Create an instance of the model.
MODEL = Rotate_Extrude(angle=270, _fn=128)(Translate([5,0,0])(Circle(r=2)))
PYTHONOPENSCAD_MODELS = [MODEL]

# 3. Use the `posc_main` utility to process the model.
if __name__ == "__main__":
    posc_main(PYTHONOPENSCAD_MODELS, default_view=True, default_scad=True)
