"""
linear_extrude_example.py: A PythonOpenSCAD example gist.

Note: This file was automatically generated.

A minimal example of `Linear_Extrude`.

Creates a 3D object with a linear extrusion of a 2D shape.

    Settings go in the first call and the 2D shape in the second::

        Linear_Extrude(height=5)(Square([20, 10]))

    To keep curves exact, give an analytic outline as ``path=`` instead of a
    shape. See ``help(pythonopenscad.path)``::

        Linear_Extrude(height=5, path=outline)
    

Converts to an OpenScad "linear_extrude" primitive.
See OpenScad `linear_extrude docs <http://en.wikibooks.org/wiki/OpenSCAD_User_Manual/Using_the_2D_Subsystem#linear_extrude>` for more information.
Args:
    height: The height of the resulting extrusion. Default 100.0
    center: If true, the final object's height center point is placed at z=0.
    convexity: A convexity value used for preview mode to aid rendering.
    twist: If provided the object is rotated about the z axis by this total angle
    slices: The number of slices to be applied in the resulting extrusion.
    scale (Attribute name: scale_) : A scale factor to applied to the children incrementally per extrusion layer.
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
  python -m pythonopenscad.examples.gists_transforms.linear_extrude_example --view

- To generate a .stl file:
  python -m pythonopenscad.examples.gists_transforms.linear_extrude_example --stl --no-view --no-scad

- To generate a .scad file (the default action for this script):
  python -m pythonopenscad.examples.gists_transforms.linear_extrude_example --no-view --scad
---

The equivalent OpenSCAD code:

```openscad
linear_extrude(height=5.0, center=true, twist=90.0, scale=0.5) {
  square(size=10.0);
}

```
"""

# 1. Import the necessary components from the library.
from pythonopenscad import Linear_Extrude, Square
from pythonopenscad.posc_main import posc_main

# 2. Create an instance of the model.
MODEL = Linear_Extrude(height=5, center=True, scale=0.5, twist=90)(Square(10))
PYTHONOPENSCAD_MODELS = [MODEL]

# 3. Use the `posc_main` utility to process the model.
if __name__ == "__main__":
    posc_main(PYTHONOPENSCAD_MODELS, default_view=True, default_scad=True)
