"""
scale_example.py: A PythonOpenSCAD example gist.

Note: This file was automatically generated.

A minimal example of `Scale`.

Scales the child nodes. scale

Converts to an OpenScad "scale" primitive.
See OpenScad `scale docs <http://en.wikibooks.org/wiki/OpenSCAD_User_Manual/Transformations#scale>` for more information.
Args:
    v: The (x,y,z) scale factors. Default (1, 1, 1)
---
How to run this example:

- To view in the interactive viewer:
  python -m pythonopenscad.examples.gists_transforms.scale_example --view

- To generate a .stl file:
  python -m pythonopenscad.examples.gists_transforms.scale_example --stl --no-view --no-scad

- To generate a .scad file (the default action for this script):
  python -m pythonopenscad.examples.gists_transforms.scale_example --no-view --scad
---

The equivalent OpenSCAD code:

```openscad
scale(v=[1.5, 1.0, 0.5]) {
  sphere(r=10.0);
}

```
"""

# 1. Import the necessary components from the library.
from pythonopenscad import Scale, Sphere
from pythonopenscad.posc_main import posc_main

# 2. Create an instance of the model.
MODEL = Scale([1.5, 1, 0.5])(Sphere(r=10))
PYTHONOPENSCAD_MODELS = [MODEL]

# 3. Use the `posc_main` utility to process the model.
if __name__ == "__main__":
    posc_main(PYTHONOPENSCAD_MODELS, default_view=True, default_scad=True)
