"""
color_example.py: A PythonOpenSCAD example gist.

Note: This file was automatically generated.

A minimal example of `Color`.

Apply a color (only supported in OpenScad preview mode). Colors can be a 3 vector
    of values [0.0-1.0] for RGB or additionally a 4 vector if alpha is included for an
    RGBA color. OpenSCAD output also accepts #RRGGBB and its variants.
    The Manifold backend accepts named colors and RGB/RGBA vectors; hexadecimal
    strings are not currently parsed by that backend.

Converts to an OpenScad "color" primitive.
See OpenScad `color docs <http://en.wikibooks.org/wiki/OpenSCAD_User_Manual/Transformations#color>` for more information.
Args:
    c: A 3 or 4 color RGB or RGBA vector or a string descriptor of the color.
    alpha: The alpha of the color if not already provided by c.
---
How to run this example:

- To view in the interactive viewer:
  python -m pythonopenscad.examples.gists_transforms.color_example --view

- To generate a .stl file:
  python -m pythonopenscad.examples.gists_transforms.color_example --stl --no-view --no-scad

- To generate a .scad file (the default action for this script):
  python -m pythonopenscad.examples.gists_transforms.color_example --no-view --scad
---

The equivalent OpenSCAD code:

```openscad
color(c="green") {
  sphere(r=10.0);
}

```
"""

# 1. Import the necessary components from the library.
from pythonopenscad import Color, Sphere
from pythonopenscad.posc_main import posc_main

# 2. Create an instance of the model.
MODEL = Color("green")(Sphere(r=10))
PYTHONOPENSCAD_MODELS = [MODEL]

# 3. Use the `posc_main` utility to process the model.
if __name__ == "__main__":
    posc_main(PYTHONOPENSCAD_MODELS, default_view=True, default_scad=True)
