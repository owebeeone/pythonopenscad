"""
snake_case_style_example.py: A PythonOpenSCAD example gist.

Note: This file was automatically generated.

This shows how to use the snake_case style for pythonopenscad classes.

Creates a 3D object by removing the space of the 3D objects following the first
    object provided from the first object.

Converts to an OpenScad "difference" primitive.
See OpenScad `difference docs <http://en.wikibooks.org/wiki/OpenSCAD_User_Manual/CSG_Modelling#difference>` for more information.
No arguments allowed.
---
How to run this example:

- To view in the interactive viewer:
  python -m pythonopenscad.examples.gists_other.snake_case_style_example --view

- To generate a .stl file:
  python -m pythonopenscad.examples.gists_other.snake_case_style_example --stl --no-view --no-scad

- To generate a .scad file (the default action for this script):
  python -m pythonopenscad.examples.gists_other.snake_case_style_example --no-view --scad
---

The equivalent OpenSCAD code:

```openscad
difference() {
  color(c="red") {
    cube(size=10.0, center=true);
  }
  color(c="blue") {
    sphere(r=7.0);
  }
}

```
"""

# 1. Import the necessary components from the library.
from pythonopenscad import color, cube, difference, sphere
from pythonopenscad.posc_main import posc_main

# 2. Create an instance of the model.
MODEL = difference()(
    color("red")(cube(10, center=True)),
    color("blue")(sphere(r=7))
)
PYTHONOPENSCAD_MODELS = [MODEL]

# 3. Use the `posc_main` utility to process the model.
if __name__ == "__main__":
    posc_main(PYTHONOPENSCAD_MODELS, default_view=True, default_scad=True)
