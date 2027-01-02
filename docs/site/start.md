# Get started

Install the package with Python 3.10 or later:

```sh
pip install pythonopenscad
```

## Make a part

Save this as `tag.py`:

```python
from pythonopenscad import Cube, Cylinder, Text, generate_resources

body = Cube([60, 20, 3])
hole = Cylinder(h=5, r=2.5, _fn=48).translate([6, 10, -1])
name = Text("SPARE", size=8, halign="center", valign="center", _fn=32)
raised = name.linear_extrude(height=1.2).translate([34, 10, 2.8])

tag = body - hole + raised
PYTHONOPENSCAD_MODELS = [tag]

if __name__ == "__main__":
    generate_resources(tag, stl="tag.stl", png="tag.png")
    print(tag.measure())
```

Run it with `python tag.py`. It writes the files, and prints the size, volume and
number of separate pieces.

![A name tag with raised letters and a hole at one end](images/tag.png){ data-model="models/tag.glb" }

## What that did

- `Cube`, `Cylinder` and `Text` make shapes. Lengths are in millimetres, and z is up.
- `translate` moves a shape and returns a new one. The original doesn't change.
- `a + b` joins shapes and `a - b` cuts. `a * b` keeps only what they share.
- The hole starts 1 mm below the tag and ends 1 mm above it, so it cuts cleanly.
- The letters start 0.2 mm inside the tag, so they fuse with it.
- `PYTHONOPENSCAD_MODELS` lists the models in the script, so that a viewer can find them.

## Settings first, then shapes

Some classes work on other shapes. They are called twice, with settings in the first call
and shapes in the second:

```python
from pythonopenscad import Color, Cube, Difference, Linear_Extrude, Sphere, Square, Union

Color("red")(Cube(10))
Linear_Extrude(height=5)(Square([20, 10]))
Difference()(Cube(10), Sphere(r=6))      # The same as Cube(10) - Sphere(r=6).

shapes = [Cube(2).translate([5 * i, 0, 0]) for i in range(4)]
Union()(*shapes)                         # A star unpacks the list.
```

Most of them also have a method, which often reads better:
`Square([20, 10]).linear_extrude(height=5).color("red")`.

## Look at it

On a computer with a display, this opens a window that you can turn and zoom:

```python
from pythonopenscad.posc_main import posc_main

posc_main(PYTHONOPENSCAD_MODELS)
```

See [the viewer](guides/viewer.md) for its keys, and for opening the script in the AnchorSCAD desktop
viewer.

## Next

- [Modelling](guides/modelling.md): brackets, hollow parts, turned parts and text.
- [Measuring](guides/measuring.md): check a part before you print it.
- [Examples](examples/index.md): complete parts to start from.
