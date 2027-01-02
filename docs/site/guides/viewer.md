# The viewer

`posc_main` turns a script into a small program that can show its models or write them.
Give it a list of models, or functions that make them.

```python
from pythonopenscad import Color, Cube, Sphere
from pythonopenscad.posc_main import posc_main


def ball():
    return Sphere(r=10, _fn=96) - Color("red")(Cube([10, 10, 10]).translate([0, 2, 0]))


PYTHONOPENSCAD_MODELS = [ball]

if __name__ == "__main__":
    posc_main(PYTHONOPENSCAD_MODELS)
```

Run the script with `--view` to open the window, or `--help` for every option.
Press `?` in the window for its controls.

## List the models in a script

Every script should define `PYTHONOPENSCAD_MODELS`, a list of its models. Each entry is a
model, or a function without arguments that makes one. The name must be exact, and the list
can't be empty.

The list tells other programs what the script offers. The AnchorSCAD desktop viewer needs it
to open a PythonOpenSCAD file, and shows the last model first:

```sh
pip install "anchorscad[desktop]"
anchorscad-desktop --trust-python ball.py
```

`--trust-python` is needed because opening the file runs it. Keep calls that write files under
`if __name__ == "__main__":`, so that opening the script only builds its models.

## Command line

For scripts calling `posc_main(PYTHONOPENSCAD_MODELS)`, select one or both formats.

```sh
python model.py --3mf --stl --no-view --output-base housing
```

This writes `housing.3mf` and `housing.stl`. Multiple input models get numbered
filenames. Use the Python API for Orca templates and filament mapping.

| Key | Action |
| --- | --- |
| `[` or `]` | Select a material in the window title |
| `M` | Hide or show the selected material |
| `1` through `9` | Toggle a numbered material |
| `0` | Show all materials |

Toggles affect every region sharing the name. Viewer visibility leaves
exported geometry unchanged.

## Viewer normal modes

Press `N` in the desktop viewer to cycle through the available normal modes.
Press `?` to open the controls overlay and see the active mode.

| Mode | Shading |
| --- | --- |
| Provided | Uses the normals stored on the mesh and falls back to face normals where they are missing. |
| Computed | Recalculates normals from the mesh using an angle threshold for creases. |
| Face | Uses a single normal per triangle. |

The viewer starts in Provided mode when the mesh carries usable normals. With
no usable normals, it starts in Face mode and offers Computed mode when it can
derive normals from the mesh. These controls affect lighting on the same geometry.

### Twist and taper an SVG profile

Download [production-crease.svg](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/profiles/production-crease.svg).
Two circular arcs in the outline meet to form the crease. This 6.5 mm
extrusion twists by 40° (`twist=-40`) and scales the top independently to
1.35× in X and 0.70× in Y.

Save this as `twist_taper.py` beside the SVG and run
`python twist_taper.py --view` from that directory.

```python
from pythonopenscad import Color, Import, Linear_Extrude
from pythonopenscad.posc_main import posc_main

def make_model():
    profile = Import("production-crease.svg").translate([-12, -12, 0])
    solid = Linear_Extrude(height=6.5, twist=-40, scale=(1.35, 0.70), slices=11)(profile)
    return Color(c=[0.33, 0.68, 0.73])(solid)

PYTHONOPENSCAD_MODELS = [make_model]

if __name__ == "__main__":
    posc_main(PYTHONOPENSCAD_MODELS)
```

![Flat source SVG profile with markers at the two joins between the circular arcs](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/profiles/production-crease.png)

The markers show where the arcs meet in the flat profile.

![The same twisted, tapered extrusion in Provided, Computed, and Face normal modes](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/viewer-normals.png)

Press `N` and follow the diagonal crease down the front. **Provided** retains
the split normals where the two arcs meet. **Computed** smooths across that
crease. **Face** shows the individual triangles.

In the direct renderer, `Linear_Extrude` now generates analytic side normals
for imported SVG or DXF profiles with verifiable curve boundaries. It preserves
distinct tangent directions at creases and uses geometry-derived normals when
a boundary changes or a tapered tip collapses. See
[Normals for extruded outlines](https://github.com/owebeeone/pythonopenscad/blob/master/MANIFOLD4.md#normals-for-extruded-outlines).
