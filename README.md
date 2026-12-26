# PythonOpenScad (POSC) #

Python OpenSCAD is a Python library for building 3D models. Generate OpenSCAD
scripts or export **STL** and [**multi-material 3MF**](#portable-3mf-export)
files directly from Python using Manifold. Direct mesh export works without
installing OpenSCAD.

Manifold handles Boolean operations and extrusion. STL and 3MF export are included by default.

For Manifold colors, use named colors or RGB/RGBA vectors. Hexadecimal strings
are passed through to OpenSCAD scripts but are not parsed by the mesh backend.
Planar DEBUG highlighting changes existing vertex alpha after unified extrusion.
Triangles interpolate alpha across highlight boundaries; exact color seams do
not add geometry. Vertices within rounding distance of a DEBUG boundary retain
highlight alpha; collapsed extrusion apices conservatively retain that alpha.

# Introduction

The primary client for PythonOpenScad is [anchorSCAD](https://github.com/owebeeone/anchorscad), which is a library for generating models from Python code with much easier metaphors for building complex models (holes vs difference, composite shapes,
multi-material and multi-part models, path builders, and a whole lot more). PythonOpenScad aims to provide a robust API for both script generation and direct mesh manipulation.

# Installation

You can install PythonOpenScad using pip:

```bash
pip install pythonopenscad
```

See [the package metadata](pyproject.toml) for Python requirements.

# Getting Started

1. Install OpenSCAD from [openscad.org](https://openscad.org/) (Optional, if only using the pythonopenscad Manifold3D backend)
2. Install PythonOpenScad using pip: `pip install pythonopenscad`
3. Create your first model:

```python
from pythonopenscad.posc_main import posc_main, PoscModel
from pythonopenscad import PoscBase, Cube, translate, Sphere, Color
from pythonopenscad.m3dapi import M3dRenderer

# Create a simple model
def make_model() -> PoscBase:
	  return Sphere(r=10) - Color("red")(
            Cube([10, 10, 10]).translate([0, 2, 0])
        ) - Color("cyan")(Cube([2, 2, 20]))

model = make_model()
# Save to OpenSCAD file
model.write('my_model.scad')

# Render to STL
rc = model.renderObj(M3dRenderer())
rc.write_solid_stl("mystl.stl")

# Or, view the result in a 3D viewer.
posc_main([make_model])
```

![PythonOpenSCAD example snapshot](assets/example_screenshot.png)

Note posc_main() takes a list of model generator functions with the expectation
that your source code has functions for various models allowing for easier 
selection.

# Examples

The Python code below generates a 3D solid model of text saying 'Hello world!'. This demonstrates the [OpenPyScad](https://github.com/taxpon/openpyscad) style API. In fact, apart from the import line and conversion to string in print, this code should execute as expected using [OpenPyScad](https://github.com/taxpon/openpyscad).

```python
from pythonopenscad import Text 

print(
	Text('Hello world!', size=15).linear_extrude(height=2)
		.translate([-60, 0, 0]))
```

However, as an alternative, [SolidPython](https://github.com/SolidCode/SolidPython) style is also supported, like this.

```python
from pythonopenscad import text, linear_extrude, translate

print(
	translate(v=[-60, 0, 0]) (
		linear_extrude(height=2) (
			text(text='Hello world!', size=15)
		),
	)
)
```

The generated OpenScad code in both cases above looks like the SolidPython style code with some interesting differences, note the braces ({}) which encapsulates the list of objects that the transforms apply to.

```
// Generated OpenScad code
translate(v=[-60.0, 0.0, 0.0]) {
	linear_extrude(height=2.0) {
	text(text="Hello world!", size=15.0);
	}
}
```

Note that the OpenScad script above is all using floating point numbers. This is because PythonOpenScad converts all parameters to their corresponding expected type.

If you paste this code into OpenScad you get this:

![OpenScad example](assets/text_example.png)

## Generate files from one model

```python
from pythonopenscad import Cube, generate_resources

model = Cube([20, 12, 5])
written = generate_resources(
    model,
    scad="part.scad",
    stl="part.stl",
    three_mf="part.3mf",
    png="part.png",
    width=800, height=600, axes=True,
)
```

Pass only the filenames you need. A SCAD-only request skips mesh generation.
PNG, STL and 3MF reuse one evaluation of the 3D model. PNG includes reference
geometry, STL merges printable regions and 3MF keeps materials separate.
The returned dictionary maps generated formats to paths. Empty and
reference-only models skip printable files and leave existing files untouched.

Use `axes=False` to hide the graduated axes. The image dimensions are in pixels.

## Labelled components and GLB

GLB files are for viewing. Many 3D viewers and Blender open them, and they keep
materials and colours. To identify things in a model, give each region a
`Component`. An `Ontology` says what the names mean, as links from a name to a
broader one. A name can have several broader ones.

```python
from pythonopenscad import Component, Cube, LazyUnion, Ontology, generate_resources
from pythonopenscad.materials import Material

c1 = Component("power/C1", "C1", {"value": "100nF"})
model = LazyUnion()(
    Cube([2, 1, 1]).setDescriptor(Material("ceramic", component=c1)),
    Cube([20, 20, 1]).translate([0, 0, -1]).setDescriptor(Material("board")),
)
model.setDescriptor(Ontology((
    ("power/C1", "decoupling"), ("power/C1", "ceramic capacitor"),
    ("ceramic capacitor", "capacitor"))))
generate_resources(model, glb="board.glb", three_mf="board.3mf")
```

In GLB, each component is a node with its id, label and data in `extras`. The
ontology is in the `extras` of the scene, under `anchorscad`. In 3MF, each
component is an object that holds its materials.
`anchorscad_lib.threemf.read_annotations` reads the rest back. Orca project
templates don't store components.

## Rendering by platform

For automated builds on **Windows, Linux and macOS**, you can generate SCAD,
STL and 3MF files without a display or the OpenSCAD executable. Omit `png`
to skip graphics setup entirely.

```python
from pythonopenscad import Cube, generate_resources

generate_resources(Cube(10), stl="cube.stl", three_mf="cube.3mf")
```

For PNG previews, `generate_resources` manages the graphics context. The
same settings apply when AnchorSCAD Runner calls it.

| Platform | How `generate_resources(..., png=...)` renders | Display needed? |
| --- | --- | --- |
| Windows | OpenGL draws directly into a bitmap in memory. No window is created. | No |
| Linux | The viewer creates a hidden GLUT window. | Yes |
| macOS | The viewer creates a hidden GLUT window. | Yes |

For interactive viewing, use `posc_main` with `--view` on a graphical desktop.
The `posc_main --png --no-view` path also creates a viewer window for capture
and closes it afterwards. For windowless PNGs on Windows, use
`generate_resources` directly.

[Windowless Linux and macOS experiments](MANIFOLD4.md#windowless-png-experiments)
describe the tested alternatives. Neither is selectable in the current API.

## Portable 3MF export

Python OpenSCAD can export a **multi-material object as one portable 3MF file**.
Group the material regions with a top-level `LazyUnion`. Each child stays
a separate mesh in its original position, so you can assign filaments in
your slicer without realigning the pieces.

### Write a two-material assembly

Give the body and cap their own material names and colours, then pass the
`LazyUnion` directly to `write_3mf`. Merging the solids first would erase
the boundary between them.

```python
from pythonopenscad import Color, Cube, LazyUnion, Translate
from pythonopenscad.materials import Material
from pythonopenscad.threemf import write_3mf

body = Color("royalblue")(Cube(10)).setDescriptor(Material("Body"))
cap = Translate([0, 0, 10])(Color("crimson")(Cube([10, 10, 2])))
cap.setDescriptor(Material("Cap"))
model = LazyUnion()(body, cap).setMetadataName("Housing")
write_3mf(model, "assembly.3mf")
```

The result is one assembly with two meshes meeting at Z = 10 mm.
Portable files contain material names and display colours. Assign printer
filaments in your slicer or use an Orca template.

- Use a distinct name for each material, even if two colours match.
  Repeated names share a material. Mixed colours within one material
  fall back to neutral grey. Unnamed meshes have no material binding.
- Use 3D solids. Disabled nodes and ordinary background geometry are
  excluded. The writer does not resolve
  overlaps between materials. Portable export replaces the target file.
- With AnchorSCAD, pass `result.parts[(part_name, "physical")]` for one
  file per physical part. With `PoscModel`, pass `wrapper.get_posc_obj()`.

### Keep nonprintable references

Pass AnchorSCAD's combined `result.rendered_shape` to retain nonphysical
materials. A physical part alone does not contain the anchors. For standalone
models, put each reference in a separate top-level region. After the example above:

```python
anchor = Translate([15, 0, 0])(Cube([2, 2, 20]))
anchor.setDescriptor(Material("Reference anchor", physical=False))
guided = LazyUnion()(body, cap, anchor)
write_3mf(guided, "portable.3mf")
write_3mf(guided, "slicer.3mf", slicer_references=True)
```

Portable output stores each reference as an unbuilt `other` object. Readers
may hide it. For OrcaSlicer and PrusaSlicer, use `slicer_references=True`
or `--3mf --slicer-references` to show references as separate build items
with `printable="0"`. Orca templates use this mode automatically. Helpers
require no filament assignment. Keep the objects together when moving
them. Auto-arrange can separate them. Other slicers may ignore this flag
and print the helpers. Check the sliced preview before printing.

### Use an OrcaSlicer template

Start with a trusted, unsliced project saved as `printer.3mf` with at
least two filament slots. A single placeholder object is enough. Run this
after the housing example and use a new output path.

```python
from anchorscad_lib.threemf.orca import OrcaProject

template = OrcaProject("printer.3mf")
slots = write_3mf(
    model, "assembly-orca.3mf", template=template,
    filament_by_material={"Body": 1, "Cap": 2},
)
print(slots)
```

Open the output **as a project**. The new assembly replaces the placeholder
and is centred on the plate. The template supplies printer, process and
filament settings. The source project stays intact.

Explicit assignments use one-based slots. Remaining names can match
unambiguous template part names. To assign unmatched names by display
colour, pass `match_colors=True`. Otherwise an unmapped name raises an error.
Verify assignments, material suitability and plate fit before slicing.

The 3MF writer uses [AnchorSCAD 3MF](https://pypi.org/project/anchorscad-3mf/)
and XDataTrees to package the meshes and material information.

### Command line and viewer

For scripts calling `posc_main([model])`, select one or both formats.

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

# Modules (OpenSCAD functions) and Lazy Unions

Lazy union is the implicit union for the top level node. This is an experimental feature in OpenSCAD to render multi-component models to a 3mf file. PythonOpenScad supports this feature with `LazyUnion` but it needs to be the top level node. Also, in order
to reduce duplication of code, the `Module` class will replace a tree with a module call and place the module code at a lower level in the script.

```python
from pythonopenscad import LazyUnion, Module, Text, Translate

thing1 = Text("Hello world!", size=15).linear_extrude(height=2).translate([-60, 20, 0])
thing2 = Text("Hello world 2!", size=15).linear_extrude(height=2).translate([-60, 0, 0])
print(
    LazyUnion()(
        Module("my_module")(thing1),
		Module("my_module")(thing2),
        Translate(v=[0, -40, 0])(Module("my_module")(thing1)),
    )
)
```

Module names are generated by comparing the node (deep compare) so even if the module names are the same, a different module name will be generated for each distinct graph.

This below is the generated OpenSCAD code. Notice that the module name for thing2 is `my_module_1` and the module name for thing1 is `my_module` even though they are created in the same name. Name collisions are resolved by appending an underscore and a number to the module name. :

```
// Start: lazy_union
my_module();
my_module_1();
translate(v=[0.0, -40.0, 0.0]) {
  my_module();
}
// End: lazy_union

// Modules.

module my_module() {
  translate(v=[-60.0, 20.0, 0.0]) {
    linear_extrude(height=2.0) {
      text(text="Hello world!", size=15.0);
    }
  }
} // end module my_module

module my_module_1() {
  translate(v=[-60.0, 0.0, 0.0]) {
    linear_extrude(height=2.0) {
      text(text="Hello world 2!", size=15.0);
    }
  }
} // end module my_module_1
```

Notably, the module functionality is used by AnchorScad for managing multi material and multi part models. Each part/material pair will result in a module. When assembling a model, AnchorScad will combine these modules to respect the material and part priorities which can result in significant code reduction by removing duplicate code, not to mention the readability improvements.

# Features

The best things come for free. You're free to use your favorite Python IDE and get all the goodness of a full IDE experience. What doesn't come for free but is very useful is listed below:

* All POSC constructors are type-checked. No generated scripts with junk inside them that's hard to trace, and full debugger support comes for free.

* Supports both [OpenPyScad](https://github.com/taxpon/openpyscad) and [SolidPython](https://github.com/SolidCode/SolidPython) APIs for generating OpenScad code. Some differences exist between them in how the final model looks.

* **New:** Direct mesh generation using the [manifold3d](https://github.com/elalish/manifold) backend, allowing export to formats like STL without requiring OpenSCAD.
    * **Hull and Minkowski** both run directly in Manifold for 2D profiles and 3D solids. Use `Hull()` to enclose the inputs in a convex shape or `Minkowski()` to sum them. All inputs to one operation must have the same dimension.
    * You can extrude a 2D result directly. For example, `Minkowski()(Square([10, 2]), Circle(r=2)).linear_extrude(height=3)` makes a rounded bar. See the [Hull](examples/gists_csg/README.md#hull) and [Minkowski](examples/gists_csg/README.md#minkowski) examples.
    * **STL import** reads binary and ASCII STL files, including multiple ASCII solids. For example, `Import("bracket.stl").translate([10, 0, 0])` places an existing mesh in a model. Use a closed, consistently wound mesh. Coordinates are used as stored, without unit conversion. Relative paths resolve from the Python process's working directory during direct rendering.
    * Use the OpenSCAD executable for other import formats, including SVG and DXF, and for `surface()`.

* **New:** Includes a simple viewer and a `posc_main` helper function to quickly view models from your scripts (see `pythonopenscad/posc_main.py` and `pythonopenscad/examples/primitive_viewer_example.py`).

* Flexible code dump API to make it easy to add new functionality if desired.

* POSC PyDoc strings have URLs to all the implemented primitives. 

* **Global OpenSCAD Parameters:** Set global `$fn`, `$fa`, and `$fs` parameters using `POSC_GLOBALS` that will be automatically included in generated script headers.

* Best of all, it does nothing else. Consider it a communication layer to OpenScad. Other functionality should be built as separate libraries.

## Global Parameters

PythonOpenScad supports setting global OpenSCAD parameters (`$fn`, `$fa`, `$fs`) that control mesh resolution and fragment generation. These can be set using the `POSC_GLOBALS` object:

```python
from pythonopenscad import POSC_GLOBALS, Sphere

# Set global parameters
POSC_GLOBALS._fn = 50  # Use 50 fragments for all circular shapes
POSC_GLOBALS._fa = 6   # Minimum angle of 6 degrees
POSC_GLOBALS._fs = 0.5 # Minimum segment length of 0.5

# These will be included in the generated script header
sphere = Sphere(r=10)
print(sphere)  # Will include "$fn = 50;" etc. at the top
```

You can also override these per-object or per-operation:

```python
# Override global settings for specific objects
sphere_high_res = Sphere(r=10, _fn=100)  # This sphere uses 100 fragments

# Override when writing/dumping
sphere.write('output.scad', _fn=200)  # Override global _fn when writing
```

## POSC Compatibility with the [OpenPyScad](https://github.com/taxpon/openpyscad) and [SolidPython](https://github.com/SolidCode/SolidPython) APIs

Each POSC object contains member functions for all the OpenScad transformations. (Note: these functions are simply wrapper functions over the transformation class constructors.) This API style is more traditional for solid modeling APIs. However, the POSC implementation gives no preference between either style, and objects created with one API can be mixed and matched with objects created using the other API. All the [OpenPyScad](https://github.com/taxpon/openpyscad) equivalent classes have capitalized names, while the [SolidPython](https://github.com/SolidCode/SolidPython) classes have lowercase names (the classes are different but they can be compared for equality). For example:

```
	>>> from pythonopenscad import Text, text
	>>> Text() == text()
	True
	>>> Text('a') == text()
	False
```

[OpenPyScad](https://github.com/taxpon/openpyscad)'s modifier interface is not implemented but a different PythonOpenScad specific API accomplishes the same function. Modifiers are flags. In PythonOpenScad There are 4 flags, DISABLE, SHOW_ONLY, DEBUG and TRANSPARENT. They can be added and removed with the add_modifier, remove_modifier and has_modifiers functions.

# License

PythonOpenSCAD is available under the terms of the [GNU LESSER GENERAL PUBLIC LICENSE](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html#SEC1).

Copyright (C) 2025 Gianni Mariani

[PythonOpenScad](https://github.com/owebeeone/pythonopenscad) is free software; 
you can redistribute it and/or modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation; either
version 2.1 of the License, or (at your option) any later version.

This library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public
License along with this library; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA

## Why Yet Another OpenScad Script Generator?

I mainly wanted more functionality that was not being offered, and it didn't seem OpenPyScad (my preferred style) was pulling changes very quickly. (As luck would have it, my small pull request was published about the same time I got PythonOpenScad working to a sufficiently stable state.) I really wanted type checking/conversion and more comprehensive PyDoc documentation.

Apart from that, it seems that using Python to produce 3D solid models using OpenScad is a prestigious line of work with a long and glorious tradition.

Here are some:

[https://github.com/SolidCode/SolidPython](https://github.com/SolidCode/SolidPython) active

[https://github.com/taxpon/openpyscad](https://github.com/taxpon/openpyscad) (kind of active)

[https://github.com/SquirrelCZE/pycad/](https://github.com/SquirrelCZE/pycad/) (gone)

[https://github.com/vishnubob/pyscad](https://github.com/vishnubob/pyscad) (2016)

[https://github.com/bjbsquared/SolidPy](https://github.com/bjbsquared/SolidPy) (2012)

[https://github.com/acrobotic/py2scad](https://github.com/acrobotic/py2scad) (2015)

[https://github.com/TheZoq2/py-scad](https://github.com/TheZoq2/py-scad) (2015)

[https://github.com/defnull/pyscad](https://github.com/defnull/pyscad) (2014)

It also seems like lots of dead projects but a popular theme nonetheless.

Given there are 2 active projects the big difference seems to be the API. [SolidPython](https://github.com/SolidCode/SolidPython) seems to mimic OpenScad like syntax (e,g, translate(v)cube()) while [OpenPyScad](https://github.com/taxpon/openpyscad) employs a more common syntax (e.g. cube().translate()).

[SolidPython](https://github.com/SolidCode/SolidPython) appears to be much more active than [OpenPyScad](https://github.com/taxpon/openpyscad) and contains a number of interesting enhancements with the inclusion of "holes". This can be positive or negative, I think negative. Personally I'd prefer another totally separate API layer that has much richer support and distances itself from the OpenScad api entirely.

So why did I write PythonOpenScad? I really don't like the OpenScad syntax and I wanted a bit more error checking and flexibility with the supported data types. [OpenPyScad](https://github.com/taxpon/openpyscad) could be a whole lot better and it seems like it needs a bit of a rewrite.

PythonOpenScad provides a layer to generate OpenScad scripts or directly manipulate 3D meshes using Manifold3D. I will only entertain features that are specific to supporting OpenScad compatibility or Manifold3D integration in PythonOpenScad. PythonOpenScad supports both the [SolidPython](https://github.com/SolidCode/SolidPython) and [OpenPyScad](https://github.com/taxpon/openpyscad) solid modelling API styles.

* Parameters are checked or converted and will raise exceptions if parameters are incompatible.

* OpenScad defaults are applied so getting attribute values will result in actual values.

* Documentation links to OpenScad reference docs can be found from help(object).

* $fn/$fa/$fs is supported everywhere it actually does something even though the docs don't say that they do.

* repr(object) works and produces python code. similarly str(object) produces OpenScad code.

PythonOpenScad code aims to provide a robust interface for solid modeling in Python, whether targeting OpenSCAD or direct mesh generation.

I am building another solid modelling tool, [AnchorScad](https://github.com/owebeeone/anchorscad) which allows building libraries of geometric solid models that will hopefully be a much easier way to build complex models. This is a layer on top of other CSG modules that hopefully will have an independent relationship with OpenScad.


# Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

Please make sure to update tests as appropriate.
