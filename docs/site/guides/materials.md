# Materials, parts and components

Three labels answer three different questions about a region of a model.

| Label | Question | Example |
| --- | --- | --- |
| Material | What is it made of? | Black and yellow plastic in one sign |
| Part | Which piece is it? | The base and the lid of a box |
| Component | What is the thing, and what do we know about it? | `C1`, a 100 nF capacitor |

Label each region with `setDescriptor`, and keep the regions separate in a `LazyUnion`.
A `Union`, or `+`, would merge them.

```python
from pythonopenscad import Component, Cube, LazyUnion, generate_resources
from pythonopenscad.materials import Material

base = Cube([40, 30, 10]).color("navy")
lid = Cube([40, 30, 2]).translate([0, 0, 10]).color("white")
sensor = Cube([5, 5, 3]).translate([5, 5, 12]).color("black")
guide = Cube([1, 1, 30]).translate([-5, 0, 0])

model = LazyUnion()(
    base.setDescriptor(Material("PLA", part="Base")),
    lid.setDescriptor(Material("PETG", part="Lid")),
    sensor.setDescriptor(Material("Chip", component=Component("sensor/U1", "U1", {"volts": 3.3}))),
    guide.setDescriptor(Material("Guide", physical=False)),      # Shown, but never printed.
)
generate_resources(model, three_mf="labelled.3mf", glb="labelled.glb")
```

Colours are names, or `[red, green, blue]` with values from 0 to 1. A fourth value is
opacity. A 3MF file is one object made of several meshes, so that they stay in position. To arrange
pieces separately on the bed, use "split to objects" in your slicer, or write one file each.

Part names are stored in 3MF and GLB files. STL has no labels at all.

## Regions should touch, not overlap

Nothing removes an overlap for you. Decide which region has priority, and cut it out of
the others:

```python
from pythonopenscad import Cylinder

core = Cylinder(h=40, r=6, _fn=64)
grip = Cylinder(h=40, r=10, _fn=64) - core      # The core has priority.
```

**Cut holes last, and out of every region that they pass through.** This looks right, but
fills the hole with grip material, because `drilled` has nothing where the hole is:

```python
hole = Cylinder(h=30, r=2, _fn=48).translate([0, 0, -15]).rotate([90, 0, 0]).translate([0, 0, 20])

drilled = core - hole
wrong = Cylinder(h=40, r=10, _fn=64) - drilled

right = Cylinder(h=40, r=10, _fn=64) - core - hole
assert (wrong * hole).measure().volume > 0
assert (right * hole).measure().volume < 1e-6
```

With more than a few such rules, or with parts inside other parts, use
[AnchorSCAD](https://github.com/owebeeone/anchorscad). It gives parts and materials
priorities, and keeps holes separate until the end so that they reach everything they should.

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

![A red cap on a blue housing body](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/housing_assembly.png)

Download the printable housing as a [merged STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/housing.stl) or a
[two-material 3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/housing.3mf).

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

![The blue and red housing beside a tall, separate reference anchor](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/housing_reference.png)

Download the printable body and cap as a [merged STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/housing.stl) or a
[portable two-material 3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/housing.3mf).

Portable output stores each reference as an unbuilt `other` object. Readers
may hide it. For OrcaSlicer and PrusaSlicer, use `slicer_references=True`
or `--3mf --slicer-references` to show references as separate build items
with `printable="0"`. Orca templates use this mode automatically. Helpers
require no filament assignment. Keep the objects together when moving
them. Auto-arrange can separate them. Other slicers may ignore this flag
and print the helpers. Check the sliced preview before printing.

### Use an OrcaSlicer template

Download the printable body and cap as a [merged STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/housing.stl) or a
[portable two-material 3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/housing.3mf).

Start with a trusted, unsliced project saved as `printer.3mf` with at
least two filament slots. A single placeholder object is enough. Run this
after the [housing example](#write-a-two-material-assembly) and use a new output path.

<!-- not tested: needs your printer's project -->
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

## Labelled components and GLB

Use **GLB for viewing** and **3MF for printing**. A cylinder rim shows why.
At the same position the wall normal points outward and the cap normal
points up or down. Python OpenSCAD writes separate rendering vertices at
that position with different [glTF `NORMAL` attributes](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#meshes).
This keeps the wall smooth and the rim sharp, and carries analytic normals
from path extrusions into viewers alongside materials and colours.

[3MF Core §4.1](https://github.com/3MFConsortium/spec_core/blob/master/3MF%20Core%20Specification.md#41-meshes)
defines geometric face normals through triangle winding. Its vertex and
triangle records have no field for authored vertex or corner shading normals.
The [Displacement extension §3.2.1](https://github.com/3MFConsortium/spec_displacement/blob/master/3MF%20Displacement%20Extension.md#321-normvector)
uses vectors to specify the direction of displacement. Viewers cannot rely on
those vectors for shading. Our 3MF exporter rejoins vertices split for shading
so adjoining triangles share the same printable edge.

To identify things in a model, give each region a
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

![A small capacitor block at one corner of a square board](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/labelled_board.png)

Download the board as a [merged STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/labelled-board.stl) or a
[3MF with component and material information](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/labelled-board.3mf).

In GLB, each component is a node with its id, label and data in `extras`. The
ontology is in the `extras` of the scene, under `anchorscad`. In 3MF, each
component is an object that holds its materials.
`anchorscad_lib.threemf.read_annotations` reads the rest back. Orca project
templates don't store components.
