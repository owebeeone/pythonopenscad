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

Build models in Python from primitives such as cubes and cylinders. Position
them with transforms and combine them with Boolean operations such as union and
difference. Use the same model to generate OpenSCAD source or evaluate the
geometry directly with Manifold.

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

![Sphere with a cubic recess and a narrow square bore](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/example_screenshot.png)

Download the starter solid as [STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/starter-sphere.stl) or [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/starter-sphere.3mf).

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

![OpenSCAD render of the extruded text Hello world!](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/text_example.png)

Download the extruded text as [STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/hello-world.stl) or [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/hello-world.3mf).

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

![The generated part.png showing the rectangular solid and graduated axes](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/resource_part.png)

Download the rectangular part as [STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/rectangular-part.stl) or [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/rectangular-part.3mf).

Pass only the filenames you need. A SCAD-only request skips mesh generation.
PNG, STL and 3MF reuse one evaluation of the 3D model. PNG includes reference
geometry, STL merges printable regions and 3MF keeps materials separate.
For an STL preview, pass `stl_references=("anchor",)` to include reference
regions named `anchor`. STL treats these as ordinary geometry, so omit
this option when generating a file for printing.
The returned dictionary maps generated formats to paths. Empty and
reference-only models skip printable files and leave existing files untouched.

Use `axes=False` to hide the graduated axes. The image dimensions are in pixels.

## Cache geometry across related models

Use one `RenderSession` when exporting an assembly, its parts, or several
variants with shared shapes. The Manifold renderer can reuse geometry from
matching shapes across calls, even when the shapes are separate Python objects.
Each call still writes the requested files.

```python
from pythonopenscad import Color, Cube, Cylinder, LazyUnion, RenderSession

base = Color("royalblue")(
    Cube([20, 14, 3]) - Cylinder(h=5, r=2).translate([4, 7, -1])
)
lid = Color("crimson")(Cube([12, 14, 2]).translate([8, 0, 3]))
assembly = LazyUnion()(base, lid)

with RenderSession() as session:
    session.generate_resources(assembly, three_mf="whole.3mf")
    session.generate_resources(base, stl="base.stl")
    session.generate_resources(lid, stl="lid.stl")
```

![Blue base with a round hole and a red lid over the opposite end](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/cached_assembly.png)

Download the assembled model as [STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/cached-whole.stl) or [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/cached-whole.3mf).
The individual parts are available as [base STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/cached-base.stl) and [lid STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/cached-lid.stl).

The assembly and the individual exports use the same base and lid geometry.
Use one session per batch and access it from one thread at a time. Leaving the
`with` block clears its in-memory cache. Files, render contexts and meshes it
already produced remain usable. Edits to models between renders are picked up.
Reuse depends on the shape and render settings, including colour. Some nested
transforms and Boolean operations are evaluated again in their model context.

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

## Rendering by platform

For automated builds on **Windows, Linux and macOS**, you can generate SCAD,
STL and 3MF files without a display or the OpenSCAD executable. Omit `png`
to skip graphics setup entirely.

```python
from pythonopenscad import Cube, generate_resources

generate_resources(Cube(10), stl="cube.stl", three_mf="cube.3mf")
```

![The cube exported by the display-free rendering example](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/headless_cube.png)

Download the cube as [STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/cube.stl) or [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/cube.3mf).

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

if __name__ == "__main__":
    posc_main([make_model])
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

## Extrude an analytic path

Choose the input that describes how your cross-section changes.

| Shape | Sweep input | Runnable example |
| --- | --- | --- |
| One outline, optionally twisted or tapered | `path=outline` or `path=outline.offset(distance)` | [One outline, two sweeps](examples/gists_paths/shared_outline.py) |
| A shoulder, ledge or groove around the outline | `path=outline, profile=offsets` | [Rounded plinth](examples/gists_paths/profile.py) |
| Features that move independently | `path=factory` | [Flared sector](examples/gists_paths/factory.py) |

Each example writes GLB and SCAD files. Inspect the GLB for smooth walls
and sharp cap edges. The [interactive preview](dev-docs/path-reference.md#local-implementation-and-preview)
also shows how the outline changes at each sampled layer.

### Set up path extrusion

Import curves, addresses and factories from `pythonopenscad.path` so they
share the backend's types. Python OpenSCAD bundles Path and Lofter, including
the SVG and DXF converters. A single installation provides all three. Lofter
joins rings and caps solids internally.

### Sweep a fixed outline

Pass a `pythonopenscad.path.Path` or a resolved `OffsetBoundary` as the
keyword-only `path=` input to `Linear_Extrude` or `Rotate_Extrude`. Construct a
closed profile from curves, or call `Path.offset(distance)` to extrude an
offset. A path extrusion takes its entire profile from `path=`. To extrude a
Python OpenSCAD shape, attach it as a child as usual.

```python
from pythonopenscad import Linear_Extrude, Rotate_Extrude
from pythonopenscad.path import Contour, Line, Path, SourceSegment

corners = (2 + 0j, 5 + 0j, 5 + 3j, 2 + 3j)
edges = tuple(
    SourceSegment.from_curve(f"edge-{i}", Line(a, b))
    for i, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1]))
)
profile = Path((Contour(edges),))

tapered = Linear_Extrude(
    height=8, center=True, twist=30, scale=(0.8, 1.2), slices=12,
    path=profile.offset(0.15),
)
sector = Rotate_Extrude(angle=-120, _fn=72, path=profile)
```

- Linear sweeps use the XY profile and advance along +Z. Positive `twist`
  follows OpenSCAD's clockwise convention viewed from +Z. X and Y taper
  independently after each layer's rotation. Both scale factors and height
  must be positive. `slices` counts intervals between the end caps. With
  twist and no explicit `slices`, a positive `_fn` sets the interval count
  (otherwise it defaults to 16), with extra intervals as needed to keep
  automatic steps at or below 90°. Explicit steps must stay below 180°.
- Rotational sweeps use profile X as signed radius and profile Y as Z. Positive
  angles sweep counterclockwise viewed from +Z. The magnitude must be greater
  than zero and at most 360°. `_fn`, `_fa`, and `_fs` control angular
  subdivisions. Full turns share their seam vertices. Profiles must stay to
  one side of the Y axis. Edges along the axis are supported and share welded
  vertices. Isolated contacts with the axis are rejected.
- The Path tolerance controls profile sampling. Tapered linear sweeps tighten
  that tolerance when the top scale enlarges the profile. Use enough slices
  for a twisted mesh to stay embedded between layers. Both sweeps use one
  constant analytic profile and support its resolved holes and islands.
- Direct Manifold rendering supplies analytic wall normals to the viewer and
  GLB export. Sharp wall joins and cap creases retain separate corner normals.
  OpenSCAD output is the same indexed geometry as a `polyhedron` with
  OpenSCAD winding. Python code dumping emits a `polyhedron` snapshot that
  preserves geometry and uses mesh-derived shading when rendered again.

### Trace a path from its definition to its uses

In the development version with Path provenance, inspect
`segment.provenance`, `outline.provenance` and `extrusion.provenance` for
the Python locations of each operation. Both path extrusion constructors
and `ExtrusionProfile` accept keyword-only `provenance=site` to forward a
previously captured location. An explicit `None` disables capture. A path
used twice keeps its original definition and each use gets its own location.
These locations stay out of generated SCAD and geometry comparisons.

Run [one outline, two sweeps](examples/gists_paths/shared_outline.py) or
[build the interactive SVG and GLB preview](dev-docs/path-reference.md#local-implementation-and-preview).
See the [adapter example](docs/interactive/provenance.md) for forwarding
an existing trace.

### Vary an outline with a PathFactory

Pass a `pythonopenscad.path.PathFactory` as `path=` to either extrusion.
The factory supplies its sampling schedule, its local outline at any normalized
parameter, and the physical height or rotation angle in degrees. The sweep
starts at zero. The final layer supplies the signed `height` or `angle`.
An explicitly supplied extent must agree with that final layer.

```python
from pythonopenscad import Linear_Extrude
from pythonopenscad.path import (
    Contour, Line, Path, PathFactory, PathFactoryLayer, SourceAddress, SourceSegment,
)

class WideningSection(PathFactory):
    def samples(self):
        return (0., 0.25, 0.5, 1.)

    def layer(self, r):
        right = 5 + r
        points = (2 + 0j, right + 0j, right + 3j, 2 + 3j)
        names = ("front", "right", "back", "left")
        edges = tuple(SourceSegment.from_curve(name, Line(a, b))
                      for name, a, b in zip(names, points, points[1:] + points[:1]))
        return PathFactoryLayer(8 * r, Path((Contour(edges),)))

    def derivative(self, r, address):
        dx = {"front": address.t, "right": 1., "back": 1. - address.t, "left": 0.}
        return dx[address.segment_id], 0., 8.

    def boundaries(self, r):
        return {"front-right": SourceAddress("front", 1., "left")}

part = Linear_Extrude(path=WideningSection())
```

At `r=0.5`, the right wall is at X=5.5 and height 4. Its derivative
`(1, 0, 8)` describes one unit of horizontal travel over eight units of
height. The renderer combines this direction with the edge tangent to
compute a wall normal. At a sharp corner the two edges have different
tangents, so they can have different normals at the same point.

- Layers accept `Path` and `OffsetBoundary` outlines. For holes, islands, or
  disjoint components, give each retained ring a stable name in the layer's
  `contours` mapping. Nesting and winding must agree across sampled layers.
- Adjacent sections share samples on overlapping source or join intervals.
  Named features take precedence and may select interior curve parameters.
  Other regions use the Lofter's geometry matching. Direct wall normals use
  exact derivatives at fixed addresses where available and face normals for
  corners without justified correspondence or derivatives.
- A factory's `samples()` declares required sections. In a linear sweep,
  explicit `slices` adds uniformly spaced normalized layers. Center, twist,
  and taper use physical height. Factory rotation requires all profiles
  strictly to one side of the axis. For a full turn, the first and last
  sampled outlines and named features must coincide at the seam after shared
  resampling.
- Use enough samples to keep the loft embedded between layers. A factory
  supplies the entire path and sweep, so `profile=` and child geometry are
  alternate inputs.

For sweep-specific layers, override `additional_samples(context)` and return
extra normalized parameters. `PathFactorySamplingContext` carries the signed
`extent`, `mode` (`"linear"` or `"rotational"`), `twist` in degrees, final XY
`scale`, requested `slices`, the world-space `tolerance`, and effective
`fn`, `fa`, and `fs`. The factory's required and extra parameters and the
explicit slice grid are all retained. `layer(r)` is evaluated at additional
probe parameters, and `boundaries(r)` is evaluated for each rendered regular
section. The context also carries `path_fn`, `path_fa`, and `path_fs` for
outline sampling, independently of the sweep settings.

Python OpenSCAD bisects intervals when the physical angular step is too
large or when quarter-point, midpoint, or three-quarter-point probes deviate
from the placed chord. Shared source parameters provide the probe tracks,
with outline bounds used as an estimate when no track is shared. Chord
interpolation uses the actual height or angle fraction. Equal-position
intervals use normalized parameter fractions, which allows a ledge when
its outline moves. Identical coincident sections are rejected.

The chord tolerance starts at the smallest outline tolerance among the
regular endpoint sections. Sweeps with two apexes use the middle section
for this estimate. Rotation uses the `$fn`, `$fa`, and `$fs` fragment count
at the reference radius. Twist uses explicit `slices`, then positive `$fn`,
then 16 intervals over the total twist. Angular steps are capped at 45°,
and for angular sweeps the chord tolerance is at least the sagitta of that
configured step at the reference radius. A straight unchanged outline needs
only its required sections and explicit slices. Refinement checks sampled
deviation and may miss features between probes; include known breaks in
`samples()`. Unresolved intervals raise an error after at most 20 levels
of bisection or 4,096 renderer-added sections.

#### End a factory sweep at a point

Return `PathFactoryApex(position, point)` at `r=0` or `r=1` to collapse the
section to a single geometric vertex. The mesher joins that vertex to the
adjacent ring with triangles. A sweep can have two apexes with at least one
regular section between them. Each regular section in an apex sweep must
have one contour. Partial rotational sweeps support apexes on the same
strictly off-axis side as their regular sections. A full turn requires a
regular seam.

```python
import math

from pythonopenscad import Linear_Extrude
from pythonopenscad.path import (
    Contour, EllipticalArc, Path, PathFactory, PathFactoryApex, PathFactoryLayer,
    SourceSegment,
)

class ConeFactory(PathFactory):
    def samples(self):
        return (0., 1.)

    def layer(self, r):
        if r == 1.:
            return PathFactoryApex(6., 0j)
        radius = 4. * (1. - r)
        circle = EllipticalArc(0j, radius, radius * 1j, 0., math.tau)
        outline = Path((Contour((SourceSegment.from_curve("wall", circle),)),))
        return PathFactoryLayer(6. * r, outline)

    def derivative(self, r, address):
        theta = math.tau * address.t
        return -4. * math.cos(theta), -4. * math.sin(theta), 6.

    def apex_tangent(self, r, address):
        theta = math.tau * address.t
        return complex(-math.sin(theta), math.cos(theta))

cone = Linear_Extrude(path=ConeFactory())
```

Each triangle gets its own analytic apex normal from the limiting tangent
and derivative at its adjacent ring edge's midpoint parameter. Missing or
degenerate limits use the face normal. Direct rendering and GLB retain
separate corner normals at the shared point. SCAD export uses the same
geometric vertex and the same triangle fan.

### Vary an outline's offset along an extrusion

Add `profile=ExtrusionProfile(...)` alongside `path=` to vary an outline's
offset through a sweep. An extrusion profile is an open chain of
`pythonopenscad.path.SourceSegment` objects. Use X for signed outward offset
and Y for physical height in a linear extrusion or degrees in a rotational
extrusion. The chain starts at Y=0, and its last Y supplies the signed height
or angle. An explicit `height=` or `angle=` must agree with that endpoint.

```python
from pythonopenscad import ExtrusionProfile, Linear_Extrude
from pythonopenscad.path import Contour, Line, Path, QuadraticBezier, SourceSegment

corners = (2+0j, 5+0j, 5+3j, 2+3j)
edges = tuple(SourceSegment.from_curve(str(i), Line(a, b))
              for i, (a, b) in enumerate(zip(corners, corners[1:] + corners[:1])))
outline = Path((Contour(edges),))
shoulder = ExtrusionProfile((
    SourceSegment.from_curve("entry", QuadraticBezier(-1 + 0j, 0.3 + 2j, 0 + 3j)),
    SourceSegment.from_curve("wall", Line(0 + 3j, 0 + 8j)),
))
part = Linear_Extrude(path=outline, profile=shoulder, profile_fn=12)
```

The offset chain can include ledges at constant height or angle and changes in direction
for an undercut. `reverse=True` reverses traversal of the chain while keeping
its source IDs and parameters. `ExtrusionProfile.frame(SourceAddress(...))`
returns the offset and physical position, plus their analytic derivatives in
the original parameter. Use the address's side selector at a span junction.

- Set `profile_fn` for subdivisions per curved profile span, or
  `segment_fn={"entry": 24}` to override a named segment. If no profile-specific
  setting is supplied, the existing positive `_fn` or global `$fn` fallback
  applies to curved spans before the default of 16. Angular and twist
  refinement can add samples on the original curves.
- Twist, independent X/Y taper, and
  centering follow physical position. Profiled rotation requires all outlines
  to remain strictly on one side of the axis. Full turns require matching
  start and end offsets and weld their seam.
- The outline must remain a single simple contour. A resolved
  `OffsetBoundary` contributes its stored distance to every profile offset.
  The profile's `join` option selects `"round"` (default), `"miter"`, or
  `"square"` for the resulting sections. Tangent convex circular corners can
  collapse to a point. Offsets that invert those arcs are rejected.
- The direct renderer uses the analytic outline tangent and profile
  derivative for corners with source correspondence. Corners whose
  correspondence cannot be established use face normals. Square joins and
  miter cases that require polygonal offsetting also use face normals.
  The SCAD writer uses the same indexed surface.

### Set outline and profile resolution separately

Both extrusions accept `path_fa` and `path_fs` for analytic outlines, including
the outlines produced by a factory. With `profile=ExtrusionProfile(...)`,
`profile_fa` and `profile_fs` set resolution on the open offset curve. Angle
settings are in degrees. Length settings use the local coordinates of the
sampled curve, before placement, twist, or taper. For a profile stroke those
coordinates are (offset, height) or (offset, angle), so its length estimate
uses both coordinate values. Sweep resolution is applied separately.

For example, in the shoulder example above, replace `profile_fn=12` with
`path_fa=8, path_fs=0.5, profile_fa=10, profile_fs=0.25`. Add `twist=45`
and `slices=32` to twist the shape through 45 degrees over 32 intervals.

An explicit `path_fn` or `profile_fn` takes precedence over angle and length in
its dimension. A profile's `segment_fn` takes precedence on its named segments.
Straight pieces retain endpoints with angle-only settings and subdivide by
length with a length setting. With an explicit subdivision count, straight
pieces keep their default endpoints unless a profile segment overrides them.
With all split controls omitted, the previous sampling defaults apply.

Circular pieces follow the OpenSCAD fragment convention. The full-turn
count rounds up the smaller of `360/fa` and `circumference/fs`, with a floor
of five fragments, or three for tiny circles. Only supplied settings take
part. Each arc gets its fraction of the full-turn count, rounded up.
Elliptical arcs and spline spans subdivide using sampled interior tangent
turn and numerical arc length and meet both supplied estimates. These
estimates differ from a strict geometric bound. Boundary sampling with
explicit angle or length replaces the default chord-error sampling.

Run the profiled and constant extrusion tests with the same local dependencies.

```sh
pytest tests/profiled_extrude_test.py tests/analytic_extrude_test.py
```

## Import a static GLB

[Run the beacon gist](examples/gists_imports/glb_roundtrip.py) to see how
smooth tapered walls meet sharp rims. It creates a coloured beacon, imports
the GLB, moves it 20 mm along X and writes `placed.glb`.

![Reimported teal beacon with smooth walls, gold collars and dark blue rims](examples/gists_imports/glb_roundtrip.png)

The same round trip with a single cylinder uses just two file operations
around the import.

```python
from pythonopenscad import Cylinder, Import
from pythonopenscad.glb import write_glb

write_glb(Cylinder(h=8, r=4, _fn=32), "part.glb")
part = Import("part.glb")
write_glb(part.translate([10, 0, 0]), "placed.glb")
```

The direct renderer reads the default scene of a self-contained GLB 2.0 file.
It applies nested transforms and converts metres with Y up to millimetres with
Z up. Each mesh must form a closed, outward-oriented solid across its triangle
primitives. Instances are combined with a Boolean union. Coincident positions
within a mesh share topology while retaining distinct shading normals and colours.
Missing normals use flat shading.

Material support covers base colour and blend alpha multiplied by vertex
colours. Names, full PBR settings and scene metadata are not reconstructed.
Use static, uncompressed meshes without textures, skinning, morph targets,
animation, sparse accessors or required extensions. Native OpenSCAD cannot
read GLB, so use direct rendering for this input.

## Import a 3MF assembly

[Run the flange gist](examples/gists_imports/three_mf.py) to drill two blanks
in one operation. The script creates `blanks.3mf` with two separate discs.
The centre bore and six bolt holes pass through both of them. The result in
`flanges.3mf` still has two disconnected parts.

![Two blue flanges with aligned bolt holes and a centre bore](examples/gists_imports/three_mf.png)

```python
from pythonopenscad import Cylinder, Import, LazyUnion, generate_resources

blank = Cylinder(h=4, r=18, _fn=64)
assembly = LazyUnion()(blank, blank.translate([0, 0, 10]))
generate_resources(assembly, three_mf="blanks.3mf")
bore = Cylinder(h=16, r=7, _fn=48).translate([0, 0, -1])
generate_resources(Import("blanks.3mf") - bore, three_mf="bored.3mf")
```

The shorter example cuts only the centre bore. The direct renderer applies nested
component and build placements, converts units to millimetres and unions all
instances, including nonprintable references. Overlapping volumes merge.
Resources outside the build are ignored. Import uses closed geometry and
leaves out slicer settings and material assignments. External meshes and
unsupported required extensions are outside this subset.

## Heightmaps

[Run the heightmap gist](examples/gists_imports/heightmap.py) to generate the
same ridge from a text grid (teal) and a grayscale PNG (orange). The script
reverses the image rows and scales the PNG heights back to millimetres.
An 8-bit PNG rounds samples to 256 levels. Scaling Z also scales the thickness
of the base.

![Two volcanic ridges generated from numeric heights and PNG pixels](examples/gists_imports/heightmap.png)

For a small example, give the centre sample a height of 4 and its neighbours
a height of 0. This produces a peak on a 2 mm square base.

```python
from pathlib import Path
from pythonopenscad import Surface, generate_resources

Path("peak.dat").write_text("0 0 0\n0 4 0\n0 0 0\n")
generate_resources(Surface("peak.dat", center=True), stl="peak.stl")
```

`Surface("terrain.dat", center=True)` and `surface("relief.png", invert=True)`
build solid meshes directly or emit OpenSCAD's `surface()` command. The direct
renderer needs no OpenSCAD executable. Give it at least two rows and two columns.

- For text files, use whitespace-separated heights, starting at the lowest Y.
  Blank lines and lines beginning with `#` are ignored. Short rows are padded
  with zeros. The base is one unit below the lowest supplied height, capped at Z=0.
- For PNGs, the bottom row starts at Y=0. Luminance maps to heights from 0 to
  100 ignoring alpha, with up to 16 bits per channel. The base is one unit
  below the lowest height. `invert=True` negates PNG heights following
  [OpenSCAD's corrected inversion](https://github.com/openscad/openscad/commit/1ee676b0ea2e23a86553a931ff1d805fae7bbe7c).
- Samples are one unit apart. Centering shifts only X and Y. Each grid cell
  uses four triangles meeting at its mean height, so large images can generate
  millions of triangles.

## Import SVG and DXF profiles

`Import` reads filled SVG paths and closed planar DXF outlines as 2D geometry.
Use the profiles in Boolean operations or extrude them for direct Manifold
export. Run these examples from the directory containing the downloaded files.

### Import a filled SVG

Download [filled-profile.svg](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/profiles/filled-profile.svg).
The sample uses an even-odd fill to cut three holes out of a rounded plate.

```python
from pythonopenscad import Import, Linear_Extrude, generate_resources

svg_part = Linear_Extrude(height=2)(Import("filled-profile.svg"))
generate_resources(svg_part, three_mf="svg-plate.3mf")
```

![Extruded SVG plate with rounded corners and three round holes](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/svg-profile.png)

The importer supports filled paths, nested groups with affine transforms,
lines, elliptical arcs, quadratic and cubic Béziers, and both `nonzero` and
`evenodd` fill rules. Convert basic shapes, text and references to paths.
Convert strokes to filled outlines when their width should become geometry.
Direct import uses millimetres and a 0.01 mm curve tolerance.

### Import a planar DXF

Download [hatch-outline.dxf](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/profiles/hatch-outline.dxf).
The sample has an outer boundary and two holes embedded in a hatch on layer `0`.

```python
from pythonopenscad import Import, Linear_Extrude, generate_resources

dxf_part = Linear_Extrude(height=2)(Import("hatch-outline.dxf", layer="0"))
generate_resources(dxf_part, three_mf="dxf-plate.3mf")
```

![Extruded DXF hatch outline with two round holes](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/dxf-profile.png)

Use `layer` to match a layer name exactly, or omit it to read all model-space
layers. The importer works in the XY plane at Z = 0 and uses the drawing's raw
coordinates. A missing layer produces an empty profile. Open edges must connect
unambiguously into closed outlines.

- Use lightweight or unfitted legacy 2D polylines with bulges, lines, arcs,
  circles, ellipses, or splines. Spline support covers degrees 1–25, including
  rational curves with finite positive weights and periodic curves with control
  points and knots.
- Planar inserts expand nested blocks and arrays. Hatch entities contribute
  embedded boundaries and holes. Linked standalone and embedded copies of a
  boundary count once. Hatch patterns, annotations and 3D geometry are outside
  the profile importer’s scope.

Use direct Manifold export for these DXF profiles. Generated SCAD keeps the
original OpenSCAD `import()` call. OpenSCAD uses its own importer and can
reject files with `SPLINE` or `HATCH` entities that render directly in Python.

See the [geometry import reference](https://github.com/owebeeone/pythonopenscad/blob/master/MANIFOLD4.md#geometry-import)
for coordinate conventions, tolerances and format limits.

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

![Three rows of extruded text produced by the OpenSCAD module calls](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/module_text.png)

Download the three rows of extruded text as [STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/module-text.stl) or [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/module-text.3mf).

Notably, the module functionality is used by AnchorScad for managing multi material and multi part models. Each part/material pair will result in a module. When assembling a model, AnchorScad will combine these modules to respect the material and part priorities which can result in significant code reduction by removing duplicate code, not to mention the readability improvements.

# Features

The best things come for free. You're free to use your favorite Python IDE and get all the goodness of a full IDE experience. What doesn't come for free but is very useful is listed below:

* All POSC constructors are type-checked. No generated scripts with junk inside them that's hard to trace, and full debugger support comes for free.

* Supports both [OpenPyScad](https://github.com/taxpon/openpyscad) and [SolidPython](https://github.com/SolidCode/SolidPython) APIs for generating OpenScad code. Some differences exist between them in how the final model looks.

* **New:** Direct mesh generation using the [manifold3d](https://github.com/elalish/manifold) backend, allowing export to formats like STL without requiring OpenSCAD.
    * **Hull and Minkowski** both run directly in Manifold for 2D profiles and 3D solids. Use `Hull()` to enclose the inputs in a convex shape or `Minkowski()` to sum them. All inputs to one operation must have the same dimension.
    * You can extrude a 2D result directly. For example, `Minkowski()(Square([10, 2]), Circle(r=2)).linear_extrude(height=3)` makes a rounded bar. See the [Hull](examples/gists_csg/README.md#hull) and [Minkowski](examples/gists_csg/README.md#minkowski) examples.

      ![Extruded rounded bar made with Minkowski](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/minkowski_bar.png)

      Download the rounded bar as [STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/minkowski-rounded-bar.stl) or [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/minkowski-rounded-bar.3mf).

    * [3MF import](#import-a-3mf-assembly) resolves nested assemblies and repeated instances.
    * [Static GLB import](#import-a-static-glb) keeps shading normals and base colours.
    * **STL import** reads binary and ASCII STL files, including multiple ASCII solids. For example, `Import("bracket.stl").translate([10, 0, 0])` places an existing mesh in a model. Use a closed, consistently wound mesh. Coordinates are used as stored, without unit conversion. Relative paths resolve from the Python process's working directory during direct rendering.
    * [SVG and DXF profiles](#import-svg-and-dxf-profiles) can be rendered directly with Manifold. Use [`Surface`](#heightmaps) for PNG or numeric heightmaps. Other import formats require OpenSCAD.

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

![Three OpenSCAD spheres showing progressively smoother surfaces](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/sphere_resolution.png)

From left to right, the spheres use 50, 100, and 200 fragments.

- 50 fragments ([STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/sphere-50.stl), [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/sphere-50.3mf))
- 100 fragments ([STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/sphere-100.stl), [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/sphere-100.3mf))
- 200 fragments ([STL](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/sphere-200.stl), [3MF](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/assets/models/sphere-200.3mf))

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

# Project history

Read the [original rationale for Python OpenSCAD](https://github.com/owebeeone/pythonopenscad/blob/master/HISTORY.md).

# Projects using Python OpenSCAD

- [AnchorSCAD](https://github.com/owebeeone/anchorscad) uses named anchors to
  position parts in reusable parametric assemblies. It uses Python OpenSCAD to
  generate OpenSCAD source or evaluate geometry directly with Manifold.

If you maintain a project that uses Python OpenSCAD, open a pull request to add it
to this list.

# Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

Please make sure to update tests as appropriate.
