# Writing files

One function writes every format. Give it the names you want and leave out the rest.

| Format | Argument | Use it for |
| --- | --- | --- |
| STL | `stl=` | Printing in one material |
| 3MF | `three_mf=` | Printing, with materials, colours, parts and components kept apart |
| GLB | `glb=` | Viewing, with smooth shading, colours and component data |
| PNG | `png=` | A picture |
| JSON | `measurements=` | Size, volume and number of pieces. See [Measuring](measuring.md) |
| OpenSCAD | `scad=` | Opening the model in OpenSCAD. See [OpenSCAD](openscad.md) |

`model.write("part.scad")` writes only OpenSCAD source, and only to a name that
ends in `.scad`.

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

The camera always looks from the same side and fits the whole model. To show another side,
turn the model for the picture: `generate_resources(part.rotate([0, 0, 180]), png="back.png")`.
To look inside, cut the model in half first.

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

[Windowless Linux and macOS experiments](https://github.com/owebeeone/pythonopenscad/blob/master/MANIFOLD4.md#windowless-png-experiments)
describe the tested alternatives. Neither is selectable in the current API.
