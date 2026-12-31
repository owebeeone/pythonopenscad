# Importing files

`Import` reads drawings as 2D shapes, and meshes as solids. `Surface` reads heights.

| File | Gives | Notes |
| --- | --- | --- |
| `.svg` | 2D shape | Filled paths |
| `.dxf` | 2D shape | Closed outlines. Choose one with `layer=` |
| `.stl` | Solid | Used as stored, without converting units |
| `.3mf` | Solid | All instances joined, in millimetres |
| `.glb` | Solid | Keeps colours and smooth shading |
| `.png`, `.dat` | Solid | A height map, with `Surface` |

An STL mesh must be closed, with its faces pointing outward. Relative names start from the folder that the program runs in. To centre or scale an
imported file, [measure it](measuring.md#centre-or-scale-something-of-unknown-size) first.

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

## Import a static GLB

[Run the beacon gist](https://github.com/owebeeone/pythonopenscad/blob/master/examples/gists_imports/glb_roundtrip.py) to see how
smooth tapered walls meet sharp rims. It creates a coloured beacon, imports
the GLB, moves it 20 mm along X and writes `placed.glb`.

![Reimported teal beacon with smooth walls, gold collars and dark blue rims](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/examples/gists_imports/glb_roundtrip.png)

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

[Run the flange gist](https://github.com/owebeeone/pythonopenscad/blob/master/examples/gists_imports/three_mf.py) to drill two blanks
in one operation. The script creates `blanks.3mf` with two separate discs.
The centre bore and six bolt holes pass through both of them. The result in
`flanges.3mf` still has two disconnected parts.

![Two blue flanges with aligned bolt holes and a centre bore](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/examples/gists_imports/three_mf.png)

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

[Run the heightmap gist](https://github.com/owebeeone/pythonopenscad/blob/master/examples/gists_imports/heightmap.py) to generate the
same ridge from a text grid (teal) and a grayscale PNG (orange). The script
reverses the image rows and scales the PNG heights back to millimetres.
An 8-bit PNG rounds samples to 256 levels. Scaling Z also scales the thickness
of the base.

![Two volcanic ridges generated from numeric heights and PNG pixels](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/examples/gists_imports/heightmap.png)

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
