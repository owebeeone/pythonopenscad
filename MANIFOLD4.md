# Manifold 4 compatibility and remaining API gaps

## Hull and Minkowski in the current source

Both operations run in Manifold without launching OpenSCAD. Use all 2D
profiles or all 3D solids in a single operation.

| Operation | 2D profiles | 3D solids |
| --- | --- | --- |
| `Hull()` | `CrossSection.batch_hull` | `Manifold.batch_hull` |
| `Minkowski()` | Extrude each profile to unit height, sum the solids and slice at mid-height | Combine successive operands with `Manifold.minkowski_sum` |

The 2D sum returns a cross-section that can be used in further 2D operations
or extruded. Holes can shrink or close, and separate islands can merge.
Complex concave sums can be slow.

## Geometry import

The direct renderer imports ASCII and binary STL meshes, 3MF builds,
[static GLB solids](https://owebeeone.github.io/pythonopenscad/guides/importing/#import-a-static-glb), filled SVG paths,
and planar DXF outlines.
The direct renderer also builds closed solids from PNG and numeric heightmaps
using `surface()`. Use the OpenSCAD executable for other import formats.

```python
from pythonopenscad import Import, Linear_Extrude

svg_part = Linear_Extrude(height=2)(Import("profile.svg"))
dxf_part = Linear_Extrude(height=2)(Import("profile.dxf", layer="CUT"))
```

Relative paths resolve from the Python process's working directory during
direct rendering. Generated SCAD uses OpenSCAD's ordinary `import()`.

The direct SVG importer supports one root viewport, groups, and paths with
lines, quadratic and cubic Béziers, elliptical arcs, and affine transforms.
It applies each path's `nonzero` or `evenodd` fill rule to its compound subpaths
and unions the visible fills. Open subpaths close for filling. SVG strokes
contribute no geometry. Convert basic shapes, text, and references to paths
before importing. Stylesheets, clipping, masks, filters, markers, paint
servers, nested viewports, and viewport clipping are outside this subset.

Output coordinates are in millimetres, with Y increasing upward. The viewport
supports absolute units and CSS pixels at 96 per inch. A viewBox supports
`none` or aligned `meet`. Y is measured from the viewport bottom when its
height is available and from the SVG origin otherwise. Native OpenSCAD can
apply different unit and positioning conventions to some SVGs. Curves in the
direct renderer use a 0.01 mm flattening tolerance.

The direct DXF importer accepts planar model-space geometry at Z=0. Closed
outlines may contain lines, lightweight or unfitted legacy 2D polylines with
bulges, circular or elliptical arcs, and SPLINE curves. Spline support
includes degree 1–25, positive rational weights, periodic control-point
curves, and cubic reconstruction from fit points. Planar INSERT expands
nested blocks and arrays. HATCH imports embedded boundaries and holes,
including curved edges. Hatch pattern strokes contribute no geometry.
Associative embedded boundaries and their selected standalone outlines
are included once.

Holes and overlaps follow even-odd filling. Use `layer` for an exact layer
name. An omitted layer selects all model-space layers, and a missing layer
yields an empty profile. The importer uses raw DXF drawing units, a
0.000001-unit endpoint join tolerance, and a 0.01-unit curve tolerance. Open
or ambiguous profiles, width or thickness, nonplanar geometry, clipped or
external blocks, and annotations are unsupported. Generated SCAD still uses
native OpenSCAD `import()`, whose DXF reader may reject SPLINE and HATCH.

### Normals for spherical and axial primitives

The direct renderer assigns exact radial normals to spheres and analytic
side normals to cylinders, cones, and frustums. End caps use axial face
normals and keep a sharp rim. At a pointed cone tip, each incident triangle
uses the limiting side normal at the midpoint of its angular wedge. Those
corner normals share the same geometric tip.

The renderer still uses the Manifold primitive triangles. The direct viewer
and GLB carry the analytic normals through the existing normal properties.

### Normals for extruded outlines

Direct `Linear_Extrude` uses the sampled curve tangents of a single imported
SVG or DXF profile when the final boundary edges can be matched unambiguously.
Side normals include twist and independent X/Y taper. Matching directions
share a shading vertex, while different directions at a join keep separate
normals at the same position, including shallow creases. Caps stay flat.
Twist subdivisions along a sampled chord interpolate its endpoint directions.
The direct viewer and GLB exporter receive the resulting Manifold normals.

Manifold still builds the triangles. Plain polygons, 2D Boolean results,
boundaries changed by intersections or normalization, degenerate tangents,
and collapsed tops use the regular geometry-derived normals when the curve
directions cannot be verified. Generated SCAD still uses the existing
`import()` and `linear_extrude()` calls.

## Windowless PNG experiments

See [Rendering by platform](https://owebeeone.github.io/pythonopenscad/guides/files/#rendering-by-platform) for current user
options. These experiments reused the Windows bitmap drawing function with
a different OpenGL context. They did not exercise the Linux or macOS dispatch
in `generate_resources`.

- **Linux** — Mesa EGL on a surfaceless platform with a pbuffer rendered the
  coloured model with and without axes under Ubuntu on WSL. Both display
  variables were unset. This used llvmpipe software rendering. The current
  lighting, matrix and axis calls need desktop OpenGL compatibility functions.
- **macOS** — An Apple Silicon Mac rendered both images with a legacy CGL
  context and an offscreen framebuffer. The driver reported software vertex
  processing for dashed lines. The graduated axes remained visible.

These probes establish that the drawing code can run without GLUT windows
in the tested environments. They do not establish support on every driver.

## Original compatibility assessment

Assessed against Manifold 4.0.0 and Python OpenSCAD 2.3.0. This is a compatibility
release, not a claim that every new backend API has an OpenSCAD-style wrapper.

| Feature | 2.3.0 behavior | Follow-up |
| --- | --- | --- |
| Robust booleans and new 2D engine | Used by existing booleans, hulls, polygons, offsets and extrusion | Inherited backend improvements; no new operator required |
| Better decimation | `_mesh(tolerance=...)` calls `simplify(tolerance)` | No general simplification node for arbitrary model trees |
| Smooth quads and refinement | Python backend offers `smooth_by_normals`, `refine`, `refine_to_length`, `refine_to_tolerance` | No modeling nodes expose these; current normals support is shading, not surface smoothing |
| Winding-number queries | Bound for Manifold and CrossSection | No convenience API on PoscBase/RenderContext |
| Per-Manifold precision | Uses the v4 float-precision defaults; `_mesh` converts input to float32 | No precision option or Mesh64 path; document loss of tiny detail at large coordinate scales |
| Input/face tracking and ray hits | Low-level mesh ingest accepts run IDs and face IDs; generated primitives do not opt into tracking | No high-level `as_original` or `ray_cast` wrapper |
| Degenerate triangle cleanup | `_mesh` explicitly calls `remove_degenerates` to preserve v3 ingest behavior | Covered by regression test; direct external Manifold ingestion remains caller-controlled |

Advanced callers can use `model.renderObj(M3dRenderer()).get_solid_manifold()`
and the backend's Python methods directly. That is an escape hatch rather than
a new model-tree API. `RenderContextCrossSection.get_solids()` similarly exposes
CrossSection objects. Operations after extraction must account for transforms
and property layouts.

Priorities after this release: (1) precision/Mesh64 controls for small features
or large coordinates, (2) explicit simplification and smoothing/refinement
operators, (3) winding-number and tracked ray queries. Viewer changes remain
separate. The C API's runtime-version/batch-warp additions are not evidence of
new PythonOpenSCAD methods and are not claimed here.

Sources: [v4 release notes](https://github.com/elalish/manifold/releases/tag/v4.0.0),
[migration guide](https://github.com/elalish/manifold/blob/v4.0.0/docs/migrating.md),
[Python bindings](https://github.com/elalish/manifold/blob/v4.0.0/bindings/python/manifold3d.cpp).
Local wrapper evidence: `src/pythonopenscad/m3dapi.py` (`_mesh`, `_polygon`,
`_projection`, and `RenderContextManifold.get_solid_manifold`) and
`src/pythonopenscad/base.py` (public modeling nodes).
