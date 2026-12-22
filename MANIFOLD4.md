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
Complex concave sums can be slow. The direct renderer accepts ASCII and binary STL files. Use the
OpenSCAD executable for other import formats and `surface()`.

## Windowless PNG experiments

See [Rendering by platform](README.md#rendering-by-platform) for current user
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
