# Manifold 4 compatibility and remaining API gaps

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
