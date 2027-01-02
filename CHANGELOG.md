# Changelog

## Unreleased

- Add `factory_deviations(tolerance=0.1)` to `Linear_Extrude` and `Rotate_Extrude`.
  It reports where the sides of a `PathFactory` extrusion are too far from the
  factory's own outlines between layers, as places on the model and the factory.
- Fix a false crease along `PathFactory` extrusions whose outline is one closed curve,
  such as an ellipse. Some corners where the curve starts and ends had flat normals.
- Every example defines `PYTHONOPENSCAD_MODELS`, the list that the AnchorSCAD desktop
  viewer needs to open a script. The docs explain it.
- **Changed:** circles and arcs in analytic outlines and profiles now meet both the angle
  and the length setting when both are given, as ellipses and splines do. They used
  whichever gave fewer fragments. Use only one setting to keep the old count. `$fa` and
  `$fs` are unchanged.
- Smooth `path=` extrusions build up to twice as fast, with the same surfaces.

## 3.1.0

- Add `model.measure()`, which returns the bounds, size, center, volume or area
  and number of separate pieces of a 2D or 3D model, with the same for each
  named material and nonprinting reference. `RenderSession.measure()` shares
  cached shapes.
- Add `generate_resources(..., measurements="part.json")` to save the
  measurements of the same geometry as the exported files.
- **Changed:** `write()` now requires a filename ending in `.scad`. It always wrote
  OpenSCAD source, even to a name like `part.stl`. The error names the
  `generate_resources` argument to use. `dump()` and `dumps()` are unchanged.
  AnchorSCAD output name formats for OpenSCAD files must end in `.scad` too.
- Explain where shapes belong when one is passed as a setting, as in
  `Difference(a, b)` or `Color("red", part)`, or when a list is passed as a shape.
- Add an introduction to `help(pythonopenscad)`, path examples to
  `help(pythonopenscad.path)`, and ordinary Python types to signatures.
- Add a documentation website with guides, examples, a reference made from the
  code, and `llms.txt` for AI assistants. Models can be turned in 3D on the page.
  Most of the README moved there.
- Fix `Polyhedron` with faces wound clockwise from outside, as OpenSCAD requires.
  Direct rendering made such solids inside out, with a negative volume. Faces
  wound the other way still work.
- Build `PathFactory` extrusions about three to seven times faster, with the
  same shapes. Outlines of many short lines gain the most.
- Add `PathFactory.corners(r)`, which lists the corners that begin or end partway
  along a sweep. The surface beside them no longer has long thin triangles.
- Correct the documented order of `Rotate` angles: x, y, then z.
- Remove a PyOpenGL warning when the package is used.
- Add 21 realistic example parts in `pythonopenscad.examples.parts`, and include
  the import and path examples in the package.
- Store part names in 3MF files, as in GLB. This requires
  `anchorscad-3mf` 0.4.2.

## 3.0.4

- Preserve mixed 3MF display colours on solids and references without
  splitting the mesh or changing filament assignments.
- Allow preview STL exports to include selected reference regions.
  Printable STL exports still exclude references by default.

## 3.0.3

- Fix GLB exports where hidden faces showed through solid models and anchor
  arrows. The exporter now enables blending only when the stored material
  or a referenced vertex has translucent colour.

## 3.0.2

- Speed up Manifold render cache comparisons for large meshes. The cache
  checks point and triangle data afresh for each region, so edits between
  region reads still take effect.

## 3.0.1

- Fixed an intermittent OpenGL crash during repeated PNG previews. Each
  viewer now releases its own graphics buffers before closing the window
  or replacing the model. Multiple windows can share geometry safely.

## 2.5.0

- Added `RenderSession`, which shares repeated shapes between renders of related
  models. Repeated shapes within one model are now also built only once.
- Added `Component` and `Ontology` to label the components of a model and describe
  how the labels are related. 3MF and GLB files store both.
- Added GLB export, for viewing: `generate_resources(..., glb=...)`,
  `pythonopenscad.glb.write_glb` and `--glb`.

## 2.4.0

- Use the wider cone radius when determining Manifold tessellation.

- Added `generate_resources()` for shared PNG, STL and 3MF rendering and optional
  SCAD output. Windows PNG generation uses a windowless OpenGL bitmap.

- Added direct STL import through Manifold for ASCII and binary meshes.

- Added 2D and 3D Minkowski sums to the Manifold renderer alongside its
  existing 2D and 3D convex hull support.

## 2.3.1

- Validate polygon outlines and holes before rendering. Missing or too few points,
  short paths and out-of-range indices now raise clear errors.
- Reject fractional, string and boolean path indices before integer conversion.
  Python and NumPy integer indices remain supported.

## 2.3.0

Manifold 4 support and direct multi-material 3MF export.

- Export aligned, named material meshes with AnchorSCAD 3MF by default.
  Support portable output and Orca project templates.
- Keep nonphysical references outside the portable build and support visible,
  nonprintable items in OrcaSlicer and PrusaSlicer with AnchorSCAD 3MF 0.2.0.
- Resolve installed fallback fonts by family when the requested font is missing.
- Toggle named material regions independently in the OpenGL viewer.
- Require manifold3d >=4.0.0,<5. Manifold 3 is no longer supported by this release.
- Update circular-quality calls, positive-fill cross-section construction,
  mesh simplification, and projection for the Manifold 4 API.
- Keep generated normals in Manifold 4's reserved channels and preserve RGBA
  under transforms. Convert to the existing viewer layout at its boundary.
- Keep legacy PythonOpenSCAD mesh vertex layout (XYZ/RGBA/normals) and accept
  both legacy (n,4,3) and current (n,3,4) mesh run transforms.
- Explicitly remove degenerate triangles after mesh ingest, retaining the
  cleanup performed automatically by Manifold 3.
- Honor object/global `_fn`, `_fa`, and `_fs` when rendering meshes.
- Install PyOpenGL's GLUT extra for the Windows native viewer. Require
  PyOpenGL >=4.0.0,<5. Python >=3.10 remains supported.
- Collect both test filename conventions, keep default tests headless, and
  add regression coverage for the original comprehensive primitive gallery.
- Correct nested intersection grouping, multi-child 2D reductions, Euler and
  scalar rotations, planar resize and negative-X revolve placement.
- Carry planar debug/background geometry through transforms and extrusion;
  handle disabled and empty inputs without changing dimensionality or crashing.
- Honor explicit zero extrusion scale, normalize named RGBA colors, scope
  SHOW_ONLY traversal state to each render, and bake context transforms once
  during consolidation and insertion.
- Preserve concrete empty outputs for directly disabled roots and dimensional
  inference for nested empty operands, including empty-left subtraction.
- Generate unified extrusion geometry once; planar DEBUG modifies only vertex
  alpha and survives planar hull. Existing triangles interpolate highlight
  boundaries instead of splitting the modeled solid for exact preview seams.

Mesh tolerance now requests explicit simplification after ingest. Relative
precision, tessellation, and triangle counts can differ from Manifold 3;
compare geometry with tolerances rather than expecting identical topology.
The original gallery uses the existing native viewer rather than Qt.
Known viewer transparency, lifecycle, and rendering-fallback issues are deferred.
