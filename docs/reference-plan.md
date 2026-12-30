# Python OpenSCAD reference website plan

See the [path examples and source provenance plan](../dev-docs/path-reference.md) for the interactive SVG, GLB and downloadable reference design.

## What readers should be able to do

- Find an API by its Python name or its OpenSCAD equivalent.
- Check exact signatures, defaults, units, precedence, and valid combinations.
- See what happens in direct Manifold rendering, generated SCAD, and each export format.
- Start from a runnable example and find the reference pages for the operations it uses.

## Use OpenSCAD's reference as the model

OpenSCAD gives learners a tutorial, gives users a workflow manual, and gives
people looking up an operation both a categorized language reference and a
compact cheat sheet. Use the same navigation pattern. Keep a compact Python
operation index linked to deep reference pages, with OpenSCAD names searchable
as aliases. Categories such as 2D objects, 3D objects, transforms, and Booleans
will be familiar. [OpenSCAD documentation](https://openscad.org/documentation.html) ·
[OpenSCAD cheat sheet](https://openscad.org/cheatsheet/)

The OpenSCAD language manual makes the primitive and extrusion entries useful
with parameter explanations, examples, and separate notes on tessellation and
orientation. Give the Python pages that same level of detail. Link to upstream
SCAD semantics and explain the Python and backend-specific behavior with
original examples. Keep Python modeling and runtime behavior in the main
navigation. [OpenSCAD language reference](https://en.wikibooks.org/wiki/OpenSCAD_User_Manual/The_OpenSCAD_Language)

## Site structure

| Section | Contents |
| --- | --- |
| Start here | Installation, first solid, first Boolean, interactive preview, and exporting a model. |
| Guides | Modeling in Python, reusing geometry, using an analytic path, sweeping a variable outline, rendering across platforms, and selecting an export format. |
| Reference | 2D primitives and text, 3D primitives and meshes, extrusions, transforms, Boolean operations, imports, tessellation, render sessions, viewers, and exports. |
| Path reference | Curves, closed contours and fill, source addresses and frames, resolved offsets, open extrusion profiles, factories, and terminal apexes. Link to the Path package for its full standalone API. |
| OpenSCAD cheat sheet | Python and SCAD names side by side, including constructor-with-children and chained methods. Link each row to a stable reference URL. |
| Compatibility and changes | Direct Manifold versus SCAD behavior, format support, installation status of optional dependencies, and release notes. Mark development-only APIs with their actual requirements. |

## Reference entry template

1. **Signature and aliases.** Show the Python constructor or function,
   accepted child geometry, equivalent SCAD operation, and method form where available.
2. **Parameters.** Give type, units, default, precedence, and valid combinations.
   Explain inherited tessellation and distinguish outline, profile, and sweep sampling.
3. **Geometry.** State coordinate systems, direction, winding, caps, and expected
   error cases. Include a short runnable example and a diagram when orientation
   is hard to infer from code.
4. **Backend and export behavior.** Show where a direct model and a SCAD export
   share geometry. Identify where shading normals travel, and when fallback
   normals are used.
5. **Related entries.** Link to a worked guide, relevant Python operations, and
   the upstream OpenSCAD section.

## First reference pages

- **Sphere and Cylinder.** Document radius and diameter precedence, centering,
  facet controls, exact radial or tapered wall normals, cap creases, and both
  orientations of a pointed cone. Keep geometry tessellation and shading
  behavior separate in the explanation.
- **Linear and rotational extrusion.** Show the existing 2D-child form and the
  analytic path form. Use parallel examples for a constant outline, an open
  offset profile, and a factory. Explain supported options, axis contact,
  signed sweeps, seam welding, and source-matched normals.
- **Path authoring and factories.** Explain why source addresses and explicit
  derivatives are useful. Include a named feature with a varying vertex
  count, an apex, and a lookup on an offset boundary. Link to AnchorSCAD's
  documentation for anchor placement and SVG source provenance.
- **Text, import, and export.** Describe the available text and curve behavior
  per documented release. Cover SVG/DXF import, SCAD geometry, direct
  preview, GLB for shading normals, and STL/3MF for print workflows.

## Build and publish in stages

1. **Inventory.** Use the public exports and constructor argument specs to
   inventory documented operations, aliases, and parameter defaults. Classify
   the current README and examples by their destination. Leave the README as
   the project overview and quick start.
2. **Prototype.** Build a small static Markdown site with search and stable
   heading links. Use Sphere, Cylinder, Linear Extrude, and one factory
   guide to test navigation, the entry template, and generated signatures.
   Generate signatures from the API declarations and keep behavior, caveats,
   and worked examples in editable prose.
3. **Expand and validate.** Fill out the operation index and backend matrix.
   Test runnable examples with their declared dependencies. Check internal
   links, signature drift, and a preview build in CI. Keep existing inbound
   links working as sections move.
4. **Publish.** Choose the hosting target after the preview is reviewed.
   Publish release-aligned docs plus a clearly labeled development preview.
   Treat site publishing as a separate change from package releases.

The first milestone is complete when readers can find the same operation
by either naming convention, run representative examples, and identify which
backend and export format deliver the behavior shown.
