# From a path in the reference website to the Python that made it

Design proposal for the [Python OpenSCAD reference site](../docs/reference-plan.md).
This document describes future work. The current change is documentation only.
The API names below illustrate the contract and are open to review. No package
release, viewer changes or migration of AnchorSCAD are prerequisites for review.

## First page to build

Show one rounded outline with a hole, defined once in a checked-in Python gist.
Use it twice, first in a twisted linear extrusion and then in a partial rotation.
Keep the outline away from the rotation axis. Label both previews with the
operation and the outline name. Include the runnable Python and expected output.

1. Select the front arc in the SVG. Highlight the arc, identify its contour,
   show its name and parameter range, and highlight the matching Python lines.
   Offer **Defined here** for the primitive and **Path assembled here** for the
   contour or path constructor when distinct.
2. Show **Used by** with both extrusion calls. Selecting the rotation changes
   the active preview and highlights that call. **Open use on GitHub** goes to
   the rotation constructor. **Defined here** still goes to the original arc.
3. Choose a marked point on the arc to see its position, tangent and outward
   normal. Label the axes and units. Link to the frame reference and a separate
   example of placing an AnchorSCAD anchor on the swept surface.
4. Download the gist, SVG, GLB or generated SCAD. Keep the diagram and ordinary
   source links usable on a phone, without WebGL, and without JavaScript.

Success means a reader can go from a visible curve to the exact model code
that created it and to every documented use without searching the repository.

## What exists today

- Python OpenSCAD Path identifies a segment by ID and its curve spans.
  SourceAddress adds a parameter and optional side. A join has two incident
  addresses. These identify geometry. They do not store a Python filename or
  line number. The same ID can occur in unrelated paths or successive layers.
- AnchorSCAD Core records a trace on each path operation in extrude.py and
  passes it through to svg_renderer.py. It already has the model caller at
  authoring time. Conversion may run much later inside a renderer.
- Python OpenSCAD has 36 generated gists in the examples groups. Its
  [generator](../src/pythonopenscad/examples/gist_generator.py) and
  [extrusion examples](../docs/site/guides/curves.md) provide the starting material. Direct
  rendering and GLB can carry authored corner normals. Generated polyhedra
  preserve geometry but do not encode the original Python call sites.

## Capture once at the public boundary

Python OpenSCAD Path should own a shared immutable location value and two
independently usable public operations. Keep recording available to adapters.

| Proposed operation | Contract |
| --- | --- |
| `capture_provenance()` | At a public authoring entry point, return the location of the code calling that entry point. Keep filename, one-based line and optional end line and columns. Never retain a live frame or local variables. |
| `record_provenance(target, role, location)` | Associate the supplied location with this occurrence in the active collection. Never inspect the stack, infer a caller or replace a missing value with the adapter's location. |
| `SourceLocation.from_trace(trace)` | Convert an existing filename and line record without recapture. A simple value constructor also supports tools with their own source maps. |

Illustrative pseudocode for two independent entry points follows.

```python
# Direct authoring, inside a public Python OpenSCAD Path operation
location = capture_provenance()
segment = build_segment(...)
record_provenance(segment, "definition", location)

# AnchorSCAD adapter, possibly long after the original path was built
segment = convert_geometry(op)
location = SourceLocation.from_trace(op.trace) if op.trace else None
record_provenance(segment, "definition", location)
```

Both routes must reach the same recorder. Provide a construction route that
does not automatically capture when a caller supplies its own record, including
explicitly unknown provenance. Internal helpers forward the value. No adapter
should count intervening frames, scan package names or store a global
“last caller”. Preserve AnchorSCAD's existing capture and its SVG output.

Apply the same split at the extrusion boundary. Direct Python OpenSCAD records
the user's Linear_Extrude or Rotate_Extrude call. For an AnchorSCAD model,
record the user's extrusion invocation while it is available and forward that
location when rendering. A segment trace cannot identify an extrusion use.
Keep optional helper invocation, path assembly and profile definition records
separate. A factory body defines a curve while the extrusion consumes the factory.

Prefer a scoped collection for documentation builds. Keep source metadata out
of equality, hashing, shape caches, tessellation, mesh properties and generated
SCAD. Register each use before render-cache lookup. Discard frame references
immediately. Test nested collectors and concurrent builds for isolation. Count
capture overhead separately from geometry generation before choosing defaults.

## From recorded occurrences to a static page

Generate one versioned manifest per gist while running the exact published
Python file. Resolve source roots and Git revisions in the build, outside Path.

| Record | Contents |
| --- | --- |
| Source | Repository alias, pinned commit, relative file, start and end lines, optional columns |
| Path instance | Example-local ID, display name, assembly source, contour IDs and fill rule |
| Segment | Path instance, contour, source ID, span interval, definition source and SVG element ID |
| Use | Unique occurrence, operation, input path or factory, profile, use source and preview assets |
| Layer | Use ID, ordered sample index, factory parameter or profile address, height or signed angle, outline instance and placement |
| Derived piece | Surviving source interval or incident join addresses, transformation or offset site when available |

Use deterministic example-local IDs in published links. Two identical paths
built at different locations must remain distinguishable. A loop can generate
many named segments on one source line. A single definition can have many
uses. Preserve both relationships even when geometry is cached. Materialize
the reverse index from uses to definitions and validate all references.

- Link to `https://github.com/{owner}/{repo}/blob/{commit}/{path}#L{start}-L{end}`
  using the actual source repository for each record. Use a single line
  fragment for a one-line call. Encode path components and allow only known
  repository roots. Verify the rendered source matches the committed file.
- Run the checked-in runnable gist, rather than tracing generator templates.
  Label links to generator specifications separately. For unpublished edits,
  notebooks, generated snippets or unknown roots, show the local code excerpt
  when safe or “source unavailable”. Never publish machine paths, frame locals
  or a guessed link to a moving branch.
- For imported SVG, show the import call and a separate asset link with element
  ID when available. Preserve the distinction between an asset element and a
  Python primitive. Omit uncertain mappings.

## SVG and 3D behavior

Generate safe inline SVG with a viewBox and a named group per contour. Keep a
visible stroke and a wider selectable stroke per piece. Use ordinary SVG links
to the corresponding source entry in the page. Give each entry a direct
GitHub link and a list of uses. Offer the same choices in a keyboard-accessible
HTML list with visible focus and text labels. A standalone downloaded SVG can
link directly to the pinned definition and include the uses in its legend.
Escape labels, avoid scripts in downloads and never inline untrusted asset markup.

Show design and resolved boundaries independently. For a trimmed curve,
highlight only the surviving interval and offer the complete original.
For a generated round join, offer both neighboring definitions. For a removed
edge, label it as absent on the resolved boundary. Preserve one-sided frames
at corners. A sampled polyline hit should report an approximate parameter
unless the point has been evaluated analytically.

Load a GLB on demand over a static PNG. Preserve supplied normals, including
split cap edges and pointed cone tips. Give the camera a reset control.
For a later linked view, draw the selected layer outline using its recorded
placement and the GLB coordinate conversion. Validate units, handedness,
centering, twist, taper and signed rotation. A section of the input sweep may
differ from a cut through the final Boolean model. Label it “input layer”.
Picking arbitrary triangles after Boolean operations and computing filled
sections are separate projects.

For profiles, show offset versus height or angle beside the outline. Keep
ledge endpoints and backtracking in traversal order. For factories, start
with labeled representative sections. Add a scrubber for actual accepted
layers when the renderer can report them. Exclude adaptive probes and avoid
rerunning a factory to guess its samples. Preserve repeated heights, mark
welded seams and display a terminal apex as a point. Publish static choices
if a large model exceeds the interactive asset budget.

## Reference site and teaching sequence

Use Material for MkDocs following [YIDL](https://owebeeone.github.io/yidl/)
for navigation and [Astichi](https://owebeeone.github.io/astichi/) for a
compact guide and reference split. Publish stable HTML URLs, unique titles,
canonical links, sitemap, local search and ordinary links between examples
and API pages. Keep source and explanations in the initial HTML.

1. Build a closed outline with named lines, arcs, quadratic and cubic curves.
2. Inspect frames, parameter sides, holes, offsets, joins and trimmed features.
3. Reuse the same outline for both sweeps on the first page described above.
4. Vary an offset profile, then a factory, in both sweep modes. Show sampling,
   derivatives, smooth seams and the fallback when correspondence is lost.
5. Map a planar frame to a 3D AnchorSCAD anchor, including a point between
   sampled layers. Show which package performs each step.
6. Export one model to SCAD, STL, 3MF, GLB and PNG. Compare geometry, shading
   and metadata. Open a GLB in [AnchorSCAD Desktop](https://github.com/owebeeone/anchorscad)
   and demonstrate the separate Python builder route. Explain texture and
   translucency limits. Include the Python OpenSCAD viewer workflow.

Generate a concise llms.txt index, a complete llms-full.txt and individual
Markdown downloads from the same versioned sources. Include the definition
and use links as text, installation constraints, runnable examples and expected
results. No essential explanation should require a pointer or 3D viewer.

## Delivery and checks

1. **Prove attribution.** Test direct authoring and an AnchorSCAD fixture with
   multiple wrapper depths, delayed conversion and missing traces. Assert exact
   model filenames and lines for definitions and both uses. Compare old SVG
   links. Verify identical geometry and cache behavior with capture on and off.
2. **Ship a local prototype.** Build the first gist and manifest. Test two
   equal outlines with distinct origins, one reused path, two calls on the
   same line and repeated factory IDs. Check every link against the pinned
   source. Reject absolute paths and broken source spans in public artifacts.
3. **Validate the page.** Exercise mouse, touch, keyboard, narrow screens,
   JavaScript disabled and WebGL unavailable. Verify that changing the selected
   use keeps the original definition and chooses the matching preview.
4. **Expand coverage.** Test holes, joins, imported assets, signed sweeps,
   backtracking, seam and apex cases. Compare displayed layers to the mesh
   builder's accepted samples. Check a GLB round trip for supplied normals.
5. **Gate publication.** Run the examples with declared dependencies, build
   strictly, verify links and search output, and compare both text downloads
   to the rendered pages. Review a local preview before separate publication.

## Local implementation and preview

The first prototype implements the capture and recording split with one
keyword-only argument on each authoring constructor. Calling it normally
captures the model caller. Supplying `provenance=site` records the supplied
value directly on the occurrence. Explicit None suppresses capture. This
replaces the separate mutable recorder proposed above. The adapter can call
the same constructor after conversion without changing its call depth.
A collector and a global registry are unnecessary for the worked example.
The build indexes its known segments and two extrusion objects.

The [shared outline](../examples/gists_paths/shared_outline.py) includes a
quadratic, a cubic, a line, an arch and a bore. The SVG renderer groups
pieces under a source link with separate move commands for disjoint ranges.
Round joins link both neighbors in the inspector. The [guide](../docs/interactive/provenance.md)
explains the fit. The static page links to the local listing until a matching
blob exists on the fetched origin/master, when it can pin GitHub links to that
commit. The published repository is assumed to be owebeeone/pythonopenscad.

From the repository root, use a Python environment with Python OpenSCAD
installed, PNG rendering support, npm and uv. The preview build
checks the model viewer package digest and copies its license. All browser
assets are served locally.

```sh
mkdir -p build
npm pack @google/model-viewer@4.0.0 --pack-destination build
python docs/interactive/build.py build/google-model-viewer-4.0.0.tgz
uv tool run --from mkdocs==1.6.1 --with mkdocs-material==9.7.7 mkdocs build --strict -f docs/interactive/mkdocs.yml
python -m http.server 8765 --bind 127.0.0.1 --directory build/reference-site
```

Open http://127.0.0.1:8765/ and select the right or left curve. Switch
between linear and rotate. The highlighted definition must stay fixed while
the highlighted use changes. Select a rounded corner and check both
definitions. Verify the links and PNG previews with JavaScript disabled.

### Variable-section pages

Use [Profile layers](http://127.0.0.1:8765/profile/) to step from layer 11 to
12 without changing height. Compare the dashed first outline with the selected
one. The [profile gist](../examples/gists_paths/profile.py) names the foot,
ledge and rim. The offset plot shows the two ledge positions on a vertical line.

On [Factory layers](http://127.0.0.1:8765/factory/) select the outer edge and
move from the first section to the last. The [factory gist](../examples/gists_paths/factory.py)
changes both the radial reach and the height. The selected edge should keep
its source link. The orange loop should follow the model as the camera orbits.
The loop represents the placed input outline and intentionally shows through
the mesh. It does not slice the GLB.

The [page builder](../docs/interactive/layers.py) is specific to these two
deterministic examples. It reuses the renderer's profile and factory samplers
and checks the placed section vertices against the solid before exporting.
Only accepted factory layers are displayed. For arbitrary stateful factories,
capture accepted layers during rendering before extending this approach.
Multi-ring sections, collapsed endpoints, AnchorSCAD integration and
publication remain future work.
