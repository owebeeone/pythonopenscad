# Find the caller of a path operation

Use `segment.provenance` to find where a named segment was created. A curve
created separately has its own `curve.provenance`. The path records assembly,
the offset records its operation and each extrusion records the use of its
input. Reusing a path leaves its definition unchanged.

## Forward a location from another library

An adapter can pass the caller it already knows. This example uses a Python
traceback summary like the one stored by AnchorSCAD.

```python
from traceback import FrameSummary
from pythonopenscad.path import Line, SourceLocation, SourceSegment

trace = FrameSummary("model.py", 42, "outline")
site = SourceLocation.from_trace(trace)
line = Line(0j, 5+0j, provenance=site)
edge = SourceSegment.from_curve("floor", line, provenance=site)
assert edge.provenance.lineno == 42
```

Pass the same keyword at each adapted construction boundary. At the extrusion
use the trace of the extrusion call, rather than the segment's trace. Passing
`provenance=None` explicitly disables capture for that call. In a new public
wrapper, call `capture_provenance()` inside the wrapper to get its caller.
It returns an immutable location or None where frames are unavailable.

## What survives an offset

A source address identifies a segment, a parameter and an optional side.
Use the resolved boundary's pieces to find the remaining intervals. Keep
separate subpaths when trimming leaves gaps. A round join has incoming and
outgoing addresses. Link both original curves and the offset operation.

The [interactive example](index.md) uses exact circular arcs and lines.
It fits cubic pieces to the other offset curves by interpolating the endpoints
and thirds and checking seven interior points. The sampled error target is
0.0001 model units. This is a display approximation, not a certified bound.
The solid uses the original analytic boundary.

## Viewing the result

Download the GLB to see authored normals in AnchorSCAD Desktop through
**Tools → Open**. Its GLB reader omits textures and shows translucent
materials as solid. The SCAD polyhedron preserves the shape and uses the
receiving renderer's shading. See the
[desktop guide](https://github.com/owebeeone/anchorscad#readme).
