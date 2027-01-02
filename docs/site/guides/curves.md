# Exact curves

A `Circle` is a polygon with many sides. A **path** keeps the real curve, so walls
shade smoothly, offsets stay exact, and you choose the resolution at the end.
Use one for gaskets, cams, and outlines that change along a sweep. For most other parts,
ordinary shapes with a larger `_fn` are simpler.

Points are complex numbers, `x + y*1j`. Each curve starts where the previous one ends,
and the last returns to the start:

```python
import math

from pythonopenscad import Linear_Extrude, generate_resources
from pythonopenscad.path import Contour, EllipticalArc, Line, Path, SourceSegment


def outline(*curves):
    return Path((Contour(tuple(SourceSegment.from_curve(f"edge-{i}", c) for i, c in enumerate(curves))),))


# A slot 24 long and 8 wide: bottom, right end, top, left end.
slot = outline(
    Line(-8-4j, 8-4j), EllipticalArc(8+0j, 4, 4j, -math.pi / 2, math.pi),
    Line(8+4j, -8+4j), EllipticalArc(-8+0j, 4, 4j, math.pi / 2, math.pi),
)
washer = Linear_Extrude(height=2, path=slot.offset(1.5)) - Linear_Extrude(height=4, path=slot).translate([0, 0, -1])

generate_resources(washer, stl="washer.stl", glb="washer.glb")
print(washer.measure())
```

```text
x -13.5..13.5  y -5.5..5.5  z 0..2  volume 185.537 mm^3  pieces 1
```

`EllipticalArc` takes the centre, the x and y axes, the start angle and the sweep. Both angles
are in **radians**, and the last is how far the arc turns, not where it ends. A circle of
radius `r` has the axes `r` and `r * 1j`, and a sweep of `math.tau`.

`offset` with a positive distance grows the outline, and with a negative one shrinks it.
The rest of this page covers sweeps in detail.

## Extrude an analytic path

Choose the input that describes how your cross-section changes.

| Shape | Sweep input | Runnable example |
| --- | --- | --- |
| One outline, optionally twisted or tapered | `path=outline` or `path=outline.offset(distance)` | [One outline, two sweeps](https://github.com/owebeeone/pythonopenscad/blob/master/examples/gists_paths/shared_outline.py) |
| A shoulder, ledge or groove around the outline | `path=outline, profile=offsets` | [Rounded plinth](https://github.com/owebeeone/pythonopenscad/blob/master/examples/gists_paths/profile.py) |
| Features that move independently | `path=factory` | [Flared sector](https://github.com/owebeeone/pythonopenscad/blob/master/examples/gists_paths/factory.py) |

Each example writes GLB and SCAD files. Inspect the GLB for smooth walls
and sharp cap edges. The [interactive preview](https://github.com/owebeeone/pythonopenscad/blob/master/dev-docs/path-reference.md#local-implementation-and-preview)
also shows how the outline changes at each sampled layer.

### Set up path extrusion

Import curves, addresses and factories from `pythonopenscad.path` so they
share the backend's types. PythonOpenSCAD bundles Path and Lofter, including
the SVG and DXF converters. A single installation provides all three. Lofter
joins rings and caps solids internally.

### Sweep a fixed outline

Pass a `pythonopenscad.path.Path` or a resolved `OffsetBoundary` as the
keyword-only `path=` input to `Linear_Extrude` or `Rotate_Extrude`. Construct a
closed profile from curves, or call `Path.offset(distance)` to extrude an
offset. A path extrusion takes its entire profile from `path=`. To extrude a
PythonOpenSCAD shape, attach it as a child as usual.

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

Inspect
`segment.provenance`, `outline.provenance` and `extrusion.provenance` for
the Python locations of each operation. Both path extrusion constructors
and `ExtrusionProfile` accept keyword-only `provenance=site` to forward a
previously captured location. An explicit `None` disables capture. A path
used twice keeps its original definition and each use gets its own location.
These locations stay out of generated SCAD and geometry comparisons.

Run [one outline, two sweeps](https://github.com/owebeeone/pythonopenscad/blob/master/examples/gists_paths/shared_outline.py) or
[build the interactive SVG and GLB preview](https://github.com/owebeeone/pythonopenscad/blob/master/dev-docs/path-reference.md#local-implementation-and-preview).
See the [adapter example](https://github.com/owebeeone/pythonopenscad/blob/master/docs/interactive/provenance.md) for forwarding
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
- Name an edge in `boundaries(r)` when it continues from layer to layer, so
  that it stays straight. List a corner in `corners(r)` when it begins or ends
  partway, such as the tip of a notch or the place where two ribs meet. Return
  each corner only at the parameters where it exists. If one of two adjacent
  layers lacks it, that layer gets a point beside it. Otherwise the corner
  joins to the nearest existing points, which can leave long thin triangles.
  Listing edges in `corners(r)` adds points that they don't need. In a full
  turn, the seam layers get no added points.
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
probe parameters. `boundaries(r)` and `corners(r)` are evaluated for each
rendered regular section. The context also carries `path_fn`, `path_fa`, and `path_fs` for
outline sampling, independently of the sweep settings.

PythonOpenSCAD bisects intervals when the physical angular step is too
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

### Check a factory extrusion

The library draws straight triangles between layers. `factory_deviations()` measures how far
those triangles are from your outlines, so you don't have to look for bad ones:

```python
import math
from pythonopenscad import Linear_Extrude
from pythonopenscad.path import Contour, Line, Path, PathFactory, PathFactoryLayer, SourceSegment


class Barrel(PathFactory):
    """A square post that is wider in the middle."""

    def __init__(self, tolerance):
        self.tolerance = tolerance

    def samples(self):
        return 0, 1

    def layer(self, r):
        half = 10 + 4 * math.sin(math.pi * r)
        points = [half * turn for turn in (-1 - 1j, 1 - 1j, 1 + 1j, -1 + 1j)]
        edges = [SourceSegment.from_curve(name, Line(a, b)) for name, a, b in
                 zip(("front", "right", "back", "left"), points, points[1:] + points[:1])]
        return PathFactoryLayer(30 * r, Path((Contour(tuple(edges)),), tolerance=self.tolerance))

    def derivative(self, r, address):
        return None


rough = Linear_Extrude(path=Barrel(tolerance=2))
smooth = Linear_Extrude(path=Barrel(tolerance=0.1))
print(rough.factory_deviations(tolerance=0.5))
print(smooth.factory_deviations(tolerance=0.5))
```

```text
2 deviations over 0.5 mm, 3 layers
1.17 mm missing at r=0.25, position 7.5, point (-12.00, -12.00, 7.50), contour 'outline', segment 'front' t=0
  between r=0 and r=0.5, in the triangle
    r=0 segment 'front' t=0 = segment 'left' t=1 (unnamed)
    r=0 segment 'front' t=1 = segment 'right' t=0 (unnamed)
    r=0.5 segment 'front' t=0 = segment 'left' t=1 (unnamed)
1.17 mm missing at r=0.75, position 22.5, point (-12.00, -12.00, 22.50), contour 'outline', segment 'front' t=0
  between r=0.5 and r=1, in the triangle
    r=0.5 segment 'front' t=0 = segment 'left' t=1 (unnamed)
    r=0.5 segment 'front' t=1 = segment 'right' t=0 (unnamed)
    r=1 segment 'front' t=0 = segment 'left' t=1 (unnamed)
No deviations over 0.5 mm, 11 layers
```

It cuts the sides a quarter, half and three quarters of the way between each pair of layers,
and compares each cut with `layer(r)` in both directions. Each entry is the worst place on one
contour between two layers. It gives the distance in millimetres, whether the model has excess
or missing material, and the place as `r`, a point on the model, and the address on your
outline. The corners of the triangle there show which layers and segments it joins, and their
names from `boundaries()` and `corners()`.

Look at an entry to choose what to change:

- To add a layer, put an `r` inside `between` in `samples()`. A smaller `tolerance` on the
  `Path` also lets the library add layers, as above.
- If an edge carries on through both layers but the triangle joins it to something else, name
  it in `boundaries()`.
- If a corner exists on only one of the two layers, list it in `corners()`.
- If both layers are right but too coarse along a curve, add points or set `path_fn`,
  `path_fa` or `path_fs`.

Then run it again, because each pair of layers reports only its worst place. An empty report
means that no cut was over the tolerance. It does not prove the whole surface, and the ends,
flat ledges, wall thickness and printability are not checked. The factory must not start or
end at an apex. The check builds the extrusion first, so it takes about twice as long.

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

Every curve meets both the angle and the length setting, so adding a setting never
makes a curve coarser. OpenSCAD's `$fa` and `$fs` work differently: a circle there
uses whichever gives fewer fragments. For a circular piece, the full-turn count
rounds up the larger of `360/fa` and `circumference/fs`, with a floor of five
fragments, or three for tiny circles. Each arc gets its fraction of that count,
rounded up. Elliptical arcs and spline spans subdivide using sampled interior
tangent turn and numerical arc length. These estimates differ from a strict
geometric bound. Boundary sampling with
explicit angle or length replaces the default chord-error sampling.
