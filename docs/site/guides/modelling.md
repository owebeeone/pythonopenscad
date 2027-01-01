# Modelling

Complete samples for the jobs that come up most often. Each prints measurements, so that you
can check your own copy.

## Rules that prevent most mistakes

- **Cut past the surface.** Start a hole 1 mm before the part and end it 1 mm after.
  A cut that ends exactly at a surface can leave a skin of zero thickness.
- **Overlap what should fuse.** Shapes that share a whole face join. Shapes
  that share only an edge or a point don't make a sound part.
- **Order matters.** Methods apply in the order written. Rotate a shape first, then move it.
- **Set `_fn` on curves.** It is the number of segments in a full circle. Use 48 to 128 for
  parts that you will print.
- **Point a cylinder.** It starts along +z. `rotate([0, 90, 0])` points it along +x, and
  `rotate([-90, 0, 0])` along +y.
- **Count the pieces.** `part.measure().pieces` should be 1 for a single part.

## Brackets: fused solids, and holes in two directions

```python
from pythonopenscad import Cube, Cylinder, Polygon, generate_resources

floor = Cube([50, 24, 5])
back = Cube([50, 5, 30]).translate([0, 19, 0])
# Draw the side view as (y, z). This rotation stands it up and extrudes it along x.
rib = Polygon([(8, 4), (20, 4), (20, 16)]).linear_extrude(height=5).rotate([90, 0, 90]).translate([22, 0, 0])

bracket = floor + back + rib
for x in (10, 40):
    bracket -= Cylinder(h=7, r=3, _fn=64).translate([x, 8, -1])
    bracket -= Cylinder(h=7, r=2, _fn=64).rotate([-90, 0, 0]).translate([x, 18, 22])

generate_resources(bracket, stl="bracket.stl")
print(bracket.measure())
```

```text
x 0..50  y 0..24  z 0..30  volume 12092.2 mm^3  pieces 1
```

## Cups and trays: hollow parts and blind holes

```python
from pythonopenscad import Cube, Cylinder, generate_resources

# The cavity starts 3 mm up, which leaves a floor, and ends above the rim.
cup = Cylinder(h=20, r=30, _fn=96) - Cylinder(h=20, r=28, _fn=96).translate([0, 0, 3])

# Move each peg outward, then turn it around the z axis.
for angle in (0, 120, 240):
    peg = Cylinder(h=7, r=4, _fn=48).translate([18, 0, 2]).rotate([0, 0, angle])
    screw = Cylinder(h=6, r=1.5, _fn=48).translate([18, 0, 4]).rotate([0, 0, angle])
    cup = cup + peg - screw      # The screw hole stops 4 mm up, so the floor stays closed.

cup -= Cube([10, 8, 5], center=True).translate([29, 0, 12.5])     # A window in the wall.

generate_resources(cup, stl="cup.stl")
print(cup.measure())
```

```text
x -30..30  y -30..30  z 0..20  volume 15383.3 mm^3  pieces 1
```

## Turned parts: revolve a profile

```python
from pythonopenscad import Cube, Polygon, generate_resources

# Points are (distance from the axis, height). The slope near the top is a chamfer.
profile = Polygon([(3, 0), (12, 0), (12, 4), (8, 4), (8, 13), (6, 15), (3, 15)])
spool = profile.rotate_extrude(_fn=96)
spool -= Cube([10, 2, 17]).translate([0, -1, -1])      # A keyway, on one side only.

generate_resources(spool, stl="spool.stl")
print(spool.measure())
```

```text
x -12..12  y -12..12  z 0..15  volume 3339.28 mm^3  pieces 1
```

Keep the profile at x = 0 or more. For part of a turn, use `rotate_extrude(angle=90)`.

## Rounded shapes: hull and offset

```python
from pythonopenscad import Circle, Cylinder, Hull, Square, generate_resources

# Hull wraps shapes like a rubber band: four posts make a rounded plate.
post = Cylinder(h=4, r=6, _fn=64)
plate = Hull()(*[post.translate([x, y, 0]) for x in (6, 54) for y in (6, 34)])

# In 2D, offset grows or shrinks an outline. Outward and back again rounds inside corners.
cross = Square([40, 8], center=True) + Square([8, 24], center=True)
rounded = cross.offset(r=3, _fn=48).offset(r=-3, _fn=48)
plate -= rounded.linear_extrude(height=6).translate([30, 20, -1])

generate_resources(plate, stl="plate.stl")
print(plate.measure())
```

```text
x 0..60  y 0..40  z 0..4  volume 7611.68 mm^3  pieces 1
```

## Twisted and tapered shapes

```python
from pythonopenscad import Circle, Square, generate_resources

petals = Square([24, 24], center=True) + Square([24, 24], center=True).rotate([0, 0, 45])
vase = petals.linear_extrude(height=60, twist=90, scale=1.4, slices=60)

generate_resources(vase, stl="vase.stl")
print(vase.measure())
```

```text
x -23.7588..23.7588  y -23.7588..23.7588  z 0..60  volume 58813.7 mm^3  pieces 1
```

A positive `twist` turns clockwise seen from above. `scale` is the size of the top compared
with the bottom. More `slices` make a smoother twist.

## Outlines that change with height

`linear_extrude` can only twist and scale one outline. When the outline itself must change,
as in a square that becomes round, or ribs that grow and fade, describe it with a **path
factory**. This is also called a factory extrusion. You write a function that returns the
outline at any height, and the library joins the layers into one smooth solid:

```python
import cmath
import math

from pythonopenscad import Cylinder, Linear_Extrude, generate_resources
from pythonopenscad.path import Contour, EllipticalArc, Line, Path, PathFactory, PathFactoryLayer, SourceSegment


class Post(PathFactory):
    """A square with round corners. The corners grow until the top is almost a circle."""

    def samples(self):
        return [i / 24 for i in range(25)]      # From 0 at the bottom to 1 at the top.

    def sizes(self, r):
        half, corner = 20 - 5 * r, 3 + 11.5 * r
        return half, corner, half - corner      # Half the width, the corner radius, half the flat side.

    def layer(self, r):
        half, corner, flat = self.sizes(r)
        edges = []
        for i in range(4):                      # One side and one corner, turned four times.
            turn = 1j ** i
            side = Line(turn * (half - flat * 1j), turn * (half + flat * 1j))
            arc = EllipticalArc(turn * (flat + flat * 1j), corner, corner * 1j, i * math.pi / 2, math.pi / 2)
            edges += [SourceSegment.from_curve(f"side-{i}", side), SourceSegment.from_curve(f"corner-{i}", arc)]
        return PathFactoryLayer(50 * r, Path((Contour(tuple(edges)),), tolerance=0.02))

    def derivative(self, r, address):
        """How fast the point at address moves in x, y and z as r grows."""
        kind, i = address.segment_id.split("-")
        turn, t = 1j ** int(i), address.t
        if kind == "side":
            move = turn * (-5 - 16.5j * (2 * t - 1))
        else:
            move = turn * (-16.5 - 16.5j + 11.5 * cmath.exp(1j * t * math.pi / 2))
        return move.real, move.imag, 50


post = Linear_Extrude(path=Post()) - Cylinder(h=52, r=6, _fn=96).translate([0, 0, -1])

generate_resources(post, stl="post.stl", glb="post.glb")
print(post.measure())
```

```text
x -20..20  y -20..20  z 0..50  volume 52234.6 mm^3  pieces 1
```

- `r` runs from 0 to 1. `samples` lists the layers that must exist. Extra layers are added
  where the shape needs them.
- Every layer must have the same named pieces, in the same order. A feature that appears
  partway up is there from the start, with no height yet.
- `derivative` says how fast each point moves. It makes the shading exact, and
  chooses how the surface is split into triangles between layers. The method is required, but
  it can return `None`, which gives flat shading.
- The outline can follow any formula, so one factory can combine a curved silhouette with a
  surface pattern. Many short lines and layers make a detailed pattern, but take longer. Try a
  new shape with a quarter of the layers first.

When edges cross the layers at a slant, meet, or stop partway up, the library needs to know
which points belong together. The [net vase](../examples/net_vase.md) does all of this:

1. Put points where the outline turns, and close together on curves. Use only as many as each
   layer needs. The number may change from layer to layer.
2. Name each line for what it is, such as the two corners it joins. The library treats the
   same name on two layers as the same line, so a number that counts round the outline is
   wrong once the points change.
3. Name the edges that carry on from layer to layer in `boundaries(r)`. This keeps them
   straight.
4. List the corners that begin or end partway up, such as where two ribs meet, in
   `corners(r)`. This prevents long thin triangles beside them.
5. Use layers close enough together for the steepest detail. The net vase uses 0.35 mm.
6. Print `Linear_Extrude(path=...).factory_deviations(tolerance=0.1)`. It lists where the
   triangles are too far from your outlines. See
   [check a factory extrusion](curves.md#check-a-factory-extrusion).

See [exact curves](curves.md#vary-an-outline-with-a-pathfactory) for holes, points at the
ends, and sweeps around an axis. Two simpler cases don't need a factory: a round part is a
[turned profile](#turned-parts-revolve-a-profile), and a pattern of separate ribs or bumps
can be joined onto a plain body with `Union()(body, *bumps)`.

## Parts that move

Leave a gap of 0.3 to 0.5 mm between parts that print in place, and check that the
number of pieces is what you expect. See
[rotating rings](../examples/rotating_rings.md) for a complete one.
