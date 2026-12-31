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

## Parts that move

Leave a gap of 0.3 to 0.5 mm between parts that print in place, and check that the
number of pieces is what you expect. See
[rotating rings](../examples/rotating_rings.md) for a complete one.
