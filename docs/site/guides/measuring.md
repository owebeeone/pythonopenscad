# Measuring

A model can look right and still be wrong: a hole that stops short, or two halves that don't
quite touch. `measure()` finds most of these without opening a viewer.

```python
from pythonopenscad import Cube, Cylinder

plate = Cube([40, 20, 4]) - Cylinder(h=6, r=3, _fn=64).translate([20, 10, -1])
print(plate.measure())

apart = Cube(5) + Cube(5).translate([5.1, 0, 0])
print(apart.measure())
```

```text
x 0..40  y 0..20  z 0..4  volume 3087.08 mm^3  pieces 1
x 0..10.1  y 0..5  z 0..5  volume 250 mm^3  pieces 2
```

The second model is 2 pieces, because of a 0.1 mm gap.

## The values

```python
m = plate.measure()

m.min, m.max       # Opposite corners.
m.size, m.center   # Length along each axis, and the middle.
m.volume           # In cubic millimetres. None for a 2D shape.
m.area             # In square millimetres. None for a solid.
m.pieces           # Parts that don't touch each other.
```

It is a snapshot: change the model and measure again.

## Check a part in code

```python
assert m.pieces == 1
assert m.size == (40, 20, 4)
```

To check that two parts don't collide, measure what they share:

```python
peg = Cylinder(h=10, r=2.8, _fn=64).translate([20, 10, -3])
assert (plate * peg).measure().volume == 0
```

The volume is 0, never `None`, when solids share nothing.

## Centre or scale something of unknown size

Useful for imported files:

```python
from pythonopenscad import Import

logo = Import("filled-profile.svg")
size = logo.measure()
logo = logo.translate([-size.center[0], -size.center[1], 0]).scale(50 / max(size.size))
print(logo.measure())
```

```text
x -25..25  y -16.6667..16.6667  area 1327.78 mm^2  pieces 1
```

## Materials and references

Totals cover what will be printed. Named materials are also measured one by one, and so
are references that are never printed. See [Materials, parts and components](materials.md).

```python
from pythonopenscad import LazyUnion
from pythonopenscad.materials import Material

lid = Cube([40, 20, 2]).translate([0, 0, 4])
model = LazyUnion()(plate.setDescriptor(Material("Base")), lid.setDescriptor(Material("Lid")))
print(model.measure().materials["Lid"])
```

```text
x 0..40  y 0..20  z 4..6  volume 1600 mm^3  pieces 1
```

## Save it

```python
from pythonopenscad import generate_resources

generate_resources(model, three_mf="box.3mf", measurements="box.json")
```

The JSON file describes the same geometry as the files written with it. In Python,
`m.to_dict()` gives the same values.
