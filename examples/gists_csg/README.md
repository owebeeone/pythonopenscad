# CSG Modelling

These gists demonstrate the use of CSG operations to create complex shapes.

## Union
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Sphere, Translate, Union

MODEL = Union()(
    Color("red")(Cube(10)),
    Color("blue")(Translate([5,5,5])(Sphere(r=7)))
)
```
    
### Image:
![Union](union_functional.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.union_functional --view
```

### Equivalent OpenSCAD Code:
```js
union() {
  color(c="red") {
    cube(size=10.0);
  }
  color(c="blue") {
    translate(v=[5.0, 5.0, 5.0]) {
      sphere(r=7.0);
    }
  }
}

```

## Union
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Sphere, Translate

MODEL = Color('red')(Cube(10)) + Color('blue')(Translate([5,5,5])(Sphere(r=7)))
```
    
### Image:
![Union](union_operator.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.union_operator --view
```

### Equivalent OpenSCAD Code:
```js
union() {
  color(c="red") {
    cube(size=10.0);
  }
  color(c="blue") {
    translate(v=[5.0, 5.0, 5.0]) {
      sphere(r=7.0);
    }
  }
}

```

## Difference
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Difference, Sphere

MODEL = Difference()(
    Color("red")(Cube(10, center=True)),
    Color("blue")(Sphere(r=7))
)
```
    
### Image:
![Difference](difference_functional.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.difference_functional --view
```

### Equivalent OpenSCAD Code:
```js
difference() {
  color(c="red") {
    cube(size=10.0, center=true);
  }
  color(c="blue") {
    sphere(r=7.0);
  }
}

```

## Difference
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Sphere

MODEL = Color('red')(Cube(10, center=True)) - Color('blue')(Sphere(r=7))
```
    
### Image:
![Difference](difference_operator.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.difference_operator --view
```

### Equivalent OpenSCAD Code:
```js
difference() {
  color(c="red") {
    cube(size=10.0, center=true);
  }
  color(c="blue") {
    sphere(r=7.0);
  }
}

```

## Intersection
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Intersection, Sphere

MODEL = Intersection()(
    Color("red")(Cube(10, center=True)),
    Color("blue")(Sphere(r=7))
)
```
    
### Image:
![Intersection](intersection_functional.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.intersection_functional --view
```

### Equivalent OpenSCAD Code:
```js
intersection() {
  color(c="red") {
    cube(size=10.0, center=true);
  }
  color(c="blue") {
    sphere(r=7.0);
  }
}

```

## Intersection
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Sphere

MODEL = Color('red')(Cube(10, center=True)) * Color('blue')(Sphere(r=7))
```
    
### Image:
![Intersection](intersection_operator.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.intersection_operator --view
```

### Equivalent OpenSCAD Code:
```js
intersection() {
  color(c="red") {
    cube(size=10.0, center=true);
  }
  color(c="blue") {
    sphere(r=7.0);
  }
}

```

## Hull
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Hull, Sphere, Translate

MODEL = Hull()(
    Color("red")(Translate([-10,0,0])(Sphere(r=5))),
    Color("blue")(Translate([10,0,0])(Cube([1,1,15], center=True)))
)
```
    
### Image:
![Hull](hull_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.hull_example --view
```

### Equivalent OpenSCAD Code:
```js
hull() {
  color(c="red") {
    translate(v=[-10.0, 0.0, 0.0]) {
      sphere(r=5.0);
    }
  }
  color(c="blue") {
    translate(v=[10.0, 0.0, 0.0]) {
      cube(size=[1.0, 1.0, 15.0], center=true);
    }
  }
}

```

## Minkowski
    
### Python Code:
```python
from pythonopenscad import Circle, Minkowski, Square

MODEL = Minkowski()(Square([10, 2]), Circle(r=2))
```
    
### Image:
![Minkowski](minkowski_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_csg.minkowski_example --view
```

### Equivalent OpenSCAD Code:
```js
minkowski() {
  square(size=[10.0, 2.0]);
  circle(r=2.0);
}

```

