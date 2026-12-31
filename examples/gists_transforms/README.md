# Transformations

These gists demonstrate the use of transformations on shapes.

## Translate
    
### Python Code:
```python
from pythonopenscad import Cube, Translate

MODEL = Translate([10, -10, 5])(Cube(size=5, center=True))
```
    
### Image:
![Translate](translate_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.translate_example --view
```

### Equivalent OpenSCAD Code:
```js
translate(v=[10.0, -10.0, 5.0]) {
  cube(size=5.0, center=true);
}

```

## Rotate
    
### Python Code:
```python
from pythonopenscad import Cube, Rotate

MODEL = Rotate([45, 45, 0])(Cube(size=[10, 15, 5]))
```
    
### Image:
![Rotate](rotate_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.rotate_example --view
```

### Equivalent OpenSCAD Code:
```js
rotate(a=[45.0, 45.0, 0.0]) {
  cube(size=[10.0, 15.0, 5.0]);
}

```

## Scale
    
### Python Code:
```python
from pythonopenscad import Scale, Sphere

MODEL = Scale([1.5, 1, 0.5])(Sphere(r=10))
```
    
### Image:
![Scale](scale_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.scale_example --view
```

### Equivalent OpenSCAD Code:
```js
scale(v=[1.5, 1.0, 0.5]) {
  sphere(r=10.0);
}

```

## Resize
    
### Python Code:
```python
from pythonopenscad import Resize, Sphere

MODEL = Resize(newsize=[30, 10, 5])(Sphere(r=5))
```
    
### Image:
![Resize](resize_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.resize_example --view
```

### Equivalent OpenSCAD Code:
```js
resize(newsize=[30.0, 10.0, 5.0]) {
  sphere(r=5.0);
}

```

## Mirror
    
### Python Code:
```python
from pythonopenscad import Color, Cube, Mirror, Translate

MODEL = Mirror([1, 1, 0])(Translate([10, 0, 0])(Color('green')(Cube(size=5)))) \
    + Translate([10, 0, 0])(Color('red')(Cube(size=5))).setMetadataName("not mirrored")
```
    
### Image:
![Mirror](mirror_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.mirror_example --view
```

### Equivalent OpenSCAD Code:
```js
union() {
  mirror(v=[1.0, 1.0, 0.0]) {
    translate(v=[10.0, 0.0, 0.0]) {
      color(c="green") {
        cube(size=5.0);
      }
    }
  }
  // 'not mirrored'
  translate(v=[10.0, 0.0, 0.0]) {
    color(c="red") {
      cube(size=5.0);
    }
  }
}

```

## Color
    
### Python Code:
```python
from pythonopenscad import Color, Sphere

MODEL = Color("green")(Sphere(r=10))
```
    
### Image:
![Color](color_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.color_example --view
```

### Equivalent OpenSCAD Code:
```js
color(c="green") {
  sphere(r=10.0);
}

```

## Multmatrix
    
### Python Code:
```python
from pythonopenscad import Cube, Multmatrix

MODEL = Multmatrix(m=[
    [1, 0.5, 0, 5],
    [0, 1, 0.5, 10],
    [0.5, 0, 1, 0],
    [0, 0, 0, 1]
])(Cube(size=10))
```
    
### Image:
![Multmatrix](multmatrix_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.multmatrix_example --view
```

### Equivalent OpenSCAD Code:
```js
multmatrix(m=[[1.0, 0.5, 0.0, 5.0], [0.0, 1.0, 0.5, 10.0], [0.5, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]) {
  cube(size=10.0);
}

```

## Projection
    
### Python Code:
```python
from pythonopenscad import Cube, Projection, Sphere, Translate

MODEL = Projection(cut=True)(Cube(7) + Translate([0,0,2.5])(Sphere(r=5)))
```
    
### Image:
![Projection](projection_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.projection_example --view
```

### Equivalent OpenSCAD Code:
```js
projection(cut=true) {
  union() {
    cube(size=7.0);
    translate(v=[0.0, 0.0, 2.5]) {
      sphere(r=5.0);
    }
  }
}

```

## Linear_Extrude
    
### Python Code:
```python
from pythonopenscad import Linear_Extrude, Square

MODEL = Linear_Extrude(height=5, center=True, scale=0.5, twist=90)(Square(10))
```
    
### Image:
![Linear_Extrude](linear_extrude_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.linear_extrude_example --view
```

### Equivalent OpenSCAD Code:
```js
linear_extrude(height=5.0, center=true, twist=90.0, scale=0.5) {
  square(size=10.0);
}

```

## Rotate_Extrude
    
### Python Code:
```python
from pythonopenscad import Circle, Rotate_Extrude, Translate

MODEL = Rotate_Extrude(angle=270, _fn=128)(Translate([5,0,0])(Circle(r=2)))
```
    
### Image:
![Rotate_Extrude](rotate_extrude_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.rotate_extrude_example --view
```

### Equivalent OpenSCAD Code:
```js
rotate_extrude(angle=270.0, $fn=128) {
  translate(v=[5.0, 0.0, 0.0]) {
    circle(r=2.0);
  }
}

```

## Offset
    
### Python Code:
```python
from pythonopenscad import Offset, Square

MODEL = Offset(delta=2)(Square(10)) - Square(10)
```
    
### Image:
![Offset](offset_example.png)

### How to run this example in a viewer:
```bash
python -m pythonopenscad.examples.gists_transforms.offset_example --view
```

### Equivalent OpenSCAD Code:
```js
difference() {
  offset(delta=2.0, chamfer=false) {
    square(size=10.0);
  }
  square(size=10.0);
}

```

