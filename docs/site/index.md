---
hide: [navigation, toc]
---
# PythonOpenSCAD

PythonOpenSCAD is a Python library for building solid models and writing STL, 3MF, GLB and
PNG files.

<div class="showcase" markdown>

```python
from pythonopenscad import Cube, Cylinder, generate_resources

mount = Cube([50, 24, 5]) + Cube([50, 5, 30]).translate([0, 19, 0])
for x in (10, 40):
    down = Cylinder(h=7, r=3, _fn=64)
    mount -= down.translate([x, 8, -1])
    through = Cylinder(h=7, r=2, _fn=64).rotate([-90, 0, 0])
    mount -= through.translate([x, 18, 22])

PYTHONOPENSCAD_MODELS = [mount]
generate_resources(mount, stl="mount.stl", png="mount.png")
print(mount.measure())
```

![An L-shaped mount with two holes through each face](images/mount.png){ data-model="models/mount.glb" }

</div>

```text
x 0..50  y 0..24  z 0..30  volume 11842.2 mm^3  pieces 1
```

```sh
pip install pythonopenscad
```

That is everything you need. Models are evaluated by
[Manifold](https://github.com/elalish/manifold), which is installed with the package.

## Where to go next

- **New here?** [Get started](start.md) makes a first part and checks it.
- **Want something to copy?** The [examples](examples/index.md) are 17 complete parts, from
  a cable clip to a three-colour sign, each with its measurements.
- **Looking something up?** The [reference](reference/index.md) lists every shape and setting.
- **Using an AI assistant?** Give it [llms.txt](llms.txt), or
  [everything in one file](llms-full.txt). Every page is also available as Markdown:
  replace the `/` at the end of its address with `.md`.

## See what it can do

The [AnchorSCAD Browser](https://owebeeone.github.io/anchorscad-browser/) shows hundreds
of models that you can turn and inspect. PythonOpenSCAD rendered all of them.

[AnchorSCAD](https://github.com/owebeeone/anchorscad) builds on this library. It places
parts by named anchors, and handles nested holes and overlapping materials. If a model
has several parts that must fit together, start there.

## And OpenSCAD?

The shapes and names come from [OpenSCAD](https://openscad.org/), so its users will feel at
home. You don't need to install it. Models can also be written as `.scad` source, and
you need OpenSCAD only to open those files. See [OpenSCAD](guides/openscad.md).
