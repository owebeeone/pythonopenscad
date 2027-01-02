# PythonOpenSCAD

PythonOpenSCAD is a Python library for building solid models and writing STL, 3MF, GLB and
PNG files. **[Read the documentation](https://owebeeone.github.io/pythonopenscad/)** for
guides, examples and the reference.

```sh
pip install pythonopenscad
```

```python
from pythonopenscad import Cube, Cylinder, generate_resources

mount = Cube([50, 24, 5]) + Cube([50, 5, 30]).translate([0, 19, 0])
for x in (10, 40):
    mount -= Cylinder(h=7, r=3, _fn=64).translate([x, 8, -1])
    mount -= Cylinder(h=7, r=2, _fn=64).rotate([-90, 0, 0]).translate([x, 18, 22])

PYTHONOPENSCAD_MODELS = [mount]
generate_resources(mount, stl="mount.stl", three_mf="mount.3mf", glb="mount.glb")
print(mount.measure())
```

![An L-shaped mount with two holes through each face](https://raw.githubusercontent.com/owebeeone/pythonopenscad/master/docs/site/images/mount.png)

The last line checks the part without a viewer:

```text
x 0..50  y 0..24  z 0..30  volume 11842.2 mm^3  pieces 1
```

- **See what it can do** in the
  [AnchorSCAD Browser](https://owebeeone.github.io/anchorscad-browser/), where
  PythonOpenSCAD rendered every model.
- **Start from a working part** with the
  [examples](https://owebeeone.github.io/pythonopenscad/examples/).
- **Using an AI assistant?** Give it
  [llms.txt](https://owebeeone.github.io/pythonopenscad/llms.txt). The same rules are in
  `help(pythonopenscad)`.

You don't need [OpenSCAD](https://openscad.org/). The library uses its names for shapes,
and can also write `.scad` source for you to open there.

## Related projects

[AnchorSCAD](https://github.com/owebeeone/anchorscad) builds on this library to assemble
larger models from parts with named anchors. If your project uses PythonOpenSCAD, open a
pull request to add it here.

## Contributing and license

Pull requests are welcome. Please update the tests to match.

Copyright (C) 2025 Gianni Mariani. Available under the
[GNU Lesser General Public License](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html#SEC1),
version 2.1 or later. Read [why this library exists](https://github.com/owebeeone/pythonopenscad/blob/master/HISTORY.md).
