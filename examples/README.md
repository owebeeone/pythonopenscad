# PyOpenSCAD Examples

This directory contains example scripts demonstrating how to use various features of the PyOpenSCAD library.

## Realistic parts

Each part combines several features, and records its measurements so that you
can check a change against them. They are installed with the package:

```sh
python -m pythonopenscad.examples.parts.cable_clip
```

| Part | Picture |
| --- | --- |
| [Cable clip: a snap-in clip that screws to a desk or wall](../src/pythonopenscad/examples/parts/cable_clip.py) | <img src="../assets/parts/cable_clip.png" width="160" alt="cable clip"> |
| [Honeycomb wall panel, and a hook that plugs into it](../src/pythonopenscad/examples/parts/honeycomb_panel.py) | <img src="../assets/parts/honeycomb_panel.png" width="160" alt="honeycomb panel"> |
| [Electronics box with a lid that screws on](../src/pythonopenscad/examples/parts/screw_box.py) | <img src="../assets/parts/screw_box.png" width="160" alt="screw box"> |
| [Flat-pack phone stand: two sides and two braces that slot together](../src/pythonopenscad/examples/parts/phone_stand.py) | <img src="../assets/parts/phone_stand.png" width="160" alt="phone stand"> |
| [Gridfinity bin with hinged lids: a stacking storage box with magnetic catches](../src/pythonopenscad/examples/parts/lidded_bin.py) | <img src="../assets/parts/lidded_bin.png" width="160" alt="lidded bin"> |
| [Alarm clock case for an ESP32 board, an amplifier and a 40 mm speaker](../src/pythonopenscad/examples/parts/alarm_case.py) | <img src="../assets/parts/alarm_case.png" width="160" alt="alarm case"> |
| [Wireless doorbell case for an ESP32-CAM board, with a large lit button](../src/pythonopenscad/examples/parts/doorbell_case.py) | <img src="../assets/parts/doorbell_case.png" width="160" alt="doorbell case"> |
| [Push-on bottle cap with a ridged grip](../src/pythonopenscad/examples/parts/bottle_cap.py) | <img src="../assets/parts/bottle_cap.png" width="160" alt="bottle cap"> |
| [Rotating rings: a gyroscope toy that prints already assembled](../src/pythonopenscad/examples/parts/rotating_rings.py) | <img src="../assets/parts/rotating_rings.png" width="160" alt="rotating rings"> |
| [Spiral planter: a twisted, flared pot with a drain hole](../src/pythonopenscad/examples/parts/spiral_planter.py) | <img src="../assets/parts/spiral_planter.png" width="160" alt="spiral planter"> |
| [Pipe elbow: a hollow 90 degree bend with straight ends](../src/pythonopenscad/examples/parts/pipe_elbow.py) | <img src="../assets/parts/pipe_elbow.png" width="160" alt="pipe elbow"> |
| [Pump gasket with exact arcs](../src/pythonopenscad/examples/parts/gasket.py) | <img src="../assets/parts/gasket.png" width="160" alt="gasket"> |
| [Pen grip whose outline changes along its length](../src/pythonopenscad/examples/parts/pen_grip.py) | <img src="../assets/parts/pen_grip.png" width="160" alt="pen grip"> |
| [Teardrop vase covered by a net, with more cells where it is wider](../src/pythonopenscad/examples/parts/net_vase.py) | <img src="../assets/parts/net_vase.png" width="160" alt="net vase"> |
| [Coaster with a logo engraved from an SVG drawing](../src/pythonopenscad/examples/parts/logo_coaster.py) | <img src="../assets/parts/logo_coaster.png" width="160" alt="logo coaster"> |
| [Drill jig made to fit an existing part](../src/pythonopenscad/examples/parts/drill_jig.py) | <img src="../assets/parts/drill_jig.png" width="160" alt="drill jig"> |
| [House number in two colours](../src/pythonopenscad/examples/parts/house_number.py) | <img src="../assets/parts/house_number.png" width="160" alt="house number"> |
| [Screwdriver handle with a hard core and a soft grip](../src/pythonopenscad/examples/parts/screwdriver_handle.py) | <img src="../assets/parts/screwdriver_handle.png" width="160" alt="screwdriver handle"> |
| [Warning sign in three colours with a flush surface](../src/pythonopenscad/examples/parts/warning_sign.py) | <img src="../assets/parts/warning_sign.png" width="160" alt="warning sign"> |
| [Sensor board with labelled components](../src/pythonopenscad/examples/parts/sensor_board.py) | <img src="../assets/parts/sensor_board.png" width="160" alt="sensor board"> |
| [LED strip with repeated, grouped components](../src/pythonopenscad/examples/parts/led_strip.py) | <img src="../assets/parts/led_strip.png" width="160" alt="led strip"> |

## Import gists

Run these scripts from the repository root with Python OpenSCAD installed.
Each creates its own inputs and overwrites its named outputs in the current
directory. Add `--png` to render the preview with a working graphics context.
Omit the flag for geometry export alone.

| Script | What to inspect | Output |
| --- | --- | --- |
| [GLB round trip](gists_imports/glb_roundtrip.py) | Smooth walls and sharp rims | `placed.glb` |
| [3MF assembly](gists_imports/three_mf.py) | Bolt holes through two flanges | `flanges.3mf` |
| [Heightmaps](gists_imports/heightmap.py) | Numeric and PNG samples side by side | `ridges.glb` |

```sh
python examples/gists_imports/glb_roundtrip.py --png
python examples/gists_imports/three_mf.py --png
python examples/gists_imports/heightmap.py --png
```

## Viewer Examples

### Basic Viewer Example

`viewer_example.py` demonstrates how to create and display 3D models using the PyOpenSCAD viewer. It creates several basic shapes and renders them in an interactive 3D viewer.

To run:
```
python viewer_example.py
```

### M3D Renderer Integration Example

`m3d_viewer_example.py` shows how to integrate the viewer with the M3dRenderer class to visualize Manifold3D objects. It demonstrates creating complex shapes using CSG operations and then viewing them in 3D.

To run:
```
python m3d_viewer_example.py
```

## Requirements

The viewer examples require additional dependencies:
- PyOpenGL
- PyOpenGL-accelerate
- PyGLM
- manifold3d (for M3D examples)

Install these dependencies with:
```
pip install PyOpenGL PyOpenGL-accelerate PyGLM manifold3d
```

## Controls

The 3D viewer supports the following controls:
- Left mouse button drag: Rotate camera
- Mouse wheel: Zoom in/out
- R key: Reset view
- ESC key: Close viewer 