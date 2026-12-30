# PyOpenSCAD Examples

This directory contains example scripts demonstrating how to use various features of the PyOpenSCAD library.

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