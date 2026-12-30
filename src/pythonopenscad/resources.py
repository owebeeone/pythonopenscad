"""One evaluation of a model for the requested output resources."""
from pathlib import Path
import sys

import manifold3d as m3d

from .m3dapi import manifold_to_stl
from .components import model_ontology
from .materials import export_regions


def generate_resources(model, *, png=None, stl=None, three_mf=None, glb=None, scad=None,
                     width=800, height=600, axes=True, template=None,
                     filament_by_material=None, match_colors=False, slicer_references=False, session=None,
                     stl_references=()):
    """Write selected outputs and return the paths written, keyed by argument name.

    SCAD alone needs no mesh. STL combines printable solids, 3MF preserves
    material regions, and PNG and GLB include references. Empty or reference-only
    models skip both printable formats and leave their destinations untouched.
    For previews, stl_references names nonprintable regions to append as
    separate shells. STL cannot mark these shells as nonprintable.
    To write related models faster, render them through one ``RenderSession``.
    """
    paths = {key: Path(value) for key, value in
             (("scad", scad), ("stl", stl), ("three_mf", three_mf), ("glb", glb), ("png", png))
             if value is not None}
    if not paths:
        raise ValueError("Specify at least one output path")
    if len({path.resolve() for path in paths.values()}) != len(paths):
        raise ValueError("Each output requires a distinct path")
    if png is not None and (width <= 0 or height <= 0):
        raise ValueError("PNG dimensions must be positive")
    if scad is not None:
        model.write(paths["scad"])
    if paths.keys() == {"scad"}:
        return paths

    regions = list(export_regions(model) if session is None else session.export_regions(model))
    for name, _, solid in regions:
        if solid.status() != m3d.Error.NoError:
            raise ValueError(f"Invalid region {name}: {solid.status()}")
    printable = [solid for _, physical, solid in regions if physical]
    if not printable:
        paths.pop("stl", None)
        paths.pop("three_mf", None)
    if not regions:
        paths.pop("glb", None)
    if "stl" in paths:
        solid = sum(printable[1:], start=printable[0])
        if solid.status() != m3d.Error.NoError or solid.is_empty():
            raise ValueError(f"Cannot generate STL: {solid.status()}")
        if isinstance(stl_references, str):
            stl_references = (stl_references,)
        references = [mesh for name, physical, mesh in regions
                      if not physical and name in stl_references]
        manifold_to_stl(solid, str(paths["stl"]), extra_shells=references)
    if "three_mf" in paths:
        from .threemf import write_3mf_regions
        write_3mf_regions(regions, paths["three_mf"], name=model.getMetadataName() or "Model",
                          template=template, filament_by_material=filament_by_material,
                          match_colors=match_colors, slicer_references=slicer_references,
                          ontology=model_ontology(model))
    if "glb" in paths:
        from .glb import write_glb_regions
        write_glb_regions(regions, paths["glb"], name=model.getMetadataName() or "Model",
                          ontology=model_ontology(model))
    if "png" in paths:
        _write_png(regions, paths["png"], width, height, axes)
    return paths


def _write_png(regions, path, width, height, axes):
    if sys.platform == "win32":
        from .viewer._bitmap import write_png
        return write_png(regions, path, width, height, axes)

    from .viewer.viewer import Model, Viewer

    models = [Model.from_manifold(solid) for _, _, solid in regions]
    viewer = Viewer(models=models, width=width, height=height, hidden=True, show_axes=axes,
                    axes_grad_size_px_min=6, axes_font_size_px=18, axes_grad_tick_size_px=(7, 12, 17))
    try:
        viewer.offscreen_render(str(path))
    finally:
        viewer.close()
