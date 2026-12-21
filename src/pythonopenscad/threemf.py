"""Adapt unmerged Python OpenSCAD models for AnchorSCAD 3MF."""
import numpy as np

from anchorscad_lib import threemf
from .materials import export_regions


def _region(mesh, name):
    # Rejoin vertices split by Manifold for per-face properties.
    ids = np.arange(len(mesh.vert_properties))
    keep = np.ones(len(ids), dtype=bool)
    keep[mesh.merge_from_vert] = False
    ids[keep] = np.arange(keep.sum())
    ids[mesh.merge_from_vert] = ids[mesh.merge_to_vert]
    color = "#B0B0B0"
    if mesh.vert_properties.shape[1] >= 10:
        rgb = np.rint(255 * np.clip(mesh.vert_properties[:, 6:9], 0, 1)).astype(np.uint8)
        if np.all(rgb == rgb[0]):
            color = "#" + rgb[0].tobytes().hex().upper()
    return threemf.Region(mesh.vert_properties[keep, :3], ids[mesh.tri_verts], name, color)


def write_3mf(model, filename, *, template=None, filament_by_material=None, match_colors=False,
              slicer_references=False):
    """Keep helpers outside the build, or use nonprintable items for Orca/Prusa."""
    from dataclasses import replace

    regions, colors = [], {}
    for name, physical, solid in export_regions(model):
        region = _region(solid.to_mesh64(), name)
        if physical:
            colors.setdefault(name, set()).add(region.color)
        regions.append(region if physical else replace(region, printable=False))
    consistent = (replace(r, color="#B0B0B0") if r.printable and len(colors[r.material]) > 1
                  else r for r in regions)
    label = model.getMetadataName() or "Model"
    if template is not None:
        return template.write_model(consistent, filename, name=label,
                                    filament_by_material=filament_by_material,
                                    match_colors=match_colors)
    if filament_by_material or match_colors:
        raise ValueError("Filament settings require an OrcaProject template")
    threemf.write_3mf(consistent, filename, name=label, slicer_references=slicer_references)
