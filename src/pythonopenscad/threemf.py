"""Adapt unmerged Python OpenSCAD models for AnchorSCAD 3MF."""
import numpy as np

from anchorscad_lib import threemf
from .components import annotations, model_ontology
from .materials import export_regions


def _region(mesh, name, component=None):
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
    return threemf.Region(mesh.vert_properties[keep, :3], ids[mesh.tri_verts], name, color,
                          component=component.id if component else None)


def write_3mf(model, filename, *, template=None, filament_by_material=None, match_colors=False,
              slicer_references=False):
    """Keep helpers outside the build, or use nonprintable items for Orca/Prusa.

    Each component becomes an object that holds its materials. Orca templates
    need every material at the top level, so they don't store components.
    """
    return write_3mf_regions(export_regions(model), filename, name=model.getMetadataName() or "Model",
                             template=template, filament_by_material=filament_by_material,
                             match_colors=match_colors, slicer_references=slicer_references,
                             ontology=model_ontology(model))


def write_3mf_regions(rendered, filename, *, name="Model", template=None, filament_by_material=None,
                      match_colors=False, slicer_references=False, ontology=None):
    """Write the result of ``export_regions`` without rendering again."""
    from dataclasses import replace

    rendered = list(rendered)
    known = annotations(rendered, ontology)
    regions, colors = [], {}
    for item in rendered:
        material, physical, solid = item
        region = _region(solid.to_mesh64(), material, getattr(item, "component", None))
        if physical:
            colors.setdefault(material, set()).add(region.color)
        regions.append(region if physical else replace(region, printable=False))
    consistent = (replace(r, color="#B0B0B0") if r.printable and len(colors[r.material]) > 1
                  else r for r in regions)
    if template is not None:
        return template.write_model(consistent, filename, name=name,
                                    filament_by_material=filament_by_material,
                                    match_colors=match_colors)
    if filament_by_material or match_colors:
        raise ValueError("Filament settings require an OrcaProject template")
    threemf.write_3mf(consistent, filename, name=name, slicer_references=slicer_references,
                      annotations=known)
