"""Adapt unmerged Python OpenSCAD models for AnchorSCAD 3MF."""
import numpy as np

from anchorscad_lib import threemf
from .components import annotations, model_ontology
from .materials import export_regions
from .m3dapi import DEFAULT_RGBA

_DEFAULT_RGB = np.rint(255 * np.asarray(DEFAULT_RGBA[:3])).astype(np.uint8)


def _region(mesh, name, component=None, *, part=None, reference=False):
    # Rejoin vertices split by Manifold for per-face properties.
    ids = np.arange(len(mesh.vert_properties))
    keep = np.ones(len(ids), dtype=bool)
    keep[mesh.merge_from_vert] = False
    ids[keep] = np.arange(keep.sum())
    ids[mesh.merge_from_vert] = ids[mesh.merge_to_vert]
    color = "#B0B0B0"
    corners = None
    if mesh.vert_properties.shape[1] >= 10:
        rgb = np.rint(255 * np.clip(mesh.vert_properties[:, 6:9], 0, 1)).astype(np.uint8)
        uniform = np.all(rgb == rgb[0])
        if uniform:
            color = "#" + rgb[0].tobytes().hex().upper()
        # Capture colours before welding property vertices. References and
        # unnamed regions lack a base material. Leave the renderer's default
        # unbound so plain models still round-trip through the Core schema.
        if not uniform or ((reference or not name) and not np.array_equal(rgb[0], _DEFAULT_RGB)):
            corners = rgb[mesh.tri_verts]
    return threemf.Region(mesh.vert_properties[keep, :3], ids[mesh.tri_verts], name, color,
                          component=component.id if component else None, corner_colors=corners, part=part)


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
        region = _region(solid.to_mesh64(), material, getattr(item, "component", None),
                         part=getattr(item, "part", None), reference=not physical)
        if physical:
            colors.setdefault(material, set()).add(region.color)
        regions.append(region if physical else replace(region, printable=False))

    def consistent_colors():
        for region in regions:
            if region.printable and len(colors[region.material]) > 1:
                # One shared filament may have different display colours.
                corners = region.corner_colors
                if corners is None:
                    rgb = np.frombuffer(bytes.fromhex(region.color[1:]), dtype=np.uint8)
                    corners = np.broadcast_to(rgb, (len(region.triangles), 3, 3))
                region = replace(region, color="#B0B0B0", corner_colors=corners)
            yield region

    consistent = consistent_colors()
    if template is not None:
        return template.write_model(consistent, filename, name=name,
                                    filament_by_material=filament_by_material,
                                    match_colors=match_colors)
    if filament_by_material or match_colors:
        raise ValueError("Filament settings require an OrcaProject template")
    threemf.write_3mf(consistent, filename, name=name, slicer_references=slicer_references,
                      annotations=known)


def import_3mf(renderer, filename):
    """Union every build occurrence, including nonprintable references, as OpenSCAD does."""
    import manifold3d as m3d

    model = threemf.read_model(filename)
    units = {"micron": .001, "millimeter": 1, "centimeter": 10, "inch": 25.4,
             "foot": 304.8, "meter": 1000}
    if model.unit not in units:
        raise ValueError(f"Unknown 3MF unit {model.unit!r}")
    meshes = {}
    instances = []
    for _, obj, placement in threemf.mesh_instances(model):
        if obj.id not in meshes:
            vertices = np.asarray(obj.mesh.vertices.vertices, dtype=float)
            faces = np.asarray(obj.mesh.triangles.triangles)
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                    or faces.ndim != 2 or faces.shape[1] != 3 or not faces.size
                    or faces.min() < 0 or faces.max() >= len(vertices)):
                raise ValueError(f"Invalid 3MF mesh on object {obj.id}")
            try:
                context = renderer._mesh(vertices, faces.astype(np.uint32))
            except m3d.ManifoldError as error:
                raise ValueError(f"Invalid 3MF solid on object {obj.id}") from error
            solid = context.get_solid_manifold()
            if solid.status() != m3d.Error.NoError or solid.is_empty():
                raise ValueError(f"3MF object {obj.id} must form a closed manifold")
            meshes[obj.id] = context
        # Place in document units first so scaling also converts the translation.
        instances.append(meshes[obj.id].transform(placement).scale(units[model.unit]))
    return renderer._union(instances).to_single_solid()
