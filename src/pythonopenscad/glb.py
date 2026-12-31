"""Write models as GLB, the binary form of glTF 2.0, for viewing.

A GLB file is a short header, a JSON description and the raw mesh data. Each
component is a node that holds its materials. Component ids, labels and data
are in the ``extras`` of its node, and the ontology in those of the scene.
"""
import json
import struct

import numpy as np

from .components import annotations, describe, model_ontology
from .materials import export_regions

FORMAT = "anchorscad.components/1"
_DEFAULT_COLOUR = (0xB0 / 255,) * 3 + (1.0,)
_FLOAT, _UINT32 = 5126, 5125
_VERTICES, _INDICES = 34962, 34963
_MANIFOLD_NORMALS = 1 << 1
# glTF is in metres with +Y up. Models are in millimetres with +Z up.
_TO_GLTF = [.001, 0, 0, 0, 0, 0, -.001, 0, 0, .001, 0, 0, 0, 0, 0, 1]


def write_glb(model, filename):
    """Write a model with its materials, colours, components and ontology."""
    write_glb_regions(export_regions(model), filename, name=model.getMetadataName() or "Model",
                      ontology=model_ontology(model))


def write_glb_regions(rendered, filename, *, name="Model", ontology=None):
    """Write the result of ``export_regions`` without rendering again."""
    rendered = list(rendered)
    if not rendered:
        raise ValueError("No geometry for GLB export")
    known = annotations(rendered, ontology) or {}
    writer = _Writer()
    top, components = [], {}
    for region in rendered:
        material, printable, solid = region
        node = {"name": material or "Unassigned", "mesh": writer.mesh(material, solid.to_mesh64())}
        if not printable:
            node["extras"] = {"printable": False}
        part = getattr(region, "part", None)
        if part is not None:
            node.setdefault("extras", {})["part"] = part
        index = writer.add("nodes", node)
        component = getattr(region, "component", None)
        if component is None:
            top.append(index)
            continue
        if component.id not in components:
            components[component.id] = {
                "name": component.label or component.id, "children": [],
                "extras": {"component": component.id, **describe(component)}}
            top.append(writer.add("nodes", components[component.id]))
        components[component.id]["children"].append(index)
    root = writer.add("nodes", {"name": name, "matrix": _TO_GLTF, "children": top})
    scene = {"name": name, "nodes": [root]}
    if known:
        extras = {"format": FORMAT}
        if "ontology" in known:
            extras["ontology"] = known["ontology"]
        scene["extras"] = {"anchorscad": extras}
    data = writer.finish(scene)
    with open(filename, "wb") as stream:
        stream.write(data)


def _linear(srgb):
    """glTF stores colours as linear light."""
    srgb = np.asarray(srgb, dtype=float)
    return np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


def _unit_vectors(vectors):
    valid = np.isfinite(vectors).all(axis=1) & np.any(vectors != 0, axis=1)
    values = vectors[valid]
    # Scale first so very large or small finite vectors can still be normalized.
    values /= np.max(np.abs(values), axis=1, keepdims=True)
    unit = np.zeros_like(vectors)
    unit[valid] = values / np.linalg.norm(values, axis=1, keepdims=True)
    return unit, valid


def _mesh_normals(mesh, triangles):
    # Only recorded normals are world-frame directions. Unflagged runs can
    # use the first three property channels for unrelated data.
    recorded = np.asarray(mesh.run_flags) & _MANIFOLD_NORMALS
    if mesh.vert_properties.shape[1] < 6 or not recorded.any():
        return None, None
    has_normals = np.repeat(recorded != 0, np.diff(mesh.run_index).astype(np.intp) // 3)
    normals, valid = _unit_vectors(mesh.vert_properties[:, 3:6])
    provided = has_normals[:, None] & valid[triangles]
    return (normals, provided) if provided.any() else (None, None)


class _Writer:
    def __init__(self):
        self.document = {"asset": {"version": "2.0", "generator": "PythonOpenSCAD"}}
        self.chunks = []
        self.size = 0
        self.materials = {}

    def add(self, kind, value):
        items = self.document.setdefault(kind, [])
        items.append(value)
        return len(items) - 1

    def accessor(self, array, component, target, **extra):
        # Every value written is 4 bytes, so each view starts aligned.
        data = array.astype("<f4" if component == _FLOAT else "<u4").tobytes()
        view = self.add("bufferViews", {
            "buffer": 0, "byteOffset": self.size, "byteLength": len(data), "target": target})
        self.chunks.append(data)
        self.size += len(data)
        kind = "SCALAR" if array.ndim == 1 else f"VEC{array.shape[1]}"
        return self.add("accessors", {
            "bufferView": view, "componentType": component, "count": len(array), "type": kind, **extra})

    def material(self, name, colour, translucent):
        key = name, colour, translucent
        if key not in self.materials:
            value = {"name": name or "Unassigned", "pbrMetallicRoughness": {
                "baseColorFactor": list(colour), "metallicFactor": 0.0, "roughnessFactor": 0.6}}
            if translucent:
                value["alphaMode"] = "BLEND"
            self.materials[key] = self.add("materials", value)
        return self.materials[key]

    def mesh(self, name, mesh):
        points, triangles = mesh.vert_properties[:, :3], mesh.tri_verts
        attributes = {}
        colour = _DEFAULT_COLOUR
        varying = None
        if mesh.vert_properties.shape[1] >= 10:
            values = np.clip(mesh.vert_properties[:, 6:10], 0, 1)
            if np.ptp(values, axis=0).max() < 1e-6:
                colour = tuple(values[0].tolist())
            else:
                colour, varying = (1.0,) * 4, values
        normals, provided = _mesh_normals(mesh, triangles)
        if normals is not None:
            if not provided.all():
                # Supply a winding-derived face direction for each missing
                # corner. Those corners must not share a vertex across faces.
                row, column = np.nonzero(~provided)
                faces, inverse = np.unique(row, return_inverse=True)
                vertices = points[triangles[faces]]
                fallback, valid = _unit_vectors(np.cross(vertices[:, 1] - vertices[:, 0],
                                                          vertices[:, 2] - vertices[:, 0]))
                fallback[~valid] = (0., 0., 1.)
                missing = triangles[row, column]
                triangles = triangles.copy()
                triangles[row, column] = np.arange(len(points), len(points) + len(row))
                points = np.concatenate((points, points[missing]))
                normals = np.concatenate((normals, fallback[inverse]))
                if varying is not None:
                    varying = np.concatenate((varying, varying[missing]))
            used, triangles = np.unique(triangles, return_inverse=True)
            points, normals = points[used], normals[used]
            if varying is not None:
                varying = varying[used]

        if varying is None:
            colour = tuple(np.round(_linear(colour[:3]), 6).tolist()) + (round(colour[3], 6),)
            if normals is None:
                # Rejoin vertices that Manifold split only for unused properties.
                joined = np.arange(len(points))
                joined[mesh.merge_from_vert] = joined[mesh.merge_to_vert]
                used, triangles = np.unique(joined[triangles], return_inverse=True)
                points = points[used]
        else:
            attributes["COLOR_0"] = self.accessor(
                np.column_stack((_linear(varying[:, :3]), varying[:, 3])), _FLOAT, _VERTICES)
        # Decide from the encoded alpha. Interpolated opaque colours can
        # differ from 1 in float64 but round to 1 on disk. BLEND disables
        # depth writes in some viewers, letting hidden triangles show through.
        translucent = colour[3] < 1
        if varying is not None:
            alpha = varying[:, 3].astype(np.float32)
            translucent = bool(np.any(alpha[triangles] < 1))
        if normals is not None:
            attributes["NORMAL"] = self.accessor(normals, _FLOAT, _VERTICES)
        points = points.astype(np.float32)
        # Bounds are required, and must be those of the stored values.
        attributes["POSITION"] = self.accessor(points, _FLOAT, _VERTICES,
                                               min=points.min(axis=0).tolist(), max=points.max(axis=0).tolist())
        # With no recorded normals, glTF clients calculate flat normals.
        indices = self.accessor(np.asarray(triangles).ravel(), _UINT32, _INDICES)
        return self.add("meshes", {"primitives": [{
            "attributes": attributes, "indices": indices,
            "material": self.material(name, colour, translucent)}]})

    def finish(self, scene):
        self.document.update(scene=0, scenes=[scene], buffers=[{"byteLength": self.size}])
        text = json.dumps(self.document, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        body = b"".join(self.chunks)
        return b"".join((
            struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(body)),
            struct.pack("<I4s", len(text), b"JSON"), text,
            struct.pack("<I4s", len(body), b"BIN\0"), body))
