"""Static triangle geometry from a self-contained glTF 2.0 binary scene."""
import json
from pathlib import Path
import struct

import manifold3d as m3d
import numpy as np
from transforms3d.quaternions import quat2mat

from .glb import _TO_GLTF

_FROM_GLTF = np.linalg.inv(np.reshape(_TO_GLTF, (4, 4)).T)
_TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


def _at(items, index):
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError(f"Invalid GLB resource index {index}")
    return items[index]


def _read(file):
    data = memoryview(Path(file).read_bytes())
    if len(data) < 20 or struct.unpack_from("<4sII", data) != (b"glTF", 2, len(data)):
        raise ValueError("Expected a GLB 2.0 file")
    offset = 12
    chunks = {}
    while offset < len(data):
        size, kind = struct.unpack_from("<I4s", data, offset)
        offset += 8
        if size % 4 or offset + size > len(data) or kind in chunks:
            raise ValueError("Invalid GLB chunk")
        chunks[kind] = data[offset:offset + size]
        offset += size
    doc = json.loads(bytes(chunks[b"JSON"]))
    if doc["asset"]["version"] != "2.0" or doc.get("extensionsRequired"):
        raise ValueError("Expected core glTF 2.0 without required extensions")
    if doc.get("animations") or doc.get("skins"):
        raise ValueError("Animated or skinned GLB scenes are unsupported")
    buffer, = doc["buffers"]
    binary = chunks[b"BIN\x00"]
    length = buffer["byteLength"]
    if "uri" in buffer or not 0 <= len(binary) - length <= 3:
        raise ValueError("Expected a single embedded GLB buffer")
    return doc, binary[:length]


def _array(doc, binary, index, widths, types):
    """Read a typed accessor, including interleaved Blender vertex data."""
    a = _at(doc["accessors"], index)
    width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}.get(a["type"])
    code = a["componentType"]
    if width not in widths or code not in types or "sparse" in a:
        raise ValueError("Unsupported GLB accessor type or sparse data")
    view = _at(doc["bufferViews"], a["bufferView"])
    dtype = np.dtype(_TYPES[code])
    size = width * dtype.itemsize
    stride = view.get("byteStride", size)
    start, length = view.get("byteOffset", 0), view["byteLength"]
    offset, count = a.get("byteOffset", 0), a["count"]
    if (view["buffer"] != 0 or start < 0 or start + length > len(binary)
            or offset < 0 or count <= 0 or stride < size
            or offset + (count - 1) * stride + size > length):
        raise ValueError("GLB accessor exceeds its buffer view")
    result = np.ndarray((count, width), dtype, binary, start + offset, (stride, dtype.itemsize))
    if a.get("normalized"):
        if code not in (5121, 5123) or width == 1:
            raise ValueError("Invalid normalized GLB accessor")
        return result / np.iinfo(dtype).max
    if not np.isfinite(result).all():
        raise ValueError("Non-finite GLB geometry")
    return result


def _matrix(node):
    if "matrix" in node:
        matrix = np.asarray(node["matrix"], dtype=float).reshape(4, 4).T
    else:
        matrix = np.eye(4)
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        matrix[:3, :3] = quat2mat([w, x, y, z]) * node.get("scale", (1, 1, 1))
        matrix[:3, 3] = node.get("translation", (0, 0, 0))
    if (not np.isfinite(matrix).all() or not np.array_equal(matrix[3], [0, 0, 0, 1])
            or np.linalg.det(matrix[:3, :3]) == 0):
        raise ValueError("Invalid or singular GLB node transform")
    return matrix


def _primitive(doc, binary, part):
    if part.get("mode", 4) != 4 or part.get("targets"):
        raise ValueError("GLB import requires static triangles without morph targets")
    attr = part["attributes"]
    xyz = _array(doc, binary, attr["POSITION"], (3,), (5126,)).astype(float)
    indices = (_array(doc, binary, part["indices"], (1,), (5121, 5123, 5125)).ravel()
               if "indices" in part else np.arange(len(xyz)))
    if len(indices) % 3 or indices.max() >= len(xyz):
        raise ValueError("Invalid GLB triangle indices")
    faces = indices.reshape(-1, 3)
    positions = xyz[faces]
    if "NORMAL" in attr:
        normals = _array(doc, binary, attr["NORMAL"], (3,), (5126,)).astype(float)
        if len(normals) != len(xyz):
            raise ValueError("GLB normal count differs from position count")
        normals = normals[faces]
    else:
        # glTF specifies flat shading when the normal attribute is absent.
        a, b, c = positions.transpose(1, 0, 2)
        normals = np.broadcast_to(np.cross(b-a, c-a)[:, None], positions.shape)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    if not lengths.all():
        raise ValueError("Zero GLB normal or degenerate triangle")

    material = _at(doc["materials"], part["material"]) if "material" in part else {}
    pbr = material.get("pbrMetallicRoughness", {})
    if any(key.endswith("Texture") for block in (pbr, material) for key in block):
        raise ValueError("GLB textures are unsupported")
    rgba = np.ones((len(xyz), 4))
    if "COLOR_0" in attr:
        colors = _array(doc, binary, attr["COLOR_0"], (3, 4), (5121, 5123, 5126))
        if len(colors) != len(xyz):
            raise ValueError("GLB colour count differs from position count")
        rgba[:, :colors.shape[1]] = colors
    rgba *= pbr.get("baseColorFactor", [1, 1, 1, 1])
    if material.get("alphaMode") == "MASK":
        raise ValueError("GLB alpha masks are unsupported")
    if material.get("alphaMode", "OPAQUE") == "OPAQUE":
        rgba[:, 3] = 1
    if not np.isfinite(rgba).all() or np.any((rgba < 0) | (rgba > 1)):
        raise ValueError("Invalid GLB base colour")
    rgb = rgba[:, :3]
    rgba[:, :3] = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1/2.4) - .055)
    return np.concatenate((positions, normals / lengths, rgba[faces]), axis=2)


def _solid(doc, binary, mesh):
    # A material boundary can split one closed shell across primitives.
    # Join equal positions for topology only. Distinct normals and colours
    # stay on separate property vertices even where positions coincide.
    corners = np.concatenate([_primitive(doc, binary, p) for p in mesh["primitives"]])
    vertices, faces = np.unique(corners.reshape(-1, 10), axis=0, return_inverse=True)
    _, first, group = np.unique(vertices[:, :3], axis=0, return_index=True, return_inverse=True)
    representative = first[group.ravel()]
    split = np.flatnonzero(representative != np.arange(len(vertices)))
    raw = m3d.Mesh64(
        vertices, faces.reshape(-1, 3).astype(np.uint64),
        merge_from_vert=split.astype(np.uint64),
        merge_to_vert=representative[split].astype(np.uint64),
        run_index=np.array([0, faces.size], dtype=np.uint64),
        run_original_id=np.array([m3d.Manifold.reserve_ids(1)], dtype=np.uint32),
        run_flags=np.array([2], dtype=np.uint8))
    result = m3d.Manifold(raw)
    if result.status() != m3d.Error.NoError or result.is_empty() or result.volume() <= 0:
        raise ValueError("GLB mesh must be a closed, outward-oriented solid")
    return result


def read_glb_solid(file):
    """Place static instances in millimetres with Z up, preserving corner normals."""
    try:
        doc, binary = _read(file)
        scene = _at(doc["scenes"], doc.get("scene", 0))
        meshes, instances = {}, []

        def visit(index, parent, ancestors):
            node = _at(doc["nodes"], index)
            if index in ancestors:
                raise ValueError("Cyclic GLB node hierarchy")
            world = parent @ _matrix(node)
            if "mesh" in node:
                key = node["mesh"]
                mesh = _at(doc["meshes"], key)
                if key not in meshes:
                    meshes[key] = _solid(doc, binary, mesh)
                # Manifold transforms the flagged normal channels by inverse transpose.
                instances.append(meshes[key].transform(world[:3]))
            for child in node.get("children", []):
                visit(child, world, ancestors | {index})

        for root in scene["nodes"]:
            visit(root, _FROM_GLTF, set())
        if not instances:
            raise ValueError("Empty GLB scene")
        solid = m3d.Manifold.batch_boolean(instances, m3d.OpType.Add)
        if solid.status() != m3d.Error.NoError or solid.is_empty():
            raise ValueError("GLB instances did not produce a valid solid")
        return solid
    except (ValueError, TypeError, KeyError, AttributeError, struct.error, m3d.ManifoldError) as error:
        raise ValueError(f"Cannot import GLB {file}: {error}") from error
