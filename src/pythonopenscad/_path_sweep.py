"""Attach analytic side normals to an unchanged Manifold linear extrusion."""

from dataclasses import dataclass
from itertools import product

import manifold3d as m3d
import numpy as np

from ._path_import._geometry import GRID, _EdgeTangents, _grid_point, _reverse_tangents


@dataclass(frozen=True)
class CurveProfile:
    """One normalized contour set with oriented endpoint directions per edge."""

    contours: tuple[np.ndarray, ...]
    edges: tuple[tuple[_EdgeTangents, ...], ...]
    transform: np.ndarray

    def transformed(self, matrix):
        return CurveProfile(self.contours, self.edges, matrix @ self.transform)


def edge_divisions(length, slices):
    """Match the renderer's existing subdivision of long twisted chords."""
    return min(int(length), slices) if length > 1. else 1


def _keys(points):
    return [_grid_point(complex(*point)) for point in points]


def _profile_edges(source):
    """Index directed edges by their quantized endpoints, rejecting collisions."""
    edges = {}
    positions = {}
    for contour, curves in zip(source.contours, source.edges):
        points = contour @ source.transform[:2, :2].T + source.transform[:2, 2]
        keys = _keys(points)
        if len(set(keys)) != len(keys) or any(key in positions for key in keys):
            return None, None
        positions.update(zip(keys, points))
        for first, last, tangents in zip(keys, keys[1:] + keys[:1], curves):
            edges[first, last] = tangents
            edges[last, first] = _reverse_tangents(tangents)
    return edges, positions


_ADJACENT = tuple(product((-1, 0, 1), repeat=2))


def _roundoff(points):
    return np.minimum(.25 / GRID, 2e-8 + 32 * np.spacing(np.maximum(1., np.abs(points))))


def _same_points(points, expected):
    return np.all(np.abs(points - expected) <= _roundoff(points))


def _verified_indices(points, ids, vertices):
    """Match known sweep vertices, accounting only for numerical round-trip error."""
    keys = _keys(points)
    indices = np.array([ids.get(key, -1) for key in keys])
    valid = (indices >= 0) & np.all(np.abs(points - vertices[indices]) <= _roundoff(points), axis=1)
    for i in np.flatnonzero(~valid):
        # Inverse rotation/scaling can put a coordinate just across a grid
        # boundary. Accept a single proof within round-off, even in that case.
        x, y = keys[i]
        matches = [j for dx, dy in _ADJACENT
                   if (j := ids.get((x + dx, y + dy))) is not None
                   and _same_points(points[i], vertices[j])]
        if len(matches) != 1:
            return None
        indices[i] = matches[0]
    return indices


def _sweep_edges(source, polygons, twist, slices):
    edges, positions = _profile_edges(source)
    if edges is None:
        raise ValueError("Ambiguous transformed contour")
    for polygon in polygons:
        keys = _keys(polygon)
        for i, (first, last) in enumerate(zip(keys, keys[1:] + keys[:1])):
            tangents = edges.get((first, last))
            if tangents is None:
                raise ValueError("Extrusion boundary edge has no source directions")
            a, b = polygon[i], polygon[(i + 1) % len(polygon)]
            if not _same_points(np.array((a, b)), np.array((positions[first], positions[last]))):
                raise ValueError("Extrusion boundary endpoints changed")
            count = edge_divisions(np.linalg.norm(b - a) * abs(np.sin(twist)), slices) if slices > 1 else 1
            # Additional twist vertices lie on an existing chord, so
            # interpolate only this edge's directions, never across a join.
            points = [a, *(a + (b - a) * i / count for i in range(1, count)), b]
            unit = np.linspace(*tangents, count + 1)
            for p, q, u, v in zip(points, points[1:], unit, unit[1:]):
                yield p, q, u, v


def _edge_samples(source, polygons, twist, slices):
    """Give each proven boundary vertex an ID and each edge two curve samples."""
    ids = {}
    vertices = []
    edge_ids = {}
    directed = []
    directions = []
    for p, q, u, v in _sweep_edges(source, polygons, twist, slices):
        endpoints = []
        for point, key in zip((p, q), _keys((p, q))):
            index = ids.setdefault(key, len(ids))
            if index == len(vertices):
                x, y = key
                if any((j := ids.get((x + dx, y + dy))) is not None and j != index
                       and np.all(np.abs(point - vertices[j]) <= 2 * _roundoff(point))
                       for dx, dy in _ADJACENT):
                    return None
                vertices.append(point)
            elif not _same_points(point, vertices[index]):
                return None
            endpoints.append(index)
        key = tuple(sorted(endpoints))
        if key in edge_ids or endpoints[0] == endpoints[1]:
            return None
        edge_ids[key] = len(directed)
        directed.append(endpoints)
        directions.append(((u.real, u.imag), (v.real, v.imag)))

    if not directed:
        return None
    directed = np.asarray(directed)
    outgoing, incoming = np.argsort(directed[:, 0]), np.argsort(directed[:, 1])
    vertex_ids = np.arange(len(vertices))
    if (not np.array_equal(directed[outgoing, 0], vertex_ids)
            or not np.array_equal(directed[incoming, 1], vertex_ids)):
        return None

    tangents = np.asarray(directions) @ source.transform[:2, :2].T
    length = np.linalg.norm(tangents, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0.)):
        return None
    tangents /= length
    smooth = np.linalg.norm(tangents[outgoing, 0] - tangents[incoming, 1], axis=1) <= 1e-9
    tangents[incoming[smooth], 1] = tangents[outgoing[smooth], 0]
    return ids, np.asarray(vertices), edge_ids, directed, tangents


def _split_properties(mesh, normals):
    """Build property vertices, retaining one geometric vertex per source index."""
    triangles = mesh.tri_verts
    corners = triangles.ravel().astype(np.int64)
    normals = normals.reshape(-1, 3)
    signature = np.column_stack((corners, normals))
    _, first, inverse = np.unique(signature, axis=0, return_index=True, return_inverse=True)
    source = corners[first]
    _, representatives, geometric = np.unique(source, return_index=True, return_inverse=True)
    representative = representatives[geometric]
    duplicates = np.flatnonzero(representative != np.arange(len(source)))
    data = np.column_stack((mesh.vert_properties[source, :3], normals[first]))
    output = m3d.Mesh64(
        data, inverse.reshape(-1, 3).astype(np.uint64),
        merge_from_vert=duplicates.astype(np.uint64),
        merge_to_vert=representative[duplicates].astype(np.uint64),
        run_index=np.array([0, triangles.size], dtype=np.uint64),
        run_original_id=np.array([m3d.Manifold.reserve_ids(1)], dtype=np.uint32),
        run_flags=np.array([2], dtype=np.uint8),
    )
    return m3d.Manifold(output)


def with_curve_normals(manifold, source, polygons, height, twist, slices, top_scale):
    """Preserve the native sweep or return None if any side cannot be traced."""
    if manifold.is_empty() or min(top_scale) < 1e-8:
        return None
    try:
        samples = _edge_samples(source, polygons, twist, slices)
    except (ArithmeticError, ValueError):
        return None
    if samples is None:
        return None
    ids, vertices, edges, directed, curve_tangents = samples
    mesh = manifold.to_mesh64()
    if len(mesh.merge_from_vert):
        return None
    xyz = mesh.vert_properties[:, :3]
    triangles = mesh.tri_verts
    fraction = xyz[:, 2] / height
    flare = np.asarray(top_scale) - 1.
    scale = 1 + fraction[:, None] * flare
    angular_rate = np.radians(-twist)
    theta = angular_rate * fraction
    cosine, sine = np.cos(theta), np.sin(theta)

    def rotate(xy, c, s):
        x, y = xy[..., 0], xy[..., 1]
        return np.stack((c * x - s * y, s * x + c * y), axis=-1)

    xy = rotate(xyz[:, :2] / scale, cosine, -sine)
    source_ids = _verified_indices(xy, ids, vertices)
    if source_ids is None:
        return None

    z = xyz[triangles, 2]
    side = np.ptp(z, axis=1) != 0.
    if not np.all((z[~side, 0] == 0) | (z[~side, 0] == height)):
        return None
    corners = triangles[side]
    point_ids = source_ids[corners]
    low, high = np.min(point_ids, axis=1), np.max(point_ids, axis=1)
    if np.any(low == high) or not np.all((point_ids == low[:, None]) | (point_ids == high[:, None])):
        return None
    try:
        edge_ids = np.array([edges[a, b] for a, b in zip(low, high)])
    except KeyError:
        return None
    if len(set(edge_ids)) != len(edges):
        return None
    endpoint = (point_ids != directed[edge_ids, 0, None]).astype(np.intp)
    point = vertices[point_ids]
    tangent = curve_tangents[edge_ids[:, None], endpoint]

    # S(t,u) = diag(scale(u)) R(u) curve(t), z = height*u.
    c, s = cosine[corners], sine[corners]
    rotated = rotate(point, c, s)
    drift = angular_rate * np.stack((-rotated[..., 1], rotated[..., 0]), axis=-1)
    tangent_xy = scale[corners] * rotate(tangent, c, s)
    sweep_xy = flare * rotated + scale[corners] * drift
    du = np.concatenate((sweep_xy, np.full((*sweep_xy.shape[:-1], 1), height)), axis=-1)
    dt = np.concatenate((tangent_xy, np.zeros((*tangent_xy.shape[:-1], 1))), axis=-1)
    normals = np.cross(dt, du)
    length = np.linalg.norm(normals, axis=-1, keepdims=True)
    if not np.all(np.isfinite(length) & (length > 0)):
        return None
    normals /= length
    a, b, c = xyz[corners].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    if np.any(np.sum(normals * face[:, None], axis=2) < -1e-10 * np.linalg.norm(face, axis=1)[:, None]):
        return None

    vectors = np.zeros((len(triangles), 3, 3))
    vectors[side] = normals
    vectors[~side, :, 2] = np.where(z[~side, 0, None] == 0., -1., 1.)
    try:
        result = _split_properties(mesh, vectors)
    except m3d.ManifoldError:
        return None
    if result.num_tri() != manifold.num_tri() or result.num_vert() != manifold.num_vert():
        return None
    return result
