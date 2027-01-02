"""Stitch placed rings and keep source normals at triangle corners."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, partial
import math

import numpy as np

from ._path_mesh import _ordered_boundaries, tesselate_between_paths

Vertex = tuple[int, int]
Triangle = tuple[Vertex, Vertex, Vertex]
_MIN_QUALITY = 64 * np.finfo(float).eps
_MISSING = (math.nan,) * 3
NormalSource = Callable[[tuple[int, int], Vertex, Triangle], Sequence | None]


@dataclass(frozen=True)
class LoftMesh:
    vertices: np.ndarray
    faces: np.ndarray
    corner_normals: np.ndarray | None


def _matching_strip(a, start_a, b, start_b):
    """Keep corresponding corners when one outline is a scaled copy of the other."""
    if len(a) != len(b):
        return None
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    shift = np.argmin(np.linalg.norm(b - a[0], axis=1))
    if not np.allclose(a, np.roll(b, -shift, axis=0), rtol=0, atol=1e-8):
        return None
    faces = []
    for i in range(len(a)):
        j = (i + shift) % len(b)
        ai, aj = start_a + i, start_a + (i + 1) % len(a)
        bi, bj = start_b + j, start_b + (j + 1) % len(b)
        faces.extend(((ai, aj, bi), (aj, bj, bi)))
    return faces


def _quad_strip(placed, a, start_a, b, start_b, pairs, reverse, resolve):
    """Batch a strip in which every vertex is pinned, or return None.

    Pinned edges cannot move, so the strip is a row of quads whose diagonals
    are independent. Order and orient the triangles as the general route does.
    """
    n = len(a)
    if not len(pairs) == n == len(b):
        return None
    swapped = start_a > start_b
    if swapped:
        a, start_a, b, start_b = b, start_b, a, start_a
        pairs = sorted((j, i) for i, j in pairs)
    match = np.array(pairs, dtype=np.intp)[:, 1]
    # Each quad joins edge p-q on the first ring to edge r-s on the second.
    p, q, r = np.arange(n), np.roll(np.arange(n), -1), match
    s = np.roll(match, -1)
    # The shorter diagonal in the matching outlines is the starting choice.
    from_q = np.sum((a[q] - b[r])**2, axis=1) <= np.sum((a[p] - b[s])**2, axis=1)
    p, q, r, s = p + start_a, q + start_a, r + start_b, s + start_b
    base = np.column_stack((p, q, np.where(from_q, r, s)))
    fan = np.column_stack((np.where(from_q, q, p), s, r))
    if swapped:
        base = base[:, [1, 0, 2]]
        fan = fan[:, [0, 2, 1]]
    if reverse:
        base, fan = base[:, ::-1], fan[:, ::-1]
    # A fan belongs to the first-ring vertex it touches, before that vertex's edge.
    slots = np.stack((np.roll(fan, 1, axis=0), fan, base), axis=1)
    used = np.column_stack((np.roll(from_q, 1), ~from_q, np.ones(n, dtype=bool)))
    faces = slots[used]
    if resolve is None:
        return faces

    place = np.cumsum(used).reshape(used.shape) - 1
    base_at = place[:, 2]
    fan_at = np.where(from_q, np.roll(place[:, 0], -1), place[:, 1])
    forward = from_q ^ swapped ^ reverse  # The base runs up the diagonal, first ring to second.
    first, second = np.where(forward, base_at, fan_at), np.where(forward, fan_at, base_at)
    u, v = np.where(from_q, q, p), np.where(from_q, r, s)
    other = np.where(from_q, p, q), np.where(from_q, s, r)
    left = np.where(forward, *other)
    right = np.where(forward, *other[::-1])
    normals = np.stack((_corner_array(faces[first], resolve), _corner_array(faces[second], resolve)), axis=1)
    quads = np.flatnonzero(np.isfinite(normals).all(axis=(1, 2, 3)))
    if not len(quads):
        return faces
    normals = normals[quads]
    first, second, u, v, left, right = (x[quads] for x in (first, second, u, v, left, right))
    alternate = np.stack((np.column_stack((left, u, right)), np.column_stack((right, v, left))), axis=1)
    alt_normals = _corner_array(alternate.reshape(-1, 3), resolve).reshape(normals.shape)
    shape = len(quads), 2
    area, directions, quality, valid = _triangle_geometry(
        placed[np.stack((faces[first], faces[second]), axis=1)].reshape(-1, 3, 3))
    _, alt_directions, alt_quality, alt_valid = _triangle_geometry(placed[alternate].reshape(-1, 3, 3))
    area, directions, alt_directions = (x.reshape(*shape, 3) for x in (area, directions, alt_directions))
    quality, valid, alt_quality, alt_valid = (x.reshape(shape) for x in (quality, valid, alt_quality, alt_valid))
    with np.errstate(invalid="ignore"):
        possible = (alt_valid.all(axis=1) & np.isfinite(alt_normals).all(axis=(1, 2, 3))
                    & (np.einsum("ijk,ik->ij", alt_directions, area.sum(axis=1)) > 0).all(axis=1))
        difference = (np.einsum("ijk,ijlk->i", alt_directions, alt_normals)
                      - np.einsum("ijk,ijlk->i", directions, normals)) / 6
        better = np.where(abs(difference) > 1e-12, difference > 0,
                          alt_quality.min(axis=1) > quality.min(axis=1) + 1e-12)
    change = possible & (better | ~valid.all(axis=1))
    faces[first[change]] = alternate[change, 0]
    faces[second[change]] = alternate[change, 1]
    return faces


def _corner_array(faces, resolve):
    return np.array([[vector or _MISSING for vector in resolve(tuple(face))] for face in faces.tolist()])


def _directed_edges(face):
    return zip(face, face[1:] + face[:1])


def _strip_edges(faces, a, b, pins):
    """Index triangles by edge and verify the strip's oriented boundary."""
    edges = {(u, v): i for i, face in enumerate(faces) for u, v in _directed_edges(face)}
    boundary = set(edges).difference((v, u) for u, v in edges)
    if (len(faces) != len(a) + len(b) or len(edges) != 3 * len(faces)
            or boundary != set(_directed_edges(a)) | set(_directed_edges(b))
            or any((u, v) not in edges or (v, u) not in edges for u, v in pins)):
        raise ValueError("Cannot connect adjacent outlines into an orientable strip")
    return edges


def _triangle_geometry(vertices):
    sides = np.roll(vertices, -1, axis=1) - vertices
    area_vectors = np.cross(sides[:, 0], -sides[:, 2])
    areas = np.linalg.norm(area_vectors, axis=1)
    squared_lengths = np.sum(sides**2, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        quality = 2 * np.sqrt(3) * areas / squared_lengths
        directions = area_vectors / areas[:, None]
    valid = np.isfinite(quality) & (quality > _MIN_QUALITY)
    return area_vectors, directions, quality, valid


def _unit(vector):
    # One vector at a time, plain floats are much faster than NumPy calls.
    vector = np.asarray(vector, dtype=float)
    if vector.shape == (3,):
        x, y, z = vector.tolist()
        largest = max(abs(x), abs(y), abs(z))
        if largest > 0 and math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            x, y, z = x / largest, y / largest, z / largest
            length = math.sqrt(x * x + y * y + z * z)
            return x / length, y / length, z / length
    raise ValueError("Corner normals must be finite nonzero 3D vectors")


def _source_normals(face, refs, sizes, layers, source):
    """Resolve one face's source vectors as unit normals, or None per corner."""
    corners = tuple(refs[index] for index in face)
    (layer, start), (_, end) = next(
        (a, b) for a, b in _directed_edges(corners) if a[0] == b[0]
    )
    if (start + 1) % sizes[layer] != end:
        start = end
    vectors = source(layers, (layer, start), corners)
    if vectors is None:
        return None, None, None
    if len(vectors) != 3:
        raise ValueError("Normal source must return three triangle corner entries")
    return tuple(None if vector is None else _unit(vector) for vector in vectors)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _one_triangle(p, q, r):
    """Match _triangle_geometry for one triangle without NumPy's call overhead."""
    a = q[0] - p[0], q[1] - p[1], q[2] - p[2]
    b = r[0] - q[0], r[1] - q[1], r[2] - q[2]
    c = r[0] - p[0], r[1] - p[1], r[2] - p[2]
    vector = a[1] * c[2] - a[2] * c[1], a[2] * c[0] - a[0] * c[2], a[0] * c[1] - a[1] * c[0]
    area = math.sqrt(_dot(vector, vector))
    lengths = _dot(a, a) + _dot(b, b) + _dot(c, c)
    quality = 2 * math.sqrt(3) * area / lengths if lengths else math.nan
    if not (math.isfinite(quality) and quality > _MIN_QUALITY):
        return vector, None, quality
    return vector, (vector[0] / area, vector[1] / area, vector[2] / area), quality


def _prefer_diagonal(points, current, alternate, resolve):
    # Without a source normal at every corner the edge is kept, whatever its shape.
    normals = [resolve(face) for face in current]
    if any(vector is None for face in normals for vector in face):
        return False
    first, second = (_one_triangle(*(points[i] for i in face)) for face in current)
    area = [a + b for a, b in zip(first[0], second[0])]
    changed = [_one_triangle(*(points[i] for i in face)) for face in alternate]
    if any(direction is None or _dot(direction, area) <= 0 for _, direction, _ in changed):
        return False
    alt_normals = [resolve(face) for face in alternate]
    if any(vector is None for face in alt_normals for vector in face):
        return False
    if first[1] is None or second[1] is None:
        return True

    def agreement(triangles, normals):
        return sum(_dot(triangle[1], vector) for triangle, face in zip(triangles, normals)
                   for vector in face) / 6

    difference = agreement(changed, alt_normals) - agreement((first, second), normals)
    if abs(difference) > 1e-12:
        return difference > 0
    return min(t[2] for t in changed) > min(first[2], second[2]) + 1e-12


def _choose_diagonals(points, faces, edges, pins, refs, resolve):
    # Visit each original interior edge once, keeping adjacency current after a flip.
    for u, v in tuple(edges):
        if (u >= v or (u, v) in pins or refs[u][0] == refs[v][0]
                or (u, v) not in edges or (v, u) not in edges):
            continue
        i, j = edges[u, v], edges[v, u]
        current = (faces[i], faces[j])
        a, b = (next(x for x in face if x != u and x != v) for face in current)
        if refs[a][0] == refs[b][0] or (a, b) in edges or (b, a) in edges:
            continue
        alternate = ((a, u, b), (b, v, a))
        if _prefer_diagonal(points, current, alternate, resolve):
            for face in current:
                for edge in _directed_edges(face):
                    del edges[edge]
            for index, face in zip((i, j), alternate):
                faces[index] = face
                edges.update((edge, index) for edge in _directed_edges(face))


def _validate_rings(rings, *, dimensions, label):
    for ring in rings:
        if (ring.ndim != 2 or ring.shape[1] not in dimensions or len(ring) < 3
                or not np.isfinite(ring).all()):
            raise ValueError(f"{label} must contain finite arrays with at least three vertices")
        if np.any(np.all(ring == np.roll(ring, 1, axis=0), axis=1)):
            raise ValueError(f"{label} must omit repeated closing vertices and collapsed edges")


def loft_rings(
    rings: Sequence[np.ndarray],
    *,
    match_rings: Sequence[np.ndarray] | None = None,
    boundaries: Sequence[Mapping] | None = None,
    loop: bool = False,
    reverse: bool = False,
    corner_normals: NormalSource | None = None,
) -> LoftMesh:
    """Build the oriented side triangles between successive placed 3D rings.

    Supply corresponding unplaced outlines through match_rings to control the
    legacy geometry search. Shared boundary keys pin pairs of local vertices.
    A loop joins the final ring back to the first. See README for the normal
    callback's ordered layer, directed edge, and triangle-corner conventions.
    """
    rings = [np.asarray(ring, dtype=float) for ring in rings]
    if len(rings) < (3 if loop else 2):
        raise ValueError("A loft needs at least two rings, or three for a loop")
    _validate_rings(rings, dimensions=(3,), label="Placed rings")
    sizes = [len(ring) for ring in rings]
    outlines = rings if match_rings is None else [np.asarray(ring, dtype=float) for ring in match_rings]
    _validate_rings(outlines, dimensions=(2, 3), label="Matching outlines")
    if [len(ring) for ring in outlines] != sizes or len({ring.shape[1] for ring in outlines}) != 1:
        raise ValueError("Matching outlines must share a dimension and follow the placed vertices")
    if boundaries is not None and len(boundaries) != len(rings):
        raise ValueError("Supply one boundary mapping per ring")
    vertices = np.concatenate(rings)
    points = vertices.tolist() if corner_normals is not None else None
    offsets = np.cumsum([0, *sizes]).tolist()
    refs = [(layer, local) for layer, size in enumerate(sizes) for local in range(size)]
    faces = []
    normals = []
    for i in range(len(rings) if loop else len(rings) - 1):
        j = (i + 1) % len(rings)
        args = outlines[i], offsets[i], outlines[j], offsets[j]
        pairs = []
        if boundaries is not None:
            a, b = boundaries[i], boundaries[j]
            pairs = _ordered_boundaries(((a[key], b[key]) for key in a if key in b), sizes[i], sizes[j])
        resolve = None
        if corner_normals is not None:
            resolve = cache(partial(_source_normals, refs=refs, sizes=sizes, layers=(i, j), source=corner_normals))
        strip = _quad_strip(vertices, *args, pairs, reverse, resolve) if pairs else _matching_strip(*args)
        batched = pairs and strip is not None
        if strip is None:
            try:
                strip = [tuple(map(int, face)) for face in tesselate_between_paths(*args, boundaries=pairs)]
            except AssertionError as error:
                raise ValueError("Cannot connect adjacent profile outlines") from error
        if not batched:
            a = tuple(range(offsets[i], offsets[i + 1]))
            b = tuple(range(offsets[j], offsets[j + 1]))[::-1]
            if reverse:
                strip = [face[::-1] for face in strip]
                a, b = a[::-1], b[::-1]
            pins = {tuple(sorted((offsets[i] + u, offsets[j] + v))) for u, v in pairs}
            edges = _strip_edges(strip, a, b, pins)
            if resolve is not None:
                _choose_diagonals(points, strip, edges, pins, refs, resolve)
        strip = np.asarray(strip, dtype=np.intp)
        _, directions, _, valid = _triangle_geometry(vertices[strip])
        if not valid.all():
            raise ValueError("Degenerate triangle in placed loft strip")
        if corner_normals is not None:
            supplied = _corner_array(strip, resolve)
            normals.append(np.where(np.isfinite(supplied), supplied, directions[:, None]))
        faces.append(strip)
    return LoftMesh(vertices, np.concatenate(faces),
                    np.concatenate(normals) if corner_normals is not None else None)
