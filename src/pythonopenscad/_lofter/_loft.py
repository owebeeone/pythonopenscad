"""Stitch placed rings and keep source normals at triangle corners."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ._path_mesh import _ordered_boundaries, tesselate_between_paths

Vertex = tuple[int, int]
Triangle = tuple[Vertex, Vertex, Vertex]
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
    valid = np.isfinite(quality) & (quality > 64 * np.finfo(float).eps)
    return area_vectors, directions, quality, valid


def _source_normals(faces, refs, sizes, layers, source):
    """Resolve source vectors independently for every face corner."""
    normals = np.full((len(faces), 3, 3), np.nan)
    for row, face in enumerate(faces):
        corners = tuple(refs[index] for index in face)
        (layer, start), (_, end) = next(
            (a, b) for a, b in _directed_edges(corners) if a[0] == b[0]
        )
        if (start + 1) % sizes[layer] != end:
            start = end
        vectors = source(layers, (layer, start), corners)
        if vectors is None:
            continue
        if len(vectors) != 3:
            raise ValueError("Normal source must return three triangle corner entries")
        for column, vector in enumerate(vectors):
            if vector is None:
                continue
            vector = np.asarray(vector, dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all() or not np.any(vector):
                raise ValueError("Corner normals must be finite nonzero 3D vectors")
            scaled = vector / np.max(np.abs(vector))
            normals[row, column] = scaled / np.linalg.norm(scaled)
    return normals


def _prefer_diagonal(vertices, current, alternate, resolve):
    area, directions, quality, valid = _triangle_geometry(vertices[np.asarray(current)])
    _, alt_directions, alt_quality, alt_valid = _triangle_geometry(vertices[np.asarray(alternate)])
    if not alt_valid.all() or np.any(alt_directions @ area.sum(axis=0) <= 0):
        return False
    normals = resolve(current + alternate)
    if not np.isfinite(normals).all():
        return False
    if not valid.all():
        return True
    agreement = np.mean(np.sum(directions[:, None] * normals[:2], axis=-1))
    alt_agreement = np.mean(np.sum(alt_directions[:, None] * normals[2:], axis=-1))
    difference = alt_agreement - agreement
    if abs(difference) > 1e-12:
        return difference > 0
    return alt_quality.min() > quality.min() + 1e-12


def _choose_diagonals(vertices, faces, edges, pins, refs, resolve):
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
        if _prefer_diagonal(vertices, current, alternate, resolve):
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
        strip = None if pairs else _matching_strip(*args)
        if strip is None:
            try:
                strip = [tuple(map(int, face)) for face in tesselate_between_paths(*args, boundaries=pairs)]
            except AssertionError as error:
                raise ValueError("Cannot connect adjacent profile outlines") from error
        a = tuple(range(offsets[i], offsets[i + 1]))
        b = tuple(range(offsets[j], offsets[j + 1]))[::-1]
        if reverse:
            strip = [face[::-1] for face in strip]
            a, b = a[::-1], b[::-1]
        pins = {tuple(sorted((offsets[i] + u, offsets[j] + v))) for u, v in pairs}
        edges = _strip_edges(strip, a, b, pins)

        if corner_normals is not None:
            def resolve(triangles):
                return _source_normals(triangles, refs, sizes, (i, j), corner_normals)

            _choose_diagonals(vertices, strip, edges, pins, refs, resolve)
        _, directions, _, valid = _triangle_geometry(vertices[np.asarray(strip)])
        if not valid.all():
            raise ValueError("Degenerate triangle in placed loft strip")
        if corner_normals is not None:
            supplied = resolve(strip)
            normals.append(np.where(np.isfinite(supplied), supplied, directions[:, None]))
        faces.extend(strip)
    return LoftMesh(vertices, np.asarray(faces, dtype=np.intp),
                    np.concatenate(normals) if corner_normals is not None else None)
