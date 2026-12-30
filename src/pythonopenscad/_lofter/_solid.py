"""Build solids from planar loft layers with a fixed containment forest."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import combinations

import manifold3d as m3d
import numpy as np
from numpy.typing import ArrayLike
from shapely import Polygon

from ._loft import Triangle, Vertex, _triangle_geometry, loft_rings

SolidNormalSource = Callable[[Hashable, tuple[int, int], Vertex, Triangle], Sequence | None]
_MANIFOLD_NORMALS = 2


@dataclass(frozen=True)
class LoftLayer:
    """Local contours and a 3×3 affine placement with columns U, V, and origin."""

    contours: Mapping[Hashable, ArrayLike]
    placement: ArrayLike
    boundaries: Mapping[Hashable, Mapping] | None = None


def _read_layer(layer, index):
    placement = np.asarray(layer.placement, dtype=float)
    if (placement.shape != (3, 3) or not np.isfinite(placement).all()
            or np.linalg.matrix_rank(placement[:, :2]) != 2):
        raise ValueError(f"Layer {index} needs a finite 3×3 placement with independent U and V")
    outlines = {}
    polygons = {}
    clockwise = {}
    for key, points in layer.contours.items():
        contour = np.asarray(points, dtype=float)
        if (contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3
                or not np.isfinite(contour).all()
                or np.any(np.all(contour == np.roll(contour, 1, axis=0), axis=1))):
            raise ValueError(f"Contour {key!r} in layer {index} needs at least three distinct XY vertices")
        polygon = Polygon(contour)
        if not polygon.is_valid or not np.isfinite(polygon.area) or polygon.area <= 0:
            raise ValueError(f"Contour {key!r} in layer {index} must be a simple polygon of positive area")
        outlines[key] = contour
        polygons[key] = polygon
        clockwise[key] = not polygon.exterior.is_ccw
    if layer.boundaries is not None and not layer.boundaries.keys() <= outlines.keys():
        raise ValueError(f"Layer {index} has boundary mappings for unknown contours")
    return outlines, placement, _parents(polygons, index), clockwise


def _parents(polygons, index):
    containers = {key: [] for key in polygons}
    for a, b in combinations(polygons, 2):
        p, q = polygons[a], polygons[b]
        if p.disjoint(q):
            continue
        if p.contains_properly(q):
            containers[b].append(a)
        elif q.contains_properly(p):
            containers[a].append(b)
        else:
            raise ValueError(f"Contours {a!r} and {b!r} touch or cross in layer {index}")
    # Parentage is stored as zero or one keys so None is also a usable contour key.
    return {
        key: (min(owners, key=lambda owner: polygons[owner].area),) if owners else ()
        for key, owners in containers.items()
    }


def _cap(outline, offset, clockwise, flip):
    # Manifold triangulation takes a CCW contour and indexes that input order.
    indices = np.arange(len(outline), dtype=np.intp)
    if clockwise:
        indices = indices[::-1]
    triangles = indices[m3d.triangulate([outline[indices]])] + offset
    if flip:
        triangles = triangles[:, ::-1]
    return triangles


def _make_manifold(vertices, faces, normals):
    if normals is None:
        return m3d.Manifold(m3d.Mesh64(vertices, faces.astype(np.uint64)))

    # Match Python OpenSCAD's property-vertex convention. Equal directions on
    # a geometric vertex share one property vertex. Creases keep separate
    # property vertices welded together by Manifold's merge vectors.
    corners = faces.ravel()
    vectors = normals.reshape(-1, 3)
    _, first, inverse = np.unique(
        np.column_stack((corners, vectors)), axis=0, return_index=True, return_inverse=True,
    )
    source = corners[first]
    _, representatives, geometric = np.unique(source, return_index=True, return_inverse=True)
    representative = representatives[geometric]
    duplicates = np.flatnonzero(representative != np.arange(len(source)))
    return m3d.Manifold(m3d.Mesh64(
        np.column_stack((vertices[source], vectors[first])),
        inverse.reshape(-1, 3).astype(np.uint64),
        merge_from_vert=duplicates.astype(np.uint64),
        merge_to_vert=representative[duplicates].astype(np.uint64),
        run_index=np.array([0, faces.size], dtype=np.uint64),
        run_original_id=np.array([m3d.Manifold.reserve_ids(1)], dtype=np.uint32),
        run_flags=np.array([_MANIFOLD_NORMALS], dtype=np.uint8),
    ))


def _contour_solid(key, outlines, placements, boundaries, clockwise, loop, reverse, source):
    placed = [
        outline @ placement[:, :2].T + placement[:, 2]
        for outline, placement in zip(outlines, placements)
    ]
    normals = partial(source, key) if source is not None else None
    try:
        mesh = loft_rings(
            placed, match_rings=outlines, boundaries=boundaries,
            loop=loop, reverse=reverse ^ clockwise, corner_normals=normals,
        )
        faces = mesh.faces
        corner_normals = mesh.corner_normals
        if not loop:
            caps = np.vstack((
                _cap(outlines[0], 0, clockwise, not reverse),
                _cap(outlines[-1], len(mesh.vertices) - len(outlines[-1]), clockwise, reverse),
            ))
            _, directions, _, valid = _triangle_geometry(mesh.vertices[caps])
            if len(caps) != len(outlines[0]) + len(outlines[-1]) - 4 or not valid.all():
                raise ValueError("Cannot triangulate the end caps")
            faces = np.vstack((faces, caps))
            if corner_normals is not None:
                corner_normals = np.concatenate((corner_normals, np.repeat(directions[:, None], 3, axis=1)))
        solid = _make_manifold(mesh.vertices, faces, corner_normals)
        if solid.status() != m3d.Error.NoError:
            raise ValueError(f"Manifold rejected the mesh ({solid.status()})")
        if solid.is_empty() or not solid.volume() > 0:
            raise ValueError("Sweep must enclose positive volume; check the placement and reverse flag")
        return solid
    except (ValueError, m3d.ManifoldError) as error:
        raise ValueError(f"Cannot loft contour {key!r}: {error}") from error


def loft_solid(
    layers: Sequence[LoftLayer],
    *,
    loop: bool = False,
    reverse: bool = False,
    corner_normals: SolidNormalSource | None = None,
) -> m3d.Manifold:
    """Loft each keyed contour and assemble a solid by containment parity.

    The normal callback extends loft_rings' convention with the contour key
    as its first argument. Directions point outward from each operand before
    Boolean assembly, including from contours that become cutters.
    """
    if len(layers) < (3 if loop else 2):
        raise ValueError("A solid loft needs at least two layers, or three for a loop")
    keys = layers[0].contours.keys()
    if not keys:
        raise ValueError("A solid loft needs at least one contour")
    outlines, placements, parents, winding = [], [], None, None
    for index, layer in enumerate(layers):
        if layer.contours.keys() != keys:
            raise ValueError(f"Contour keys change in layer {index}")
        local, placement, layer_parents, layer_winding = _read_layer(layer, index)
        if index == 0:
            parents, winding = layer_parents, layer_winding
        else:
            for key in keys:
                if layer_parents[key] != parents[key]:
                    raise ValueError(f"Contour {key!r} changes parent in layer {index}")
                if layer_winding[key] != winding[key]:
                    raise ValueError(f"Contour {key!r} changes winding in layer {index}")
        outlines.append(local)
        placements.append(placement)

    children = {key: [] for key in keys}
    roots = []
    for key, parent in parents.items():
        if parent:
            children[parent[0]].append(key)
        else:
            roots.append(key)
    solids = {
        key: _contour_solid(
            key, [outline[key] for outline in outlines], placements,
            [layer.boundaries.get(key, {}) if layer.boundaries is not None else {} for layer in layers],
            winding[key], loop, reverse, corner_normals,
        )
        for key in keys
    }
    # Visit even depths only. Each solid is first cut by its immediate holes.
    # An island (two levels down) becomes a separate cut solid before union.
    filled = []
    while roots:
        key = roots.pop()
        holes = children[key]
        cut = m3d.Manifold.batch_boolean([solids[key], *(solids[hole] for hole in holes)], m3d.OpType.Subtract)
        if cut.status() != m3d.Error.NoError or cut.is_empty():
            raise ValueError(f"Boolean subtraction failed for contour {key!r} ({cut.status()})")
        filled.append(cut)
        for hole in holes:
            roots.extend(children[hole])

    result = m3d.Manifold.batch_boolean(filled, m3d.OpType.Add)
    if result.status() != m3d.Error.NoError or result.is_empty():
        raise ValueError(f"Boolean union failed for loft ({result.status()})")
    return result
