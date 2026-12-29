"""Compose regular loft strips and single-vertex ends of a factory sweep."""

import manifold3d as m3d
import numpy as np

from ._analytic_extrude import _mesh_with_normals


def apex_solid(outlines, apexes, placements, pins, *, reverse, wall_normals, fan_normals):
    from pythonopenscad_lofter import loft_rings
    from shapely import Polygon

    first = int(0 in apexes)
    last = len(outlines) - 1 - int(len(outlines) - 1 in apexes)
    regular = slice(first, last + 1)
    local = [np.asarray([[apexes[i].real, apexes[i].imag]]) if i in apexes else outline
             for i, outline in enumerate(outlines)]
    for outline in local[regular]:
        polygon = Polygon(outline)
        if not polygon.is_valid or polygon.area <= 0 or not polygon.exterior.is_ccw:
            raise ValueError("An apex sweep needs simple counterclockwise regular outlines")
    placed = [outline @ placement[:, :2].T + placement[:, 2]
              for outline, placement in zip(local, placements)]
    vertices = np.concatenate(placed)
    starts = np.r_[0, np.cumsum([len(section) for section in placed])]
    faces, normals = [], []

    if first < last:
        def source(pair, edge, corners):
            return wall_normals(tuple(i + first for i in pair), (edge[0] + first, edge[1]),
                                [(i + first, j) for i, j in corners])

        strip = loft_rings(placed[regular], match_rings=local[regular], boundaries=pins[regular],
                           reverse=reverse, corner_normals=source)
        faces.append(strip.faces + starts[first])
        normals.append(strip.corner_normals)

    for end, layer in enumerate((0, len(outlines) - 1)):
        flip = (end == 0) != reverse
        if layer in apexes:
            adjacent = first if end == 0 else last
            size = len(local[adjacent])
            ring = starts[adjacent] + np.arange(size)
            fan = np.column_stack((ring, np.roll(ring, -1), np.full(size, starts[layer])))
            if flip:
                fan = fan[:, ::-1]
            a, b, c = vertices[fan].transpose(1, 0, 2)
            geometric = np.cross(b - a, c - a)
            lengths = np.linalg.norm(geometric, axis=1)
            if not np.all(np.isfinite(lengths) & (lengths > 0)):
                raise ValueError("PathFactory apex fan contains a degenerate triangle")
            geometric /= lengths[:, None]
            directions = []
            for i, face_normal in enumerate(geometric):
                supplied = fan_normals(adjacent, layer, i)
                supplied = supplied[::-1] if flip else supplied
                directions.append([face_normal if normal is None else normal / np.linalg.norm(normal)
                                   for normal in supplied])
            faces.append(fan)
            normals.append(np.asarray(directions))
        else:
            cap = m3d.triangulate([local[layer]]) + starts[layer]
            placement = placements[layer]
            normal = np.cross(placement[:, 0], placement[:, 1])
            normal /= np.linalg.norm(normal)
            faces.append(cap[:, ::-1] if flip else cap)
            normals.append(np.broadcast_to(-normal if flip else normal, (*cap.shape, 3)))

    return _mesh_with_normals(vertices, np.concatenate(faces), np.concatenate(normals))
