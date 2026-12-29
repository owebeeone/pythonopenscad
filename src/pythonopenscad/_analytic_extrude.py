"""Constant-profile sweeps of resolved analytic boundaries."""

from dataclasses import dataclass, replace
import math

import manifold3d as m3d
import numpy as np

from ._path_sweep import _split_properties
from .modifier import get_fragments_from_fn_fa_fs


_AXIS_CONTACT_ERROR = "Rotational path= profiles must meet the axis along edges"


def is_path_factory(value):
    if value is None:
        return False
    try:
        from pythonopenscad_path import PathFactory
    except ImportError:
        return False
    return isinstance(value, PathFactory)


def path_profile(value):
    try:
        from pythonopenscad_path import OffsetBoundary, Path
    except ImportError as error:
        raise ImportError("path= requires a pythonopenscad-path checkout with the analytic Path API") from error
    if not isinstance(value, (Path, OffsetBoundary)) and not is_path_factory(value):
        raise TypeError("path= requires a pythonopenscad_path.Path or OffsetBoundary, or a PathFactory")
    return value


def _resolve(profile):
    from pythonopenscad_path import Path

    profile = path_profile(profile)
    return profile.offset(0) if isinstance(profile, Path) else profile


def _xy(points):
    return np.stack((points.real, points.imag), axis=-1)


@dataclass(frozen=True)
class _SampledRing:
    points: np.ndarray
    addresses: dict
    tangents: np.ndarray

    @classmethod
    def from_pieces(cls, pieces):
        # The start of each directed edge owns the welded position. Keep the
        # incoming and outgoing frames separately at analytic piece junctions.
        edges = [(a, b) for piece in pieces for a, b in zip(piece, piece[1:])]
        points = np.array([a.frame.position for a, _ in edges], dtype=complex)
        addresses = {a.address: i for i, (a, _) in enumerate(edges)}
        if len(addresses) != len(edges):
            raise ValueError("Analytic extrusion profile has repeated source addresses within a ring")
        tangents = np.array([[a.frame.tangent, b.frame.tangent] for a, b in edges])
        # Avoid numerical splits where two pieces have the same tangent.
        outgoing = tangents[:, 0]
        next_outgoing = np.roll(outgoing, -1)
        smooth = np.abs(tangents[:, 1] - next_outgoing) <= 1e-12
        tangents[smooth, 1] = next_outgoing[smooth]
        return cls(points, addresses, tangents)


def _axis_strip(placed, on_axis, normals, loop, reverse):
    """Stitch a circular strip whose on-axis tracks contract to single vertices."""
    layers, size, _ = placed.shape
    index = np.arange(layers * size).reshape(layers, size)
    index[:, on_axis] = index[0, on_axis]
    faces, directions = [], []
    for layer in range(layers if loop else layers - 1):
        following = (layer + 1) % layers
        for start in range(size):
            end = (start + 1) % size
            corners = index[[layer, layer, following, following], [start, end, start, end]]
            vectors = normals[[layer, layer, following, following], start, [0, 1, 0, 1]]
            for triangle in ([0, 1, 2], [1, 3, 2]):
                face = corners[triangle]
                if len(set(face)) == 3:
                    faces.append(face)
                    directions.append(vectors[triangle])
    faces, directions = np.asarray(faces), np.asarray(directions)
    if reverse:
        return faces[:, ::-1], directions[:, ::-1]
    return faces, directions


def _closed_sweep(rings, placements, wall_normals, *, loop=False, reverse=False, axis=False):
    try:
        from pythonopenscad_lofter import loft_rings
    except ImportError as error:
        raise ImportError("path= requires a local pythonopenscad-lofter checkout with loft_rings") from error

    if not rings:
        raise ValueError("Analytic extrusion needs a nonempty closed profile")

    vertices, faces, normals, cap_indices = [], [], [], []
    offset = 0
    for ring in rings:
        outline = _xy(ring.points)
        placed = outline @ placements[:, :, :2].transpose(0, 2, 1) + placements[:, None, :, 2]
        directions = wall_normals(ring)
        on_axis = (ring.points.real == 0) if axis else np.zeros(len(outline), dtype=bool)
        if on_axis.any():
            if np.any(on_axis & ~np.roll(on_axis, 1) & ~np.roll(on_axis, -1)):
                raise ValueError(_AXIS_CONTACT_ERROR)
            strip_faces, strip_normals = _axis_strip(placed, on_axis, directions, loop, reverse)
        else:
            def normal_source(_layers, edge, corners):
                _, start = edge
                return [directions[layer, start, int(local != start)] for layer, local in corners]

            strip = loft_rings(placed, match_rings=[outline] * len(placed),
                               boundaries=[ring.addresses] * len(placed), loop=loop,
                               reverse=reverse, corner_normals=normal_source)
            strip_faces, strip_normals = strip.faces, strip.corner_normals

        end_indices = np.arange(len(outline)) + (len(placed) - 1) * len(outline)
        end_indices[on_axis] = np.flatnonzero(on_axis)
        cap_indices.append(np.stack((np.arange(len(outline)), end_indices)) + offset)
        vertices.append(placed.reshape(-1, 3))
        faces.append(strip_faces + offset)
        normals.append(strip_normals)
        offset += placed.shape[0] * placed.shape[1]

    if not loop:
        cap = m3d.triangulate([_xy(ring.points) for ring in rings])
        index = np.concatenate(cap_indices, axis=1)
        for end, placement in enumerate(placements[[0, -1]]):
            flip = (end == 0) != reverse
            triangles = index[end, cap[:, ::-1] if flip else cap]
            normal = np.cross(*placement[:, :2].T) * (-1 if flip else 1)
            normal /= np.linalg.norm(normal)
            faces.append(triangles)
            normals.append(np.broadcast_to(normal, (*triangles.shape, 3)))

    return _mesh_with_normals(np.concatenate(vertices), np.concatenate(faces), np.concatenate(normals))


def _mesh_with_normals(vertices, faces, normals):
    used, inverse = np.unique(faces, return_inverse=True)
    mesh = m3d.Mesh64(vertices[used], inverse.reshape(-1, 3).astype(np.uint64))
    try:
        result = _split_properties(mesh, normals)
    except m3d.ManifoldError as error:
        raise ValueError("Manifold rejected the analytic extrusion mesh") from error
    if result.status() != m3d.Error.NoError or result.is_empty() or not result.volume() > 0:
        raise ValueError(f"Analytic extrusion did not produce a closed solid of positive volume ({result.status()})")
    return result


def linear_sweep(profile, height, center, twist, slices, scale, fn, *, path_sampling=None):
    boundary = _resolve(profile)
    twist = 0. if twist is None else twist
    top = np.broadcast_to(1. if scale is None else scale, (2,))
    if not math.isfinite(height) or height <= 0 or not math.isfinite(twist):
        raise ValueError("Linear path= extrusion needs positive finite height and finite twist")
    if not np.all(np.isfinite(top) & (top > 0)):
        raise ValueError("Linear path= extrusion needs two positive finite scale factors")
    if slices is None:
        default = fn if fn is not None and fn > 0 else 16
        slices = max(default, math.ceil(abs(twist) / 90)) if twist else 1
    if slices < 1 or abs(twist) / slices >= 180:
        raise ValueError("Linear path= extrusion needs positive slices and less than 180° twist per slice")

    rings = [_SampledRing.from_pieces(pieces)
             for pieces in boundary.sample(tolerance=boundary.path.tolerance / max(1., *top),
                                           **(path_sampling or {}))]
    u = np.linspace(0., 1., slices + 1)
    rate = math.radians(-twist)
    rotation = np.exp(1j * rate * u)
    taper = top - 1.
    factors = (1. - u[:, None]) + u[:, None] * top
    placements = np.zeros((len(u), 3, 3))
    placements[:, :2, 0] = factors * _xy(rotation)
    placements[:, :2, 1] = factors * _xy(1j * rotation)
    placements[:, 2, 2] = height * (u - (.5 if center else 0.))

    def wall_normals(ring):
        # S(t,u) = diag(scale(u)) R(u) curve(t), z = height*u.
        positions = np.stack((ring.points, np.roll(ring.points, -1)), axis=-1)
        rotated = rotation[:, None, None] * positions
        factors_xy = factors[:, None, None, :]
        dt = factors_xy * _xy(rotation[:, None, None] * ring.tangents)
        du = taper * _xy(rotated) + factors_xy * _xy(1j * rate * rotated)
        return np.stack((height * dt[..., 1], -height * dt[..., 0],
                         dt[..., 0] * du[..., 1] - dt[..., 1] * du[..., 0]), axis=-1)

    return _closed_sweep(rings, placements, wall_normals)


def rotate_sweep(profile, angle, fn, fa, fs, *, path_sampling=None):
    boundary = _resolve(profile)
    if not math.isfinite(angle) or not 0 < abs(angle) <= 360:
        raise ValueError("Rotational path= extrusion needs 0 < abs(angle) <= 360")
    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in (fa, fs)):
        raise ValueError("Rotational path= extrusion needs positive finite $fa and $fs")
    bounds = boundary.bounds()
    if bounds is None:
        raise ValueError("Analytic extrusion needs a nonempty closed profile")
    (min_x, _), (max_x, _) = bounds
    radius = max(abs(min_x), abs(max_x))
    roundoff = 8 * np.spacing(radius)
    if min_x < -roundoff and max_x > roundoff:
        raise ValueError("Rotational path= profile crosses the Y axis")
    positive = abs(max_x) >= abs(min_x)
    on_axis = min(abs(min_x), abs(max_x)) <= roundoff
    samples = boundary.sample(**(path_sampling or {}))
    rings = [_SampledRing.from_pieces(pieces) for pieces in samples]
    if on_axis:
        # Analytic extents can land a few ulps from zero, and the trace can
        # omit an isolated extremum entirely. Weld only roundoff-sized gaps.
        for pieces, traces, ring in zip(boundary.rings, samples, rings):
            for piece, trace in zip(pieces, traces):
                (low, _), (high, _) = replace(boundary, rings=((piece,),)).bounds()
                if min(abs(low), abs(high)) <= roundoff and not any(
                    abs(sample.frame.position.real) <= roundoff for sample in trace
                ):
                    raise ValueError(_AXIS_CONTACT_ERROR)
            ring.points.real[np.abs(ring.points.real) <= roundoff] = 0.
    loop = abs(angle) == 360
    fragments = get_fragments_from_fn_fa_fs(radius, fn, fa, fs)
    slices = math.ceil(fragments * abs(angle) / 360)
    u = np.linspace(0., 1., slices if loop else slices + 1, endpoint=not loop)
    radial = np.exp(1j * np.radians(angle * u))
    placements = np.zeros((len(u), 3, 3))
    placements[:, :2, 0] = _xy(radial)
    placements[:, 2, 1] = 1.

    def wall_normals(ring):
        # S(t,u) = (x(t) cos(theta), x(t) sin(theta), y(t)).
        # S_t × S_u is proportional to (-y' e_r + x' e_z).
        # Orient out of the profile material and take the limit at x=0.
        radial_part = radial[:, None, None] * ring.tangents.imag
        axial_part = np.broadcast_to(-ring.tangents.real, radial_part.shape)
        return np.concatenate((_xy(radial_part), axial_part[..., None]), axis=-1)

    return _closed_sweep(rings, placements, wall_normals, loop=loop,
                         reverse=(angle > 0) == positive, axis=on_axis)


def scad_mesh(solid):
    """Return one position per geometric vertex, retaining the indexed topology."""
    mesh = solid.to_mesh64()
    geometric = np.arange(len(mesh.vert_properties))
    geometric[mesh.merge_from_vert] = mesh.merge_to_vert
    used, indices = np.unique(geometric[mesh.tri_verts], return_inverse=True)
    return mesh.vert_properties[used, :3], indices.reshape(-1, 3)
