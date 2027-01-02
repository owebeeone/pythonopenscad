"""Sweep a single analytic outline through an open offset profile."""

from dataclasses import dataclass
import math

import manifold3d as m3d
import numpy as np

from ._analytic_extrude import _mesh_with_normals, _resolve, _xy
from ._extrusion_profile import _sample_profile
from .modifier import get_fragments_from_fn_fa_fs


def _source_families(path):
    spans = {segment.id: tuple(span.t_range for span in segment.spans)
             for contour in path.contours for segment in contour.segments}

    def family(address):
        if hasattr(address, "join_id"):
            return address.join_id
        domain = spans[address.segment_id]
        for lo, hi in domain:
            if (lo < address.t < hi or address.t == lo and address.side != "left"
                    or address.t == hi and (address.side == "left"
                                            or address.side is None and hi == domain[-1][1])):
                return address.segment_id, lo, hi
        raise ValueError("Outline sample address lies outside its source span")

    return family


@dataclass
class _Ring:
    outline: np.ndarray
    edges: list
    incident: list
    keys: dict
    families: dict
    radial_bounds: tuple

    @classmethod
    def from_samples(cls, pieces, precision, family, radial_bounds=None):
        pairs = [(a, b) for samples in pieces for a, b in zip(samples, samples[1:])]
        retained = np.array([i for i, (a, b) in enumerate(pairs)
                             if abs(a.frame.position - b.frame.position) > precision])
        if len(retained) < 3:
            raise ValueError("Degenerate outline after profile offset")
        vertices = np.searchsorted(retained, np.arange(len(pairs))) % len(retained)
        edges = [pairs[i] for i in retained]
        incident = [{} for _ in edges]
        for i, (a, b) in enumerate(pairs):
            incident[vertices[i]][a.address] = a.frame
            incident[vertices[(i + 1) % len(pairs)]][b.address] = b.frame
        outline = _xy(np.array([a.frame.position for a, _ in edges]))
        keys = {}
        families = {address: family(address) for frames in incident for address in frames}
        collisions = set()
        for i, frames in enumerate(incident):
            incoming, outgoing = families[edges[i - 1][1].address], families[edges[i][0].address]
            choices = list(frames)
            if incoming != outgoing:
                choices.append((incoming, outgoing))
            for key in choices:
                if key in keys and keys[key] != i:
                    collisions.add(key)
                keys[key] = i
        for key in collisions:
            del keys[key]
        if radial_bounds is None:
            radial_bounds = np.min(outline[:, 0]), np.max(outline[:, 0])
        return cls(outline, edges, incident, keys, families, radial_bounds)

    def frame_for(self, local, sample, other, family):
        frames = self.incident[local]
        if sample.address in frames:
            return frames[sample.address]
        join = getattr(sample.address, "join_id", None)
        if join is not None and join.incoming in frames and join.outgoing in frames:
            return sample.frame
        # A trim can move a named vertex along its source curve. The portion
        # of that movement tangent to the incident edge does not affect its
        # normal. A collapsed arc has several limiting frames at one vertex.
        candidates = [frame for address, frame in frames.items() if self.families[address] == family]
        if len(candidates) == 1:
            return candidates[0]
        if other.address in frames:
            return frames[other.address]
        return None


def _matching_keys(rings, loop):
    """Pin common source samples and junctions only when pairing is unambiguous."""
    matches = [{} for _ in rings]
    for lower in range(len(rings) if loop else len(rings) - 1):
        upper = (lower + 1) % len(rings)
        a, b = rings[lower], rings[upper]
        seen_a, seen_b = set(), set()
        pins = []
        for key, i in a.keys.items():
            j = b.keys.get(key)
            if j is not None and i not in seen_a and j not in seen_b:
                pins.append((i, j))
                seen_a.add(i)
                seen_b.add(j)
        pins.sort()
        if pins:
            origin = pins[0][1]
            order = [(j - origin) % len(b.outline) for _, j in pins]
            if any(v <= u for u, v in zip(order, order[1:])):
                raise ValueError("Profile offset changes the cyclic order of outline features")
        for i, j in pins:
            key = lower, i
            matches[lower][key] = i
            matches[upper][key] = j
    return matches


def _piece_samples(boundary, path_sampling):
    from .path import BoundarySample, Line

    if len(boundary.rings) != 1:
        raise ValueError("Profile offsets require one nonempty simple outline")
    path_fn = path_sampling.get("fn")
    if path_fn is None:
        return boundary.sample(**path_sampling)[0]
    lines = {segment.id for contour in boundary.path.contours for segment in contour.segments
             if all(isinstance(span.curve, Line) for span in segment.spans)}
    return tuple(
        tuple(BoundarySample(piece.address(t), piece.frame(t)) for t in np.linspace(
            *piece.traversal_range, (1 if piece.source_id in lines else path_fn) + 1
        ))
        for piece in boundary.rings[0]
    )


def _smooth_parallel(base, path_sampling, distances):
    """Resolve tangential convex line/circle offsets, including zero-radius arcs."""
    from .path import Arc, BoundarySample, EllipticalArc, Frame, Line

    if len(base.path.contours) != 1:
        return None
    spans = {segment.id: segment.spans[0].curve for segment in base.path.contours[0].segments
             if len(segment.spans) == 1}
    source = base.path.offset(0)
    if len(source.rings) != 1 or len(source.rings[0]) != len(spans):
        return None
    radii = []
    for piece in source.rings[0]:
        curve = spans[piece.source_id]
        if isinstance(curve, Line):
            continue
        if not isinstance(curve, (Arc, EllipticalArc)) or curve.ellipse is None:
            return None
        ellipse = curve.ellipse
        x, y = ellipse.x_axis, ellipse.y_axis
        radius = abs(x)
        determinant = (x.conjugate() * y).imag
        if (not math.isclose(radius, abs(y), rel_tol=1e-12)
                or abs((x.conjugate() * y).real) > 1e-12 * radius**2
                or piece.direction * determinant * ellipse.sweep_angle <= 0):
            return None
        radii.append(radius)
    if not radii:
        return None
    pieces = source.rings[0]
    if any(abs(a.frame(a.traversal_range[1]).tangent - b.frame(b.traversal_range[0]).tangent) > 1e-10
           for a, b in zip(pieces, (*pieces[1:], pieces[0]))):
        return None
    radius = min(radii)
    if min(distances) < -radius - 1e-10 * radius:
        raise ValueError("Profile offset would invert an outline arc")
    if "fn" in path_sampling:
        samples = _piece_samples(source, path_sampling)
    elif path_sampling:
        maximum = max(distances)

        def sample(piece):
            fa, fs = path_sampling.get("fa"), path_sampling.get("fs")
            curve = spans[piece.source_id]
            if fs is not None and not isinstance(curve, Line):
                radius = abs(curve.ellipse.x_axis)
                if radius + maximum <= 0:
                    return piece.sample(fn=1)
                fs *= radius / (radius + maximum)
            return piece.sample(fa=fa, fs=fs)

        # Use the widest layer's angle grid across the sweep, including
        # layers where a source arc contracts to a single corner.
        samples = tuple(sample(piece) for piece in pieces)
    else:
        tolerance = source.path.tolerance / (1 + max(0., max(distances)) / radius)
        samples = source.sample(tolerance=tolerance)[0]

    def parallel(distance):
        return tuple(
            tuple(BoundarySample(sample.address, Frame(sample.frame.position + distance * sample.frame.normal,
                                                       sample.frame.tangent, sample.frame.normal))
                  for sample in piece)
            for piece in samples
        )

    return parallel


def _miter_parallel(source, distances, limit, path_fs):
    from .path import BoundarySample, Frame, Line

    if len(source.path.contours) != 1 or any(
        not isinstance(span.curve, Line)
        for segment in source.path.contours[0].segments for span in segment.spans
    ):
        return None
    pieces = _piece_samples(source, {})
    outgoing = np.array([piece[0].frame.normal for piece in pieces])
    incoming = np.roll(outgoing, 1)
    bisectors = (incoming + outgoing) / (1 + (incoming.conj() * outgoing).real)
    if np.any((incoming.conj() * outgoing).imag < -1e-12):
        return None  # Concave miter contours can change their intersection topology.
    if max(distances) > 0 and np.any(np.abs(bisectors) > limit):
        return None

    def parallel(distance):
        shifted = [piece[0].frame.position + distance * bisector
                   for piece, bisector in zip(pieces, bisectors)]
        following = shifted[1:] + shifted[:1]
        if any(((b - a).conjugate() * piece[0].frame.tangent).real <= 0
               for a, b, piece in zip(shifted, following, pieces)):
            raise ValueError("Miter profile offset collapses an outline edge")
        if path_fs is not None:
            def sample(piece, a, b):
                start, end = piece.traversal_range
                normal = piece.frame(start).normal
                tangent = (b - a) / abs(b - a)
                u = Line(a, b).sample_parameters(fs=path_fs)
                points = a + (b - a) * u
                points[-1] = b
                parameters = np.linspace(start, end, len(u))
                return tuple(BoundarySample(piece.address(t), Frame(point, tangent, normal))
                             for t, point in zip(parameters, points))

            return tuple(sample(piece, a, b) for piece, a, b in zip(source.rings[0], shifted, following))
        return tuple(
            tuple(BoundarySample(sample.address, Frame(point, sample.frame.tangent, sample.frame.normal))
                  for sample, point in zip(piece, (a, b)))
            for a, b, piece in zip(shifted, following, pieces)
        )

    return parallel


def _resolved_rings(base, distances, path_sampling, profile):
    from shapely import Polygon

    if len(base.rings) != 1:
        raise ValueError("Profile offsets require a single outline")
    parallel = _smooth_parallel(base, path_sampling, distances)
    path_fs = None if "fn" in path_sampling else path_sampling.get("fs")
    smooth = parallel is not None
    family = _source_families(base.path)
    if smooth:
        (minimum, _), (maximum, _) = base.path.offset(0).bounds()
    section = None
    if parallel is None and profile.join != "round":
        source = base.path.offset(0)
        if profile.join == "miter":
            parallel = _miter_parallel(source, distances, profile.miter_limit, path_fs)
        if parallel is None:
            outline = _Ring.from_samples(_piece_samples(source, path_sampling), 0., family).outline
            section = m3d.CrossSection([outline])
    rings = {}
    for distance in dict.fromkeys(distances):
        if section is not None:
            join = m3d.JoinType.Miter if profile.join == "miter" else m3d.JoinType.Square
            contours = section.offset(distance, join, profile.miter_limit).to_polygons()
            if len(contours) != 1:
                raise ValueError(f"Profile offset {distance:g} must leave one nonempty simple outline")
            points = contours[0]
            if path_fs is not None:
                from .path import Line

                points = np.concatenate([
                    a + (b - a) * Line(complex(*a), complex(*b)).sample_parameters(fs=path_fs)[:-1, None]
                    for a, b in zip(points, np.roll(points, -1, axis=0))
                ])
            ring = _Ring(points, [], [], {}, {}, (np.min(points[:, 0]), np.max(points[:, 0])))
        else:
            radial_bounds = None
            if parallel is None:
                try:
                    boundary = base if distance == base.distance else base.path.offset(distance)
                    samples = _piece_samples(boundary, path_sampling)
                    (low, _), (high, _) = boundary.bounds()
                    radial_bounds = low, high
                except ValueError as error:
                    raise ValueError(f"Cannot resolve outline at profile offset {distance:g}: {error}") from error
            else:
                samples = parallel(distance)
                if smooth:
                    radial_bounds = minimum - distance, maximum + distance
            size = max(abs(sample.frame.position) for piece in samples for sample in piece)
            ring = _Ring.from_samples(samples, 128 * np.spacing(size), family, radial_bounds)
        polygon = Polygon(ring.outline)
        if not polygon.is_valid or not polygon.exterior.is_ccw or polygon.area <= 0:
            raise ValueError(f"Degenerate or self-intersecting outline at profile offset {distance:g}")
        rings[distance] = ring
    return [rings[distance] for distance in distances]


def _placements(positions, extent, center, twist, scale, rotational):
    fraction = positions / extent
    rotation = np.exp(1j * np.radians(positions if rotational else -twist * fraction))
    placements = np.zeros((len(positions), 3, 3))
    if rotational:
        placements[:, :2, 0] = _xy(rotation)
        placements[:, 2, 1] = 1.
    else:
        factors = (1. - fraction[:, None]) + fraction[:, None] * scale
        if not np.all(np.isfinite(factors) & (factors > 0)):
            raise ValueError("Profiled extrusion needs positive finite scale throughout the sweep")
        placements[:, :2, 0] = factors * _xy(rotation)
        placements[:, :2, 1] = factors * _xy(1j * rotation)
        placements[:, 2, 2] = positions - (extent / 2 if center else 0.)
    return placements, rotation


def _sweep_normal(local_tangent, point, placement, rotation, local_velocity, dp,
                  extent, twist, scale, rotational, sign):
    # Called once per corner, where plain floats are much faster than NumPy calls.
    (ax, bx, _), (ay, by, _), (az, bz, _) = placement.tolist()
    u, v = local_tangent.real, local_tangent.imag
    tx, ty, tz = ax * u + bx * v, ay * u + by * v, az * u + bz * v
    u, v = map(float, local_velocity)
    sx, sy, sz = ax * u + bx * v, ay * u + by * v, az * u + bz * v
    if rotational:
        turn = dp * (math.pi / 180) * point[0] * 1j * rotation
        sx, sy = sx + turn.real, sy + turn.imag
    else:
        local = complex(*point)
        rotated = rotation * local
        spun = local * -1j * math.radians(twist)
        rate = dp / extent
        sx += rate * ((scale[0] - 1.) * rotated.real + ax * spun.real + bx * spun.imag)
        sy += rate * ((scale[1] - 1.) * rotated.imag + ay * spun.real + by * spun.imag)
        sz = dp
    return np.array((sign * (ty * sz - tz * sy), sign * (tz * sx - tx * sz), sign * (tx * sy - ty * sx)), dtype=float)


def _wall_normal(frame, point, placement, rotation, velocity, extent, twist, scale, rotational, sign):
    dd, dp = velocity
    return _sweep_normal(frame.tangent, point, placement, rotation, _xy(frame.normal) * dd, dp,
                         extent, twist, scale, rotational, sign)


def _twisted_strip(placed, pair, boundaries, reverse, source):
    """Alternate quad diagonals where every twisted vertex has a proven track.

    A consistent diagonal biases the volume of a nonplanar strip in the
    direction of twist. Alternating diagonals retains the sampled layers and
    substantially cancels the bias without adding vertices.
    """
    lower, upper = pair
    a, b = boundaries[lower], boundaries[upper]
    tracks = {i: b[key] for key, i in a.items() if key in b}
    size = len(placed[lower])
    if len(tracks) != size or len(placed[upper]) != size:
        return None
    row = np.arange(size)
    following = np.roll(row, -1)
    mapped = np.array([tracks[i] for i in row])
    if not np.array_equal((mapped + 1) % size, np.roll(mapped, -1)):
        return None
    p, q = row, following
    r, s = size + mapped, size + np.roll(mapped, -1)
    if lower % 2:
        faces = np.stack((np.column_stack((p, q, s)), np.column_stack((p, s, r))), axis=1)
    else:
        faces = np.stack((np.column_stack((p, q, r)), np.column_stack((q, s, r))), axis=1)
    faces = faces.reshape(-1, 3)
    if reverse:
        faces = faces[:, ::-1]
    vertices = np.concatenate((placed[lower], placed[upper]))
    xyz = vertices[faces]
    geometric = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    lengths = np.linalg.norm(geometric, axis=1)
    if np.any(lengths == 0):
        return None
    normals = []
    for i, face in enumerate(faces):
        corners = tuple((lower if vertex < size else upper, vertex % size) for vertex in face)
        edge_layer = next(layer for layer, _ in corners if sum(k == layer for k, _ in corners) == 2)
        start = i // 2
        edge = edge_layer, start if edge_layer == lower else mapped[start]
        inferred = source(pair, edge, corners)
        geometric_normal = geometric[i] / lengths[i]
        normals.append([normal / np.linalg.norm(normal) if normal is not None else geometric_normal
                        for normal in inferred])
    return faces, np.asarray(normals)


def _profiled_walls(rings, placed, outlines, loop, reverse, twist, corner_normals):
    from ._lofter import loft_rings

    boundaries = _matching_keys(rings, loop)
    if not twist:
        mesh = loft_rings(placed, match_rings=outlines, boundaries=boundaries,
                          loop=loop, reverse=reverse, corner_normals=corner_normals)
        return mesh.faces, mesh.corner_normals

    faces, normals = [], []
    starts = np.r_[0, np.cumsum([len(outline) for outline in outlines])]
    for lower, upper in zip(range(len(placed) - 1), range(1, len(placed))):
        pair = lower, upper
        strip = _twisted_strip(placed, pair, boundaries, reverse, corner_normals)
        if strip is None:
            def local_normals(_layers, edge, corners):
                layer, start = edge
                return corner_normals(pair, (pair[layer], start),
                                      tuple((pair[k], local) for k, local in corners))

            mesh = loft_rings([placed[lower], placed[upper]],
                              match_rings=[outlines[lower], outlines[upper]],
                              boundaries=[boundaries[lower], boundaries[upper]],
                              reverse=reverse, corner_normals=local_normals)
            strip = mesh.faces, mesh.corner_normals
        strip_faces, strip_normals = strip
        faces.append(strip_faces + starts[lower])
        normals.append(strip_normals)
    return np.concatenate(faces), np.concatenate(normals)


def profiled_sweep(path, profile, extent, *, center=False, twist=None, slices=None, scale=None,
                   rotational=False, fn=None, fa=None, fs=None, profile_fn=None,
                   profile_fa=None, profile_fs=None, path_sampling=None):
    base = _resolve(path)
    twist = 0. if twist is None else twist
    scale = np.broadcast_to(1. if scale is None else scale, (2,))
    if not math.isfinite(twist) or not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError("Profiled extrusion needs finite twist and positive finite scale")
    if slices is not None and slices < 1:
        raise ValueError("Profiled extrusion needs positive slices")
    if rotational:
        if abs(extent) > 360:
            raise ValueError("Rotational extrusion profile cannot exceed one turn")
        if any(value is not None and (not math.isfinite(value) or value <= 0) for value in (fa, fs)):
            raise ValueError("Rotational extrusion needs positive finite $fa and $fs")
        bounds = base.bounds()
        if bounds is None:
            raise ValueError("Profile offsets require a nonempty outline")
        radius = max(abs(point[0]) for point in bounds)
        fragments = get_fragments_from_fn_fa_fs(radius, fn, fa, fs)
        segments = max(4, math.ceil(abs(extent) * fragments / 360))
    else:
        segments = (slices or max(16, math.ceil(abs(twist) / 90))) if twist else 1
    max_step = abs(extent) / segments if rotational or twist else math.inf
    strips = _sample_profile(profile, profile_fn, fn, max_step, fa=profile_fa, fs=profile_fs)
    endpoints = np.array([*(strip.start for strip in strips), strips[-1].end])
    endpoints[0, 1], endpoints[-1, 1] = 0., extent
    loop = rotational and abs(extent) == 360
    if loop and not math.isclose(endpoints[0, 0], endpoints[-1, 0], abs_tol=1e-9, rel_tol=0):
        raise ValueError("A full turn requires matching profile offsets at the seam")
    step = abs(np.diff(endpoints[:, 1]))
    if (rotational and np.any(step >= 180)
            or twist and np.any(step * abs(twist / extent) >= 180)):
        raise ValueError("Each angular or twist step must be less than 180 degrees")
    layers = endpoints[:-1] if loop else endpoints
    rings = _resolved_rings(base, layers[:, 0] + base.distance, path_sampling or {}, profile)
    outlines = [ring.outline for ring in rings]
    if rotational:
        radial = np.asarray([ring.radial_bounds for ring in rings]).ravel()
        if np.min(radial) <= 0 <= np.max(radial):
            raise ValueError("All profiled rotation outlines must stay strictly on one side of the axis")
        reverse = (extent > 0) == (radial[0] > 0)
    else:
        reverse = extent < 0
    placements, rotation = _placements(layers[:, 1], extent, center, twist, scale, rotational)
    placed = [outline @ placement[:, :2].T + placement[:, 2]
              for outline, placement in zip(outlines, placements)]

    current_strip = None
    normal_cache = {}

    def corner_normals(pair, edge, corners):
        nonlocal current_strip
        if not rings[edge[0]].edges:
            return None
        if current_strip != pair:
            normal_cache.clear()
            current_strip = pair
        lower, _ = pair
        layer, start = edge
        edge_samples = rings[layer].edges[start]
        family = rings[layer].families[edge_samples[0].address]
        end = (start + 1) % len(rings[layer].outline)
        strip = strips[lower]
        normals = []
        for layer, local in corners:
            ring = rings[layer]
            if layer == edge[0]:
                frame = edge_samples[int(local == end)].frame
            else:
                frame = ring.frame_for(local, *edge_samples, family)
                if frame is None:
                    frame = ring.frame_for(local, *reversed(edge_samples), family)
            if frame is None:
                normals.append(None)
                continue
            velocity = strip.start_derivative if layer == lower else strip.end_derivative
            key = layer, local, frame
            if key not in normal_cache:
                direction = _wall_normal(frame, ring.outline[local], placements[layer], rotation[layer],
                                         velocity, extent, twist, scale, rotational, -1 if reverse else 1)
                normal_cache[key] = direction if np.any(direction) else None
            normals.append(normal_cache[key])
        return normals

    strip_faces, strip_normals = _profiled_walls(rings, placed, outlines, loop, reverse,
                                                twist, corner_normals)
    vertices = np.concatenate(placed)
    faces = [strip_faces]
    normals = [strip_normals]
    if not loop:
        for end, index in enumerate((0, len(placed) - 1)):
            flip = (end == 0) != reverse
            cap = m3d.triangulate([outlines[index]]) + (len(vertices) - len(outlines[index]) if end else 0)
            if len(cap) != len(outlines[index]) - 2:
                raise ValueError("Could not triangulate the profiled extrusion cap")
            faces.append(cap[:, ::-1] if flip else cap)
            normal = np.cross(*placements[index, :, :2].T) * (-1 if flip else 1)
            normals.append(np.broadcast_to(normal / np.linalg.norm(normal), (*cap.shape, 3)))
    return _mesh_with_normals(vertices, np.concatenate(faces), np.concatenate(normals))
