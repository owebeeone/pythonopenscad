"""Loft PathFactory sections through the shared SCAD and Manifold sweep route."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from itertools import pairwise, product
import math

import numpy as np

from ._analytic_extrude import _resolve
from ._apex_extrude import apex_solid
from ._extrusion_profile import _DefaultExtent
from ._factory_sampling import _Probe, sweep_samples
from ._profiled_extrude import _Ring, _placements, _source_families, _sweep_normal


def _layer(factory, r):
    from .path import PathFactoryApex, PathFactoryLayer

    layer = factory.layer(r)
    if not isinstance(layer, (PathFactoryLayer, PathFactoryApex)):
        raise TypeError("PathFactory.layer() must return a PathFactoryLayer or PathFactoryApex")
    return layer


def factory_extent(factory, value, rotational):
    start, end = (_layer(factory, r).position for r in (0., 1.))
    if abs(start) > 1e-9 or abs(end) <= 1e-9:
        raise ValueError("PathFactory sweep must start at zero and end at a nonzero extent")
    if rotational:
        if abs(end) > 360. + 1e-9:
            raise ValueError("PathFactory rotation cannot exceed one turn")
        if abs(abs(end) - 360.) <= 1e-9:
            end = math.copysign(360., end)
    if value is not None and not isinstance(value, _DefaultExtent):
        if not math.isclose(value, end, rel_tol=0., abs_tol=1e-9):
            raise ValueError("PathFactory endpoint conflicts with explicit height or angle")
    return end


@dataclass
class _Piece:
    piece: object
    family: object
    parameters: set

    def samples(self):
        from .path import BoundarySample

        return tuple(BoundarySample(self.piece.address(t), self.piece.frame(t))
                     for t in sorted(self.parameters, reverse=self.piece.direction < 0))


@dataclass
class _Section:
    bounds: tuple
    rings: dict
    features: dict
    corners: dict
    family: object
    precision: float


def _find_address(rings, family, address):
    """Resolve an address against retained analytic intervals, including span sides."""
    from .path import JoinAddress, SourceAddress

    if not isinstance(address, (JoinAddress, SourceAddress)):
        raise ValueError(f"Invalid PathFactory address {address!r}")
    try:
        key = family(address)
    except (KeyError, ValueError) as error:
        raise ValueError(f"Unknown PathFactory address {address!r}") from error
    matches = [(name, piece) for name, ring in rings.items() for piece in ring
               if piece.family == key and piece.piece.t_range[0] <= address.t <= piece.piece.t_range[1]]
    if not matches or len({name for name, _ in matches}) != 1:
        raise ValueError(f"PathFactory address must identify one retained ring: {address!r}")
    return matches[0][0], [piece for _, piece in matches]


def _section(sample, selected, corners, tolerance_scale, path_sampling):
    boundary = sample.boundary
    bounds = sample.bounds
    family = _source_families(boundary.path)
    tol = boundary.path.tolerance / tolerance_scale
    rings = {
        i: [_Piece(piece, family(trace[0].address), {point.address.t for point in trace})
            for piece, trace in zip(pieces, traces)]
        for i, (pieces, traces) in enumerate(zip(boundary.rings, boundary.sample(tolerance=tol, **path_sampling)))
    }
    if sample.layer.contours:
        identified = {}
        for name, address in sample.layer.contours.items():
            index, _ = _find_address(rings, family, address)
            if index in identified:
                raise ValueError("PathFactory contour names must identify distinct rings")
            identified[index] = name
        if identified.keys() != rings.keys():
            raise ValueError("PathFactory contour names must identify every retained ring")
    elif len(rings) == 1:
        identified = {0: "outline"}
    else:
        raise ValueError("PathFactory layers with multiple rings require contour names")

    rings = {identified[i]: ring for i, ring in rings.items()}
    def locate(selected, method, kind):
        if not isinstance(selected, Mapping):
            raise TypeError(f"PathFactory {method} must map {kind} names to analytic addresses")
        located = {name: {} for name in rings}
        for name, address in selected.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"PathFactory {kind} names must be nonempty strings")
            key, pieces = _find_address(rings, family, address)
            addresses = set()
            for piece in pieces:
                piece.parameters.add(address.t)
                addresses.add(piece.piece.address(address.t))
            located[key][name] = addresses
        return located

    features = locate(selected, "boundaries", "feature")
    corners = locate(corners, "corners", "corner")
    scale = max(abs(x) for corner in bounds for x in corner)
    precision = max(tol * 1e-6, 64 * math.ulp(scale))
    return _Section(bounds, rings, features, corners, family, precision)


def _align_samples(left, right, original=None):
    """Add the union of samples only over shared retained parameter intervals."""
    right_by_family = {}
    for piece in right:
        right_by_family.setdefault(piece.family, []).append(piece)
    for a in left:
        for b in right_by_family.get(a.family, ()):
            lower = max(a.piece.t_range[0], b.piece.t_range[0])
            upper = min(a.piece.t_range[1], b.piece.t_range[1])
            if lower > upper:
                continue
            source = a.parameters | b.parameters if original is None else original[id(a)] | original[id(b)]
            shared = {t for t in source if lower <= t <= upper}
            shared.update((lower, upper))
            a.parameters.update(shared)
            b.parameters.update(shared)


def _vertices(ring, selected, kind):
    found = {}
    for name, addresses in selected.items():
        vertices = [i for i, incident in enumerate(ring.incident) if incident.keys() & addresses]
        if len(vertices) != 1:
            raise ValueError(f"PathFactory {kind} {name!r} must identify one retained vertex")
        found[name] = vertices[0]
    return found


def _ring_samples(section, key):
    ring = _Ring.from_samples([piece.samples() for piece in section.rings[key]],
                              section.precision, section.family)
    named = _vertices(ring, section.features[key], "feature")
    if len(set(named.values())) != len(named):
        raise ValueError("PathFactory features must select distinct vertices on a ring")
    return ring, named


def _pins(left, right, left_named, right_named):
    """Keep named constraints first and add consistent shared source addresses."""
    sizes = len(left.outline), len(right.outline)
    named = sorted((i, right_named[name]) for name, i in left_named.items()
                   if name in right_named)
    # _Ring also records incident-family pairs for profiled transitions.
    # Factory correspondence requires an exact source or join address.
    candidates = sorted({(i, right.keys[address]) for address, i in left.keys.items()
                         if hasattr(address, "t") and address in right.keys})
    if not named and not candidates:
        return []
    anchor = named[0] if named else candidates[0]

    def relative(pairs):
        return sorted(((i - anchor[0]) % sizes[0], (j - anchor[1]) % sizes[1])
                      for i, j in pairs)

    constraints = [*relative(named or [anchor]), sizes]
    if any(a[1] >= b[1] for a, b in zip(constraints, constraints[1:])):
        raise ValueError("PathFactory features change cyclic order")
    x_limits = [i for i, _ in constraints]
    last = constraints[:-1].copy()
    pins = constraints[:-1].copy()
    for x, y in relative(candidates):
        index = bisect_right(x_limits, x) - 1
        px, py = last[index]
        if px < x and py < y < constraints[index + 1][1]:
            pins.append((x, y))
            last[index] = x, y
    return [((x + anchor[0]) % sizes[0], (y + anchor[1]) % sizes[1]) for x, y in pins]


def _add_missing_corners(regular, ring_data, names, seam):
    """Add a point beside each corner that only an adjacent layer has.

    A corner that begins or ends between two layers would otherwise join to
    the nearest existing vertices, which can be far along the outline.
    """
    corners = {i: {name: _vertices(ring_data[i][name][0], section.corners[name], "corner") for name in names}
               for i, section in regular.items()}
    changed = set()
    for pair in pairwise(regular):
        for (i, j), name in product((pair, pair[::-1]), names):
            if i in seam:
                continue
            ring, named = ring_data[i][name]
            other, other_named = ring_data[j][name]
            shared = sorted((other_named[feature], vertex) for feature, vertex in named.items()
                            if feature in other_named)
            for corner in sorted(corners[j][name].keys() - corners[i][name].keys()):
                if _add_beside(regular[i], ring, other.outline, corners[j][name][corner], shared):
                    changed.add((i, name))
    for i, name in changed:
        ring_data[i][name] = _ring_samples(regular[i], name)


def _add_beside(section, ring, other, vertex, shared):
    size = len(ring.outline)
    starts = np.arange(size)
    if shared:
        # Stay between the features that both layers pin, to keep their order.
        k = bisect_right(shared, (vertex, size))
        begin, end = shared[k - 1][1], shared[k % len(shared)][1]
        starts = (begin + np.arange((end - begin) % size or size)) % size
    a = ring.outline[starts]
    sides = ring.outline[(starts + 1) % size] - a
    fractions = np.clip(np.sum((other[vertex] - a) * sides, axis=1) / np.sum(sides**2, axis=1), 0., 1.)
    nearest = np.argmin(np.linalg.norm(a + fractions[:, None] * sides - other[vertex], axis=1))
    fraction = float(fractions[nearest])
    if not .01 < fraction < .99:
        return False  # an existing vertex already serves
    first, last = (sample.address for sample in ring.edges[int(starts[nearest])])
    t = first.t + fraction * (last.t - first.t)
    for piece in _find_address(section.rings, section.family, replace(first, t=t))[1]:
        piece.parameters.add(t)
    return True


def _check_seam(first, last, first_named, last_named, precision):
    if len(first.outline) != len(last.outline):
        raise ValueError("PathFactory full turn requires matching outlines at the seam")
    distances = np.linalg.norm(last.outline - first.outline[0], axis=1)
    shift = int(np.argmin(distances))
    if not np.allclose(first.outline, np.roll(last.outline, -shift, axis=0), atol=precision, rtol=0):
        raise ValueError("PathFactory full turn requires matching outlines at the seam")
    if first_named != {name: (i - shift) % len(last.outline) for name, i in last_named.items()}:
        raise ValueError("PathFactory full turn requires matching named features at the seam")
    return shift


def _physical_direction(ring):
    xy = ring.outline - ring.outline[0]
    x, y = xy.T
    return np.sign(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def _available_intervals(section):
    available = {}
    for name, pieces in section.rings.items():
        intervals = defaultdict(list)
        for piece in pieces:
            intervals[piece.family].append(piece.piece.t_range)
        available[name] = intervals
    return available


def _edge_midpoint(first, last):
    from .path import SourceAddress

    t = first.t + (last.t - first.t) / 2
    if t == first.t:
        return first
    if t == last.t:
        return last
    if isinstance(first, SourceAddress):
        return SourceAddress(first.segment_id, t)
    return replace(first, t=t)


@dataclass
class FactoryLoft:
    """Sampled and aligned layers, ready to join. With an apex, layers is None."""

    parameters: tuple
    samples: list
    sections: dict
    rings: dict
    layers: list | None
    loop: bool
    reverse: bool
    winding: dict
    seam_shifts: dict
    corner_normals: object
    evaluate: object
    scale: float
    build: object

    def sides(self, name):
        """Join one contour as the solid does: vertices, faces, and the first vertex of each layer."""
        from ._lofter._loft import loft_rings

        outlines = [layer.contours[name] for layer in self.layers]
        placed = [xy @ layer.placement[:, :2].T + layer.placement[:, 2] for xy, layer in zip(outlines, self.layers)]
        mesh = loft_rings(placed, match_rings=outlines, boundaries=[layer.boundaries[name] for layer in self.layers],
                          loop=self.loop, reverse=self.reverse ^ bool(self.winding[name] < 0),
                          corner_normals=partial(self.corner_normals, name))
        return mesh.vertices, mesh.faces, np.cumsum([0, *map(len, outlines)])

    def outlines(self, sample, tolerance):
        """The factory's own outlines for a sample, drawn to a tolerance in final millimetres."""
        drawn = sample.boundary.path.tolerance
        section = _section(sample, {}, {}, self.scale * max(1., drawn / tolerance), {})
        return {name: _ring_samples(section, name)[0] for name in section.rings}

    def corners(self, index, name):
        return _vertices(self.rings[index][name][0], self.sections[index].corners[name], "corner")


def factory_sweep(factory, extent, **options):
    return factory_loft(factory, extent, **options).build()


def factory_loft(factory, extent, *, rotational=False, center=False, twist=None, slices=None,
                 scale=None, fn=None, fa=None, fs=None, path_sampling=None):
    from ._lofter import LoftLayer, loft_solid
    from .path import PathFactoryApex

    twist = 0. if twist is None else twist
    factors = np.broadcast_to(1. if scale is None else scale, (2,))
    if not math.isfinite(twist) or not np.all(np.isfinite(factors) & (factors > 0)):
        raise ValueError("PathFactory extrusion needs finite twist and positive finite scale")

    def evaluate(r):
        layer = _layer(factory, r)
        return layer, None if isinstance(layer, PathFactoryApex) else _resolve(layer.outline)

    def evaluate_sample(r):
        layer, boundary = evaluate(r)
        placement, rotation = _placements(np.array([layer.position]), extent, center, twist, factors, rotational)
        return _Probe(layer, boundary, layer.position, placement[0], rotation[0])

    path_sampling = path_sampling or {}
    parameters, samples = sweep_samples(
        factory, evaluate, extent, rotational=rotational, center=center, twist=twist,
        scale=factors, slices=slices, fn=fn, fa=fa, fs=fs, path_sampling=path_sampling,
    )
    apexes = {i: sample.layer.point for i, sample in enumerate(samples) if sample.boundary is None}
    loop = rotational and abs(extent) == 360.
    regular = {i: _section(sample, factory.boundaries(parameters[i]), factory.corners(parameters[i]),
                           max(1., *factors), path_sampling)
               for i, sample in enumerate(samples) if i not in apexes}
    first_index = next(iter(regular))
    names = regular[first_index].rings.keys()
    if any(section.rings.keys() != names for section in regular.values()):
        raise ValueError("PathFactory contour names change across layers")
    feature_owners = {}
    for section in regular.values():
        for name, features in section.features.items():
            for feature in features:
                if feature_owners.setdefault(feature, name) != name:
                    raise ValueError(f"PathFactory feature {feature!r} changes contour")
    if rotational:
        limits = [corner[0] for section in regular.values() for corner in section.bounds]
        limits.extend(point.real for point in apexes.values())
        if min(limits) <= 0 <= max(limits):
            raise ValueError("PathFactory rotation outlines and apexes must stay strictly on one side of the axis")
        reverse = (extent > 0) == (limits[0] > 0)
    else:
        reverse = extent < 0

    original = {id(piece): frozenset(piece.parameters)
                for section in regular.values() for pieces in section.rings.values() for piece in pieces}
    for lower, upper in pairwise(regular):
        for name in names:
            _align_samples(regular[lower].rings[name], regular[upper].rings[name], original)
    if loop:
        for name in names:
            _align_samples(regular[0].rings[name], regular[len(samples) - 1].rings[name])
    ring_data = {i: {name: _ring_samples(section, name) for name in names}
                 for i, section in regular.items()}
    # Both sides of a full turn's seam must keep the same samples.
    _add_missing_corners(regular, ring_data, names, {0, len(samples) - 1} if loop else ())
    seam_shifts = {}
    if loop:
        for name in names:
            first, first_named = ring_data[0][name]
            last_index = len(samples) - 1
            last, last_named = ring_data[last_index][name]
            seam_shifts[name] = _check_seam(first, last, first_named, last_named,
                                            max(regular[0].precision, regular[last_index].precision))

    placements = [sample.placement for sample in samples]
    rotations = [sample.rotation for sample in samples]
    mesh_indices = list(regular)
    if loop:
        placements[-1], rotations[-1] = placements[0], rotations[0]
        mesh_indices.pop()
    pins = [{name: {} for name in names} for _ in samples]
    connected = [*mesh_indices, mesh_indices[0]] if loop else mesh_indices
    for lower, upper in pairwise(connected):
        for name in names:
            a, a_named = ring_data[lower][name]
            b, b_named = ring_data[upper][name]
            for i, j in _pins(a, b, a_named, b_named):
                key = lower, i
                pins[lower][name][key] = i
                pins[upper][name][key] = j

    winding = {name: _physical_direction(ring) for name, (ring, _) in ring_data[first_index].items()}
    available = {i: _available_intervals(section) for i, section in regular.items()}

    @lru_cache(maxsize=4096)
    def direction(name, layer, address, tangent, position):
        velocity = factory.derivative(parameters[layer], address)
        if velocity is None:
            return None
        velocity = np.asarray(velocity, dtype=float)
        if velocity.shape != (3,) or not np.isfinite(velocity).all():
            raise ValueError("PathFactory derivative must return three finite components or None")
        sign = (-1 if reverse else 1) * winding[name]
        normal = _sweep_normal(tangent, position, placements[layer], rotations[layer],
                               velocity[:2], velocity[2], extent, twist, factors, rotational, sign)
        length = np.linalg.norm(normal)
        return normal if math.isfinite(length) and length > 0 else None

    # Without any derivative, skip the search for matching frames per corner.
    flat = all(factory.derivative(parameters[i], address) is None
               for i, rings in ring_data.items() for ring, _ in rings.values()
               for frames in ring.incident for address in frames)

    def corner_normals(name, pair, edge, corners):
        if flat:
            return None
        if loop and pair[1] == 0:
            # The seam shares positions. Its closing strip uses the r=1
            # addresses and derivatives, which can differ from the r=0 side.
            def terminal(layer, local):
                if layer == 0:
                    return len(samples) - 1, (local + seam_shifts[name]) % len(ring_data[0][name][0].outline)
                return layer, local

            edge = terminal(*edge)
            corners = [terminal(*corner) for corner in corners]
        edge_layer, start = edge
        ring = ring_data[edge_layer][name][0]
        edge_samples = ring.edges[start]
        family = ring.families[edge_samples[0].address]
        normals = []
        for layer, local in corners:
            target = ring_data[layer][name][0]
            if layer == edge_layer:
                sample = edge_samples[int(local != start)]
                address, frame = sample.address, sample.frame
            else:
                candidates = [
                    (address, frame) for address, frame in target.incident[local].items()
                    if target.families[address] == family
                    and any(lo <= address.t <= hi for lo, hi in available[edge_layer][name][family])
                ]
                if not candidates:
                    normals.append(None)
                    continue
                if len(candidates) > 1:
                    # A closed curve starts and ends at one vertex. Use the side the edge is on.
                    middle = (edge_samples[0].address.t + edge_samples[1].address.t) / 2
                    candidates.sort(key=lambda candidate: abs(candidate[0].t - middle))
                address, frame = candidates[0]
            normals.append(direction(name, layer, address, frame.tangent, tuple(target.outline[local])))
        return normals

    loft = FactoryLoft(parameters, samples, regular, ring_data, None, loop, reverse, winding, seam_shifts,
                       corner_normals, evaluate_sample, max(1., *factors), None)
    if apexes:
        name, = names
        outlines = [None if i in apexes else ring_data[i][name][0].outline for i in range(len(samples))]

        def fan_normals(layer, tip, edge):
            ring = ring_data[layer][name][0]
            a, b = ring.edges[edge]
            address = _edge_midpoint(a.address, b.address)
            tangent = factory.apex_tangent(parameters[tip], address)
            if tangent is None:
                tip_normal = None
            else:
                tangent = complex(tangent)
                if not math.isfinite(abs(tangent)) or tangent == 0:
                    raise ValueError("PathFactory apex tangent must be finite and nonzero or None")
                point = apexes[tip]
                tip_normal = direction(name, tip, address, tangent / abs(tangent), (point.real, point.imag))
            return (direction(name, layer, a.address, a.frame.tangent, tuple(ring.outline[edge])),
                    direction(name, layer, b.address, b.frame.tangent,
                              tuple(ring.outline[(edge + 1) % len(ring.outline)])),
                    tip_normal)

        loft.build = partial(apex_solid, outlines, apexes, placements, [pin[name] for pin in pins],
                             reverse=reverse, wall_normals=lambda *args: corner_normals(name, *args),
                             fan_normals=fan_normals)
        return loft

    loft.layers = [LoftLayer({name: ring.outline for name, (ring, _) in ring_data[i].items()},
                             placements[i], pins[i]) for i in mesh_indices]
    loft.build = partial(loft_solid, loft.layers, loop=loop, reverse=reverse, corner_normals=corner_normals)
    return loft
