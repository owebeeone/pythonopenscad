"""Sampled topology and numeric event detection for analytic paths."""

from dataclasses import dataclass
import math

import numpy as np

from ._analytic import cross
from ._curves import IDENTITY, Line
from ._geometry import _curve_parameters
from ._path import PathTopologyError


@dataclass(frozen=True)
class Edge:
    group: int
    index: int
    count: int
    t0: float
    t1: float
    a: complex
    b: complex

    @property
    def vector(self):
        return self.b - self.a


def edges(group, parameters, points):
    count = len(points) - 1
    return [
        Edge(group, i, count, t0, t1, a, b)
        for i, (t0, t1, a, b) in enumerate(zip(
            parameters, parameters[1:], points, points[1:]
        ))
    ]


def _boxes(record):
    return (min(record.a.real, record.b.real), max(record.a.real, record.b.real),
            min(record.a.imag, record.b.imag), max(record.a.imag, record.b.imag))


def edge_pairs(records, precision):
    """Sweep chord bounds to find pairs that can intersect."""
    bounds = sorted(((*_boxes(edge), i, edge) for i, edge in enumerate(records)))
    active = []
    for x0, x1, y0, y1, _, edge in bounds:
        active = [item for item in active if item[1] + precision >= x0]
        for _, _, other_y0, other_y1, _, other in active:
            if other_y0 <= y1 + precision and y0 <= other_y1 + precision:
                yield edge, other
        active.append((x0, x1, y0, y1, 0, edge))


def _uncertain_pairs(starts, ends, groups, precision):
    """Return chords that may touch, except neighbors that only share a vertex.

    Closed rings are stored one after another in edge order. This is
    edge_pairs in batches, so simple outlines need no work per pair.
    """
    vectors = ends - starts
    lengths = abs(vectors)
    if np.any(lengths <= precision):
        raise PathTopologyError("A topology chord is below positional precision")
    following = np.arange(1, len(starts) + 1)
    last = np.flatnonzero(np.diff(groups, append=-1))
    following[last] = np.r_[0, last[:-1] + 1]
    # Chords that turn at a shared vertex meet only there.
    parallel = abs(cross(vectors, vectors[following])) <= 2e-14 * lengths * lengths[following]

    x0, x1 = np.minimum(starts.real, ends.real), np.maximum(starts.real, ends.real)
    y0, y1 = np.minimum(starts.imag, ends.imag), np.maximum(starts.imag, ends.imag)
    order = np.argsort(x0, kind="stable")
    counts = np.searchsorted(x0[order], x1[order] + precision, side="right") - np.arange(1, len(order) + 1)
    totals = np.cumsum(counts)
    pairs = []
    begin = 0
    while begin < len(order):
        # Bound memory when many chords share the same X range.
        done = totals[begin - 1] if begin else 0
        end = max(begin + 1, int(np.searchsorted(totals, done + 1_000_000, side="right")))
        size = counts[begin:end]
        left = np.repeat(np.arange(begin, end), size)
        right = left + 1 + np.arange(len(left)) - np.repeat(np.cumsum(size) - size, size)
        i, j = order[left], order[right]
        near = (y0[i] <= y1[j] + precision) & (y0[j] <= y1[i] + precision)
        i, j = i[near], j[near]
        turning = (following[i] == j) & ~parallel[i] | (following[j] == i) & ~parallel[j]
        pairs.extend(zip(i[~turning].tolist(), j[~turning].tolist()))
        begin = end
    return pairs


def _chord_fraction(value, length, precision):
    if abs(value) * length <= precision:
        return 0.
    if abs(1 - value) * length <= precision:
        return 1.
    return value


def chord_contact(first, second, precision):
    """Give chord fractions of a point contact, or a string for overlap."""
    r, s = first.vector, second.vector
    lr, ls = abs(r), abs(s)
    if min(lr, ls) <= precision:
        raise PathTopologyError("A topology chord is below positional precision")
    q = second.a - first.a
    divisor = cross(r, s)
    if abs(divisor) <= 2e-14 * lr * ls:
        if abs(cross(q, r)) > precision * lr:
            return None
        start = (q * (r / lr).conjugate()).real / lr
        delta = (s * (r / lr).conjugate()).real / lr
        a = max(0., min(start, start + delta))
        b = min(1., max(start, start + delta))
        if (b - a) * lr > precision:
            return "overlap"
        if (a - b) * lr > precision:
            return None
        u = min(1., max(0., (a + b) / 2))
        v = (((first.a + u*r) - second.a) * (s / ls).conjugate()).real / ls
        return _chord_fraction(u, lr, precision), _chord_fraction(v, ls, precision)

    u = cross(q, s) / divisor
    v = cross(q, r) / divisor
    if -precision/lr <= u <= 1 + precision/lr and -precision/ls <= v <= 1 + precision/ls:
        return _chord_fraction(u, lr, precision), _chord_fraction(v, ls, precision)
    return None


def _winding(point, starts, ends):
    up = (starts.imag <= point.imag) & (ends.imag > point.imag)
    down = (ends.imag <= point.imag) & (starts.imag > point.imag)
    side = cross(ends - starts, point - starts)
    return np.count_nonzero(up & (side > 0)) - np.count_nonzero(down & (side < 0))


class Region:
    def __init__(self, starts, ends, distance_error):
        self.distance_error = distance_error
        self.starts = starts
        self.ends = ends
        self.chords = self.ends - self.starts
        self.lengths = abs(self.chords)
        self.units = self.chords / self.lengths

    def rotated(self, rotation, tolerance):
        starts, ends = rotation.point(self.starts), rotation.point(self.ends)
        precision = _positional_precision(tolerance, float(np.max(abs(starts), initial=0.)))
        if np.any(abs(ends - starts) <= precision):
            raise PathTopologyError("A rotated topology chord is below positional precision")
        return Region(starts, ends, self.distance_error), precision

    def signed_distance(self, point):
        delta = point - self.starts
        along = np.clip((delta * self.units.conjugate()).real, 0., self.lengths)
        distance = float(np.min(abs(delta - along * self.units), initial=np.inf))
        return -distance if _winding(point, self.starts, self.ends) else distance


def _positional_precision(tolerance, scale):
    precision = max(tolerance * 1e-6, 64 * math.ulp(scale))
    if precision > tolerance / 16 or not math.isfinite(scale):
        raise PathTopologyError("Coordinate precision is too low for the requested tolerance")
    return precision


def source_region(path):
    rings = []
    has_curves = False
    for contour in path.contours:
        ring = []
        for segment in contour.segments:
            for span in segment.spans:
                curve = span.curve
                native = curve._native
                if isinstance(curve, Line):
                    ring.append((complex(curve.start), complex(curve.end)))
                    continue
                has_curves |= not isinstance(native, Line)
                # A rigid rotation preserves the native chord-error bound.
                parameters = np.r_[0., _curve_parameters(
                    native, native.start, IDENTITY, path.tolerance / 8
                )]
                if not isinstance(native, Line) and len(parameters) < 5:
                    parameters = np.linspace(0., 1., 5)
                points, _ = curve._sample(parameters, False)
                ring.append(points.tolist())
        rings.append(ring)

    scale = max((max(map(abs, points)) for ring in rings for points in ring), default=0.)
    precision = _positional_precision(path.tolerance, scale)

    polygons = []
    records = []
    signs = []
    for index, ring in enumerate(rings):
        for previous, current in zip(ring[-1:] + ring[:-1], ring):
            if abs(previous[-1] - current[0]) > precision:
                raise PathTopologyError("Source contour spans must form a closed chain")
        points = np.array([p for points in ring for p in points[:-1]] + [ring[0][0]])
        area = np.sum(cross(points[:-1] - points[0], points[1:] - points[0]))
        if len(points) < 4 or abs(area) <= precision**2:
            raise PathTopologyError("Source contour has no resolved enclosed area")
        polygons.append(points)
        signs.append(1 if area > 0 else -1)
        records.append(points)

    uncertain = ()
    if records:
        uncertain = _uncertain_pairs(
            np.concatenate([points[:-1] for points in records]),
            np.concatenate([points[1:] for points in records]),
            np.repeat(np.arange(len(records)), [len(points) - 1 for points in records]), precision)
    if uncertain:
        records = [edge for index, points in enumerate(records)
                   for edge in edges(index, range(len(points)), points.tolist())]
    for first, second in ((records[i], records[j]) for i, j in uncertain):
        contact = chord_contact(first, second, precision)
        if contact is None:
            continue
        if contact != "overlap" and first.group == second.group:
            # Only the common vertex of consecutive edges is permitted.
            difference = (first.index - second.index) % first.count
            if difference == 1 and contact == (0., 1.):
                continue
            if difference == first.count - 1 and contact == (1., 0.):
                continue
        raise PathTopologyError("Source contours must be simple, disjoint or strictly nested")

    orientations = []
    active = []
    for index, (ring, sign) in enumerate(zip(polygons, signs)):
        winding = sum(_winding(ring[0], other[:-1], other[1:])
                      for j, other in enumerate(polygons) if j != index)
        if path.fill_rule == "even_odd":
            outside, inside = winding % 2, (winding + sign) % 2
        else:
            outside, inside = winding != 0, winding + sign != 0
        orientation = sign * (int(inside) - int(outside))
        orientations.append(orientation)
        if orientation:
            active.append(ring if orientation == 1 else ring[::-1])
    distance_error = path.tolerance / 8 if has_curves else 0.
    starts = np.asarray([p for ring in active for p in ring[:-1]], dtype=complex)
    ends = np.asarray([p for ring in active for p in ring[1:]], dtype=complex)
    return Region(starts, ends, distance_error), tuple(orientations), precision


def trace(candidate, t_range, tolerance):
    """Trace a curve using quarter-chord probes over dyadic subdivisions."""
    start, end = t_range
    parameters = np.array([start, end]) if candidate.linear else np.linspace(start, end, 17)
    points = candidate.values(parameters)
    if not np.isfinite(points).all():
        raise PathTopologyError("A boundary curve exceeds positional range")
    if candidate.linear:
        return parameters, points

    def subdivide(a, b, p, q, depth):
        # Batch the probes for all pending intervals at this depth.
        u = a[:, None] + (b - a)[:, None] * np.array([.25, .5, .75])
        values = candidate.values(u)
        chord = q - p
        length = abs(chord)
        unit = np.divide(chord, length, out=np.zeros_like(chord), where=length > 0)
        delta = values - p[:, None]
        along = np.clip((delta * unit[:, None].conjugate()).real, 0., length[:, None])
        error = np.max(abs(delta - along * unit[:, None]), axis=1)
        done = error <= tolerance
        chunks = [(a[done], p[done])]
        if not done.all():
            if depth == 12 or not np.isfinite(values).all():
                raise PathTopologyError("A boundary curve could not be sampled at this tolerance")
            split, middle = u[~done, 1], values[~done, 1]
            if np.any((split == a[~done]) | (split == b[~done])):
                raise PathTopologyError("A source parameter interval is below numeric precision")
            chunks.extend(subdivide(np.r_[a[~done], split], np.r_[split, b[~done]],
                                    np.r_[p[~done], middle], np.r_[middle, q[~done]],
                                    depth + 1))
        return chunks

    chunks = subdivide(parameters[:-1], parameters[1:], points[:-1], points[1:], 0)
    t = np.concatenate([*(chunk[0] for chunk in chunks), parameters[-1:]])
    xy = np.concatenate([*(chunk[1] for chunk in chunks), points[-1:]])
    order = np.argsort(t if start < end else -t)
    return t[order], xy[order]
