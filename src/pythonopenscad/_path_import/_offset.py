"""Build and trim exact offset candidates using sampled intersection seeds."""

from dataclasses import dataclass
import math

import numpy as np

from ._analytic import cross, second_derivative
from ._curves import EllipticalArc, Line
from ._path import (
    BoundaryPiece, CurveSpan, Frame, JoinAddress, JoinId, OffsetBoundary,
    PathTopologyError, SourceAddress,
)
from ._topology import chord_contact, edge_pairs, edges, trace


@dataclass(frozen=True)
class Candidate:
    identity: str | JoinId
    span: CurveSpan
    direction: int
    distance: float

    @property
    def linear(self):
        return isinstance(self.span.curve._native, Line)

    @property
    def traversal_range(self):
        return self.span.t_range if self.direction == 1 else self.span.t_range[::-1]

    def address(self, t):
        if isinstance(self.identity, JoinId):
            return JoinAddress(self.identity, t)
        a, b = self.span.t_range
        side = "left" if t == b else "right" if t == a else None
        return SourceAddress(self.identity, t, side)

    def evaluate(self, t, *, derivative=False):
        u = np.asarray(self.span._local(t))
        if not derivative:
            return self._evaluate_local(u)
        offset, velocity, factor = self._evaluate_local(u, derivative=True)
        a, b = self.span.t_range
        return offset, velocity / (b - a), factor

    def _evaluate_local(self, u, *, derivative=False):
        curve = self.span.curve
        point, velocity = curve._sample(u, True)
        speed = abs(velocity)
        tangent = velocity / speed
        normal = -1j * self.direction * tangent
        offset = point + self.distance * normal
        if not derivative:
            return offset, tangent, normal

        acceleration = second_derivative(curve, u, point, velocity)
        curvature = cross(tangent, acceleration) / speed**2
        factor = 1 + self.distance * self.direction * curvature
        return offset, factor * velocity, factor

    def values(self, t):
        return self.evaluate(t)[0]

    def sampling_parameters(self, t_range, *, fa, fs):
        from ._curves import Arc
        from ._sampling import circle_radius, curve_parameters

        curve = self.span.curve
        ellipse = getattr(curve, "ellipse", None)
        radius = circle_radius(curve)
        sweep = None
        if ellipse is not None:
            a, b = self.span.t_range
            sweep = ellipse.sweep_angle * abs(t_range[1] - t_range[0]) / (b - a)
            if radius is not None and self.distance:
                _, velocity, _ = self._evaluate_local(np.asarray(.5), derivative=True)
                radius = float(abs(velocity / ellipse.sweep_angle))

        def evaluate(t):
            point, derivative, _ = self.evaluate(t, derivative=True)
            return point, derivative

        return curve_parameters(
            curve, t_range, evaluate, fa=fa, fs=fs,
            linear=self.linear or (isinstance(curve._native, Arc) and ellipse is None),
            radius=radius, sweep=sweep,
        )

    def extent_points(self, t_range):
        # The derivative of a regular constant-distance offset is collinear
        # with the source derivative. Joins use their own curve with distance 0.
        return self._evaluate_local(self.span._extent_parameters(t_range))[0]

    def frame(self, t):
        curve = self.span.curve
        if isinstance(curve, Line):
            # Plain complex arithmetic avoids NumPy's cost for a single point.
            u = float(self.span._local(t))
            start, end = complex(curve.start), complex(curve.end)
            tangent = end - start
            tangent /= abs(tangent)
            normal = -1j * self.direction * tangent
            point = (1 - u) * start + u * end + self.distance * normal
            return Frame(point, self.direction * tangent, normal)
        point, tangent, normal = self.evaluate(t)
        if self.distance:
            _, _, factor = self.evaluate(t, derivative=True)
            if factor <= 2e-12:
                raise PathTopologyError("Offset frame is singular or reverses at this parameter")
        return Frame(complex(point), self.direction * complex(tangent), complex(normal))

    def piece(self, a, b):
        source = self.identity if isinstance(self.identity, str) else None
        join = self.identity if isinstance(self.identity, JoinId) else None
        return BoundaryPiece(source, join, (a, b), self.direction, self)


def piece_positions(pieces, parameters):
    """Return the points of each piece at its own parameters, in one flat array.

    Straight pieces are evaluated together, so outlines of many short lines
    don't pay for a NumPy call per line.
    """
    counts = [len(values) for values in parameters]
    t = np.array([value for values in parameters for value in values], dtype=float)
    points = np.empty(len(t), dtype=complex)
    straight = np.zeros(len(t), dtype=bool)
    lines, line_counts = [], []
    stop = 0
    for piece, count in zip(pieces, counts):
        first, stop = stop, stop + count
        candidate = piece._candidate
        curve = candidate.span.curve
        if isinstance(curve, Line):
            straight[first:stop] = True
            lines.append((curve.start, curve.end, *candidate.span.t_range,
                          candidate.distance * candidate.direction))
            line_counts.append(count)
            continue
        points[first:stop] = candidate.evaluate(t[first:stop])[0]
        if candidate.distance:
            _, _, factor = candidate.evaluate(t[first:stop], derivative=True)
            if np.any(factor <= 2e-12):
                raise PathTopologyError("Offset frame is singular or reverses at this parameter")
    if lines:
        start, end, a, b, shift = np.repeat(np.array(lines, dtype=complex), line_counts, axis=0).T
        a, b = a.real, b.real
        u = (t[straight] - a) / (b - a)
        values = (1 - u) * start + u * end
        if shift.any():
            vector = end - start
            values += shift.real * (-1j * vector / abs(vector))
        points[straight] = values
    return points


def _candidates(path, distance):
    rings = []
    for contour, direction in zip(path.contours, path._orientations):
        if not direction:
            continue
        sources = [Candidate(segment.id, span, direction, distance)
                   for segment in contour.segments for span in segment.spans]
        if direction == -1:
            sources.reverse()
        ring = []
        for first, second in zip(sources, sources[1:] + sources[:1]):
            ring.append(first)
            if not distance:
                continue
            end, start = first.traversal_range[1], second.traversal_range[0]
            incoming = first.span._frame(end, direction)
            outgoing = second.span._frame(start, direction)
            turn = math.atan2(cross(incoming.tangent, outgoing.tangent),
                              (incoming.tangent.conjugate() * outgoing.tangent).real)
            if abs(turn) >= math.pi - 1e-12:
                raise PathTopologyError("A source corner reverses its tangent")
            if turn * distance > 0 and abs(turn * distance) > path._precision:
                radius = distance * incoming.normal
                curve = EllipticalArc(incoming.position, radius, 1j * radius, 0., turn)
                identity = JoinId(first.address(end), second.address(start))
                ring.append(Candidate(identity, CurveSpan(curve), 1, 0.))
        rings.append(ring)
    return rings


def _parameter(edge, fraction):
    if fraction == 1:
        return edge.t1
    return edge.t0 + fraction * (edge.t1 - edge.t0)


def _refine(first, second, a, b, u, v, precision):
    """Solve C(a) = D(b) on the two analytic candidates by damped Newton steps."""
    t = _parameter(a, u)
    s = _parameter(b, v)
    width_t, width_s = abs(a.t1 - a.t0), abs(b.t1 - b.t0)
    lo_t, hi_t = first.span.t_range
    lo_s, hi_s = second.span.t_range
    for _ in range(24):
        p, dp, _ = first.evaluate(t, derivative=True)
        q, dq, _ = second.evaluate(s, derivative=True)
        delta = complex(q - p)
        if abs(delta) <= precision / 4:
            return t, s
        det = cross(dp, dq)
        if abs(det) <= 2e-14 * abs(dp) * abs(dq):
            break
        step_t = float(cross(delta, dq) / det)
        step_s = float(cross(delta, dp) / det)
        damping = 1.
        for _ in range(12):
            nt = min(hi_t, max(lo_t, t + damping * step_t))
            ns = min(hi_s, max(lo_s, s + damping * step_s))
            if abs(first.values(nt) - second.values(ns)) < abs(delta):
                t, s = nt, ns
                break
            damping /= 2
        else:
            break
        if (abs(t - _parameter(a, u)) > 2 * width_t
                or abs(s - _parameter(b, v)) > 2 * width_s):
            break
    raise PathTopologyError("An offset intersection could not be resolved analytically")


def _same_chord_vertex(a, b, contact):
    return (a.index == b.index + 1 and contact == (0., 1.)
            or b.index == a.index + 1 and contact == (1., 0.))


def _candidate_splits(candidates, path):
    splits = [set(candidate.span.t_range) for candidate in candidates]
    records = []
    precision = path._precision
    for i, candidate in enumerate(candidates):
        t, points = trace(candidate, candidate.span.t_range, path.tolerance / 8)
        if np.any(abs(np.diff(points)) <= precision):
            raise PathTopologyError("An offset curve collapses or has unresolved parameter events")
        records.extend(edges(i, t.tolist(), points.tolist()))

    for a, b in edge_pairs(records, precision):
        contact = chord_contact(a, b, precision)
        if contact is None:
            continue
        if contact == "overlap":
            raise PathTopologyError("Offset candidates have coincident chords")
        if a.group == b.group and _same_chord_vertex(a, b, contact):
            continue
        first, second = candidates[a.group], candidates[b.group]
        t, s = _refine(first, second, a, b, *contact, precision)
        if a.group == b.group and abs(t - s) <= 8 * max(math.ulp(t), math.ulp(s)):
            continue
        splits[a.group].add(t)
        splits[b.group].add(s)
    return splits


def _surviving_piece(candidate, a, b, path, distance):
    """Keep pieces on the signed-distance level set of the filled source."""
    parameters = a + (b - a) * np.array([.25, .5, .75])
    points = candidate.values(parameters)
    band = 2 * path._region.distance_error + 4 * path._precision
    residuals = [abs(path._region.signed_distance(point) - distance) for point in points]
    if min(residuals) > band:
        return None
    if max(residuals) > band:
        raise PathTopologyError("Offset visibility changes without a resolved intersection")
    _, _, factors = candidate.evaluate(np.linspace(a, b, 17), derivative=True)
    if not np.all(factors > 2e-12):
        raise PathTopologyError("An offset piece has a singular or reversed tangent")
    return candidate.piece(a, b)


def _same_event(candidate, t, other, precision):
    if t == other:
        return True
    _, speed, _ = candidate.evaluate(t, derivative=True)
    _, other_speed, _ = candidate.evaluate(other, derivative=True)
    # Spatial coincidence alone can also mean distinct visits to an intersection.
    return abs(t - other) * max(abs(speed), abs(other_speed)) <= precision


def _pieces(path, distance, candidates):
    for candidate, parameters in zip(candidates, _candidate_splits(candidates, path)):
        a, b = candidate.span.t_range
        unique = [a]
        for t in sorted(parameters - {a, b}):
            if (not _same_event(candidate, t, unique[-1], path._precision)
                    and not _same_event(candidate, t, b, path._precision)):
                unique.append(t)
        unique.append(b)
        for lo, hi in zip(unique, unique[1:]):
            piece = _surviving_piece(candidate, lo, hi, path, distance)
            if piece is not None:
                yield piece


def _stitch(pieces, precision):
    """Build closed rings from oriented pieces joined at resolved events."""
    cells = {}
    nodes = []
    incoming, outgoing = {}, {}

    def node(point):
        x, y = math.floor(point.real / precision), math.floor(point.imag / precision)
        nearby = [
            index
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for index in cells.get((x + dx, y + dy), ())
            if abs(nodes[index] - point) <= precision
        ]
        if len(nearby) > 1:
            raise PathTopologyError("Offset events are closer than positional precision")
        if nearby:
            return nearby[0]
        index = len(nodes)
        nodes.append(point)
        cells.setdefault((x, y), []).append(index)
        return index

    for piece in pieces:
        start, end = piece.traversal_range
        a, b = node(piece.frame(start).position), node(piece.frame(end).position)
        if a in outgoing or b in incoming:
            raise PathTopologyError("Offset boundary has a branch or a tangential contact")
        outgoing[a] = piece, b
        incoming[b] = a
    if outgoing.keys() != incoming.keys():
        raise PathTopologyError("Offset pieces did not form closed analytic rings")

    rings = []
    while outgoing:
        start = next(iter(outgoing))
        current = start
        ring = []
        while True:
            piece, current = outgoing.pop(current)
            ring.append(piece)
            if current == start:
                break
        rings.append(tuple(ring))
    return tuple(rings)


def offset_path(path, distance, *, provenance=None):
    if not math.isfinite(distance):
        raise ValueError("Offset distance must be finite")
    if distance and math.ulp(abs(distance)) > path._precision / 8:
        raise PathTopologyError("Offset distance is too large for the path's positional precision")
    candidates = _candidates(path, distance)
    if distance:
        pieces = _pieces(path, distance, [c for ring in candidates for c in ring])
        rings = _stitch(pieces, path._precision * 2)
    else:
        rings = tuple(tuple(candidate.piece(*candidate.span.t_range) for candidate in ring)
                      for ring in candidates)
    return OffsetBoundary(path, distance, rings, provenance=provenance)
