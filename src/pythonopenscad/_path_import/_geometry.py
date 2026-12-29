"""Flatten transformed curve segments and resolve winding into simple contours."""

import math

import numpy as np
import pyclipper

from ._curves import (
    IDENTITY, Arc, BezierSpan, Close, CubicBezier, EllipticalArc, Line, Move,
    affine_point, affine_vector,
)

GRID = 1_000_000
MAX_COORDINATE = 1_000_000_000  # mm; keeps Clipper inputs and float products bounded.
_MAX_BEZIER_DEPTH = 16
MAX_CURVE_SEGMENTS = 1 << _MAX_BEZIER_DEPTH


def _distance_to_chord(point, start, end):
    chord = end - start
    length = abs(chord)
    if length == 0:
        return abs(point - start)
    unit = chord / length
    projection = ((point - start) * unit.conjugate()).real
    return abs(point - (start + min(length, max(0, projection)) * unit))


def _bezier_parameters(points, tolerance, low=0., high=1., depth=0, weights=()):
    start, *controls, end = points
    if all(_distance_to_chord(point, start, end) <= tolerance for point in controls):
        yield high
        return
    if depth >= _MAX_BEZIER_DEPTH:
        raise ValueError("Bézier curve requires too many line segments")

    # Split the control polygon in half. Its convex hull bounds chord error
    # even at inflections and when both endpoints coincide.
    left, right = [start], [end]
    left_weights, right_weights = weights[:1], weights[-1:]
    while len(points) > 1:
        if weights:
            # Subdivide in homogeneous form. Positive weights keep the
            # rational curve inside the Euclidean control polygon's hull.
            pairs = tuple(zip(weights, weights[1:]))
            points = [a + (b - a) * (wb / (wa + wb))
                      for a, b, (wa, wb) in zip(points, points[1:], pairs)]
            weights = tuple((wa + wb) / 2 for wa, wb in pairs)
            left_weights += weights[:1]
            right_weights += weights[-1:]
        else:
            points = [a + (b - a) / 2 for a, b in zip(points, points[1:])]
        left.append(points[0])
        right.append(points[-1])
    mid = (low + high) / 2
    yield from _bezier_parameters(left, tolerance, low, mid, depth + 1, left_weights)
    yield from _bezier_parameters(right[::-1], tolerance, mid, high, depth + 1,
                                  right_weights[::-1])


def _arc_parameters(ellipse, matrix, tolerance):
    # Bound the second derivative over an interval in radians. The chord
    # error is bounded by this value times the interval squared / 8.
    curvature = (abs(affine_vector(ellipse.x_axis, matrix))
                 + abs(affine_vector(ellipse.y_axis, matrix)))
    if not math.isfinite(curvature):
        raise ValueError("Elliptical arc exceeds numeric range")
    step = math.sqrt(tolerance / max(curvature, tolerance) * 8)
    count = max(1, math.ceil(abs(ellipse.sweep_angle) / step))
    if count > MAX_CURVE_SEGMENTS:
        raise ValueError("Elliptical arc requires too many line segments")
    return np.linspace(1/count, 1., count)


def _checked_point(point, matrix):
    result = affine_point(point, matrix)
    if not (abs(result.real) <= MAX_COORDINATE and abs(result.imag) <= MAX_COORDINATE):
        raise ValueError(f"SVG coordinates must be within ±{MAX_COORDINATE} mm")
    return result


def _curve_parameters(segment, start, matrix, tolerance):
    if isinstance(segment, Line):
        return np.array([1.])
    if isinstance(segment, (Arc, EllipticalArc)):
        if segment.ellipse is None:
            return np.array([1.])
        return _arc_parameters(segment.ellipse, matrix, tolerance)

    weights = ()
    if isinstance(segment, BezierSpan):
        controls, weights = segment.points[1:-1], segment.weights
    elif isinstance(segment, CubicBezier):
        controls = (segment.control1, segment.control2)
    else:
        controls = (segment.control,)
    end = _checked_point(segment.end, matrix)
    control_polygon = (start, *(_checked_point(point, matrix) for point in controls), end)
    parameters = _bezier_parameters(control_polygon, tolerance, weights=weights)
    return np.fromiter(parameters, dtype=np.float64)


def _curve_points(segment, matrix, t):
    if len(t) == 1:
        return [_checked_point(segment.end, matrix)]
    positions, _ = segment._sample(t, False)
    samples = affine_point(positions, matrix)
    if not ((np.abs(samples.real) <= MAX_COORDINATE).all()
            and (np.abs(samples.imag) <= MAX_COORDINATE).all()):
        raise ValueError(f"SVG coordinates must be within ±{MAX_COORDINATE} mm")
    return samples.tolist()


def _grid_point(point):
    return round(point.real * GRID), round(point.imag * GRID)


_EdgeTangents = tuple[complex, complex]


def _reverse_tangents(edge: _EdgeTangents) -> _EdgeTangents:
    return -edge[1], -edge[0]


class _CurveTrace:
    def __init__(self):
        self.edges = {}
        self.has_curves = False

    def add(self, points, segment, matrix, parameters):
        keys = list(map(_grid_point, points))
        self.has_curves |= not isinstance(segment, Line)
        start = _grid_point(affine_point(segment.start, matrix))
        _, unit = segment.evaluate(parameters, matrix=matrix, direction="tangent")
        tangents = [complex(x, y) for x, y in unit]
        for a, b, t0, t1 in zip(keys, keys[1:], tangents, tangents[1:]):
            if a != b:
                key = tuple(sorted((a, b)))
                if key in self.edges or a != start:
                    self.edges[key] = None
                else:
                    edge = t0, t1
                    self.edges[key] = edge if a == key[0] else _reverse_tangents(edge)
            start = b

    def close(self, points):
        if len(points) > 1 and _grid_point(points[-1]) != _grid_point(points[0]):
            closing = Line(points[-1], points[0])
            self.add((closing.start, closing.end), closing, IDENTITY, (0., 1.))

    def boundaries(self, contours):
        if not self.has_curves:
            return None
        rings = []
        seen = set()
        for contour in contours:
            keys = [_grid_point(complex(*point)) for point in contour]
            if len(set(keys)) != len(keys) or seen.intersection(keys):
                return None
            seen.update(keys)
            ring = []
            for a, b in zip(keys, keys[1:] + keys[:1]):
                key = tuple(sorted((a, b)))
                edge = self.edges.get(key)
                if edge is None:
                    return None
                ring.append(edge if a == key[0] else _reverse_tangents(edge))
            rings.append(tuple(ring))
        return tuple(rings)


def _path_polygons(segments, matrix, tolerance, trace):
    points = []
    for segment in segments:
        if isinstance(segment, (Move, Close)):
            if trace is not None:
                trace.close(points)
            yield points
            points = [_checked_point(segment.end, matrix)] if isinstance(segment, Move) else []
        else:
            if not points:
                points = [_checked_point(segment.start, matrix)]
            t = _curve_parameters(segment, points[-1], matrix, tolerance)
            samples = _curve_points(segment, matrix, t)
            if trace is not None:
                trace.add((points[-1], *samples), segment, matrix, (0., *t))
            points.extend(samples)
    if trace is not None:
        trace.close(points)
    yield points


def filled_paths(paths, matrix, tolerance, *, even_odd, trace=None):
    """Resolve one group of source paths using the caller's fill rule."""
    polygons = []
    for segments in paths:
        for points in _path_polygons(segments, matrix, tolerance, trace):
            path = list(map(_grid_point, points))
            if len(set(path)) >= 3:
                polygons.append(path)

    if not polygons:
        return []
    rule = pyclipper.PFT_EVENODD if even_odd else pyclipper.PFT_NONZERO
    return pyclipper.SimplifyPolygons(polygons, rule)


def union_contours(polygons):
    """Union the painted regions of separate SVG elements."""
    if not polygons:
        return []
    clipper = pyclipper.Pyclipper()
    clipper.StrictlySimple = True
    clipper.AddPaths(polygons, pyclipper.PT_SUBJECT, True)
    paths = clipper.Execute(pyclipper.CT_UNION, pyclipper.PFT_NONZERO)
    return contours_in_units(paths)


def contours_in_units(paths):
    return [[(x / GRID, y / GRID) for x, y in path] for path in paths]
