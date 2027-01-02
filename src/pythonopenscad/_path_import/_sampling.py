"""Angle and length sampling for native curves and analytic boundary pieces."""

import math
from numbers import Integral

import numpy as np

_MAX_INTERVALS = 65536
_FRACTIONS = np.linspace(0., 1., 5)
_SIMPSON_WEIGHTS = np.array([1., 4., 2., 4., 1.]) / 12


def _ceil_count(value):
    """Round up a count while tolerating floating-point error at integers."""
    return math.ceil(value - 8 * math.ulp(value)) if math.isfinite(value) else value


def validate_resolution(fn, fa, fs):
    if fn is not None and (not isinstance(fn, Integral) or isinstance(fn, bool) or fn < 1):
        raise ValueError("Curve subdivisions must be a positive integer")
    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in (fa, fs)):
        raise ValueError("Curve angle and length settings must be finite and positive")


def uniform_parameters(t_range, count):
    if not math.isfinite(count) or count > _MAX_INTERVALS:
        raise ValueError("Curve sampling exceeds the subdivision limit")
    parameters = np.linspace(*t_range, int(count) + 1)
    if np.any(np.diff(parameters) == 0):
        raise ValueError("Curve samples are below the source parameter precision")
    return parameters


def circle_radius(curve):
    ellipse = getattr(curve, "ellipse", None)
    if ellipse is None:
        return None
    a, b = ellipse.x_axis, ellipse.y_axis
    radius, other = abs(a), abs(b)
    if (radius > 0 and other > 0 and math.isclose(radius, other, rel_tol=1e-12)
            and abs((a / radius * (b / other).conjugate()).real) <= 1e-12):
        return radius
    return None


def _angular_count(radius, sweep, fa, fs):
    # Count over a full turn, as OpenSCAD does, but meet both limits like other curves.
    if radius < 0.00000095367431640625:
        full_circle = 3.
    else:
        requests = (360. / fa if fa is not None else 0.,
                    math.tau * (radius / fs) if fs is not None else 0.)
        full_circle = max(5., _ceil_count(max(requests)))
    intervals = abs(sweep) * full_circle / math.tau
    return max(1, _ceil_count(intervals))


def _adaptive_parameters(evaluate, t_range, seed, fa, fs):
    angle_limit = math.radians(fa) if fa is not None else math.inf
    length_limit = fs if fs is not None else math.inf
    start, end = t_range
    seeds = uniform_parameters(t_range, seed)
    accepted = []
    pending = seed

    def refine(a, b, depth):
        nonlocal pending
        t = a[:, None] + (b - a)[:, None] * _FRACTIONS
        t[:, -1] = b
        points, velocity = evaluate(t)
        if not np.isfinite(points).all() or not np.isfinite(velocity).all():
            raise ValueError("Curve exceeds the numerical range of tessellation")
        chords = np.diff(points, axis=1)
        speed = abs(velocity)
        length = np.maximum(abs(b - a) * (speed @ _SIMPSON_WEIGHTS), np.sum(abs(chords), axis=1))
        # At stationary parameters use the one-sided chords. This also
        # registers direction changes inside spans with equal end tangents.
        directed = velocity * np.sign(b - a)[:, None]
        tangent = np.divide(directed, speed, out=np.zeros_like(velocity), where=speed > 0)
        upstream = np.where(speed[:, :-1] > 0, tangent[:, :-1], chords)
        downstream = np.where(speed[:, 1:] > 0, tangent[:, 1:], chords)
        turns = abs(np.angle(downstream * upstream.conjugate()))
        chord_turns = abs(np.angle(chords[:, 1:] * chords[:, :-1].conjugate()))
        turn = np.maximum(np.sum(turns, axis=1), np.sum(chord_turns, axis=1))
        done = (length <= length_limit * (1 + 2e-12)) & (turn <= angle_limit * (1 + 2e-12))
        accepted.append(a[done])
        if not np.all(done):
            pending += np.count_nonzero(~done)
            middle = t[~done, 2]
            if (depth >= 16 or pending > _MAX_INTERVALS
                    or np.any((middle == a[~done]) | (middle == b[~done]))):
                raise ValueError("Curve angle or length tessellation exceeds the subdivision limit")
            refine(np.r_[a[~done], middle], np.r_[middle, b[~done]], depth + 1)

    refine(seeds[:-1], seeds[1:], 0)
    result = np.sort(np.concatenate([*accepted, [end]]))
    return result if start < end else result[::-1]


def curve_parameters(curve, t_range, evaluate, *, linear, fa, fs, radius=None, sweep=None):
    """Sample in traversal order using derivatives with respect to the supplied t."""
    if linear:
        if fs is None:
            return uniform_parameters(t_range, 1)
        points, _ = evaluate(np.asarray(t_range))
        return uniform_parameters(t_range, max(1, _ceil_count(abs(points[1] - points[0]) / fs)))
    if radius is not None:
        return uniform_parameters(t_range, _angular_count(radius, sweep, fa, fs))
    ellipse = getattr(curve, "ellipse", None)
    if ellipse is not None:
        seed = max(1, math.ceil(abs(sweep) / (math.pi / 2)))
    else:
        from ._analytic import controls

        points, _ = controls(curve._native)
        seed = max(1, math.ceil((len(points) - 1) / 3))
    return _adaptive_parameters(evaluate, t_range, seed, fa, fs)
