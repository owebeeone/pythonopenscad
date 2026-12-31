"""Differential and directional calculations for the native curves."""

import math

import numpy as np

from ._curves import BezierSpan, CubicBezier, Line, QuadraticBezier, _RotatedCurve


def controls(curve):
    if isinstance(curve, Line):
        return (curve.start, curve.end), ()
    if isinstance(curve, QuadraticBezier):
        return (curve.start, curve.control, curve.end), ()
    if isinstance(curve, CubicBezier):
        return (curve.start, curve.control1, curve.control2, curve.end), ()
    if isinstance(curve, BezierSpan):
        return curve.points, curve.weights
    return (curve.start, curve.end), ()


def second_derivative(curve, t, point, derivative):
    ellipse = getattr(curve, "ellipse", None)
    if ellipse is not None:
        angle = ellipse.start_angle + ellipse.sweep_angle * t
        return -ellipse.sweep_angle**2 * (
            np.cos(angle) * ellipse.x_axis + np.sin(angle) * ellipse.y_axis
        )

    if isinstance(curve, _RotatedCurve):
        native = curve.curve
        point, derivative = native._sample(t, True)
        return curve.rotation.unit * second_derivative(native, t, point, derivative)

    points, weights = controls(curve)
    degree = len(points) - 1
    if degree < 2 and not weights:
        return np.zeros_like(t, dtype=complex)

    shape = (-1,) + (1,) * t.ndim
    points = (np.array(points) - curve.start).reshape(shape)
    evaluate = BezierSpan._casteljau
    if not weights:
        return evaluate(degree * (degree - 1) * np.diff(points, n=2, axis=0), t)

    weights = np.array(weights).reshape(shape)
    numerator = points * weights
    weight = evaluate(weights, t)
    weight_prime = evaluate(degree * np.diff(weights, axis=0), t)
    if degree == 1:
        return -2 * derivative * weight_prime / weight
    factor = degree * (degree - 1)
    num_second = evaluate(factor * np.diff(numerator, n=2, axis=0), t)
    weight_second = evaluate(factor * np.diff(weights, n=2, axis=0), t)
    return (num_second - 2 * derivative * weight_prime
            - (point - curve.start) * weight_second) / weight


def cross(a, b):
    return a.real * b.imag - a.imag * b.real


def _bernstein_product(a, b):
    m, n = len(a) - 1, len(b) - 1
    product = np.zeros(m + n + 1, dtype=np.result_type(a, b))
    for i, av in enumerate(a):
        for j, bv in enumerate(b):
            product[i + j] += av * bv * (
                math.comb(m, i) * math.comb(n, j) / math.comb(m + n, i + j)
            )
    return product


def _derivative_controls(curve):
    if isinstance(curve, _RotatedCurve):
        return curve.rotation.unit * _derivative_controls(curve.curve)
    points, weights = controls(curve)
    points = np.asarray(points) - points[0]
    if not weights:
        return np.diff(points)
    weights = np.asarray(weights)
    weights = weights / max(weights)
    numerator = points * weights
    # Drop the common degree and the positive denominator squared.
    return (_bernstein_product(np.diff(numerator), weights)
            - _bernstein_product(numerator, np.diff(weights)))


def _polynomial_roots(coefficients, lo, hi, *, zero_tolerance=2e-13):
    """Find Bernstein polynomial zeros between successive stationary points."""
    scale = max(abs(coefficients))
    if not scale or len(coefficients) == 1:
        return []
    coefficients = coefficients / scale
    # The Bernstein convex hull excludes zeros for strictly same-sign controls.
    if min(coefficients) > 0 or max(coefficients) < 0:
        return []
    derivative = np.diff(coefficients)
    partitions = [lo, *_polynomial_roots(derivative, lo, hi, zero_tolerance=zero_tolerance), hi]
    partitions = sorted(set(partitions))

    def evaluate(t):
        return BezierSpan._casteljau(coefficients, t)

    values = [evaluate(t) for t in partitions]
    roots = [t for t, value in zip(partitions, values) if abs(value) <= zero_tolerance]
    for a, b, va, vb in zip(partitions, partitions[1:], values, values[1:]):
        if va * vb >= 0 or min(abs(va), abs(vb)) <= zero_tolerance:
            continue
        for _ in range(48):
            mid = (a + b) / 2
            vm = evaluate(mid)
            if va * vm > 0:
                a, va = mid, vm
            else:
                b = mid
        roots.append((a + b) / 2)
    return sorted(roots)


def _ellipse_projection_roots(ellipse, target, lo, hi):
    a = cross(target, ellipse.y_axis)
    b = cross(target, -ellipse.x_axis)
    first = math.atan2(-a, b)
    start = ellipse.start_angle
    sweep = ellipse.sweep_angle
    low, high = sorted((start + lo * sweep, start + hi * sweep))
    k0 = math.ceil((low - first) / math.pi - 1e-13)
    k1 = math.floor((high - first) / math.pi + 1e-13)
    return [(first + k * math.pi - start) / sweep for k in range(k0, k1 + 1)]


def extent_parameters(curve, lo, hi):
    """Local endpoints and interior parameters needed for XY extrema."""
    if isinstance(curve, Line):
        return np.asarray([lo, hi])
    ellipse = getattr(curve, "ellipse", None)
    if ellipse is not None:
        roots = (*_ellipse_projection_roots(ellipse, 1, lo, hi),
                 *_ellipse_projection_roots(ellipse, 1j, lo, hi))
    else:
        derivative = _derivative_controls(curve)
        # No near-zero endpoint snapping. For extents we need sign changes,
        # including those close to a trim endpoint or another root.
        roots = (*_polynomial_roots(derivative.real, lo, hi, zero_tolerance=0.),
                 *_polynomial_roots(derivative.imag, lo, hi, zero_tolerance=0.))
    return np.asarray([lo, *(root for root in roots if lo < root < hi), hi])


def xy_bounds(batches):
    """Combine batches of analytic extremum points into XY corner pairs."""
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for points in batches:
        xmin = min(xmin, float(points.real.min()))
        ymin = min(ymin, float(points.imag.min()))
        xmax = max(xmax, float(points.real.max()))
        ymax = max(ymax, float(points.imag.max()))
    if xmin == math.inf:
        return None
    return (xmin, ymin), (xmax, ymax)


def direction_roots(curve, target, lo, hi):
    """Return local roots, or None for a matching direction continuum."""
    if isinstance(curve, _RotatedCurve):
        target *= curve.rotation.unit.conjugate()
        curve = curve.curve
    ellipse = getattr(curve, "ellipse", None)
    if ellipse is not None:
        roots = _ellipse_projection_roots(ellipse, target, lo, hi)
    else:
        derivative = _derivative_controls(curve)
        coefficients = cross(target, derivative)
        if max(abs(coefficients)) <= 2e-13 * max(abs(derivative)):
            _, d = curve._sample(np.asarray((lo + hi) / 2), True)
            return None if (d * target.conjugate()).real > 0 else []
        roots = _polynomial_roots(coefficients, lo, hi)

    # Include reference/range endpoints even when projection roundoff puts the
    # computed root just outside the interval or its Bernstein hull.
    for endpoint in (lo, hi):
        _, d = curve._sample(np.asarray(endpoint), True)
        if abs(cross(target, d)) <= 2e-13 * abs(d):
            roots = [root for root in roots if abs(root - endpoint) > 2e-13]
            roots.append(endpoint)

    result = []
    for root in roots:
        if not lo - 1e-13 <= root <= hi + 1e-13:
            continue
        t = float(min(hi, max(lo, root)))
        _, d = curve._sample(np.asarray(t), True)
        if (d * target.conjugate()).real > 0:
            result.append(t)
    return result


def validate_curve(curve):
    """Check the supported inputs and reject undefined source directions."""
    if isinstance(curve, _RotatedCurve):
        if not all(math.isfinite(abs(p)) for p in (curve.start, curve.end)):
            raise ValueError("Rotated curve coordinates must be finite")
        return

    if isinstance(curve, Line):
        if not (math.isfinite(abs(curve.start)) and math.isfinite(abs(curve.end))):
            raise ValueError("A curve needs at least two finite control points")
        if not 0 < abs(curve.end - curve.start) < math.inf:
            raise ValueError("A source curve has an undefined tangent")
        return

    points, weights = controls(curve)
    if len(points) < 2 or not all(math.isfinite(abs(p)) for p in points):
        raise ValueError("A curve needs at least two finite control points")
    if weights and (len(weights) != len(points)
                    or not all(math.isfinite(w) and w > 0 for w in weights)):
        raise ValueError("Bézier weights must be finite and positive, one per point")

    ellipse = getattr(curve, "ellipse", None)
    if ellipse is not None:
        axes = ellipse.x_axis, ellipse.y_axis
        if (not all(math.isfinite(abs(axis)) and axis != 0 for axis in axes)
                or abs(cross(axes[0] / abs(axes[0]), axes[1] / abs(axes[1]))) < 1e-14
                or not math.isfinite(ellipse.start_angle)
                or not 0 < abs(ellipse.sweep_angle) <= math.tau):
            raise ValueError("An arc needs independent finite axes and a sweep up to one turn")
        return

    derivative = _derivative_controls(curve)
    scale = max(abs(derivative))
    if scale == 0:
        raise ValueError("A source curve has an undefined tangent")
    for t in (0., *_polynomial_roots(derivative.real, 0., 1.),
              *_polynomial_roots(derivative.imag, 0., 1.), 1.):
        speed = abs(BezierSpan._casteljau(derivative, t))
        if speed <= scale * 2e-13:
            raise ValueError("A source curve has an undefined or ill-conditioned tangent")
