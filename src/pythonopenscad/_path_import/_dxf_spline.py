"""Exact Bézier spans of planar DXF B-splines."""

from dataclasses import dataclass
from itertools import groupby
import math

import numpy as np

from ._curves import BezierSpan, CubicBezier, Line, QuadraticBezier

_MAX_DEGREE = 25
_MAX_FIT_POINTS = 4096


@dataclass(frozen=True)
class _Spline:
    degree: int
    controls: tuple[complex, ...]
    knots: tuple[float, ...]
    weights: tuple[float, ...]
    fit_points: tuple[complex, ...]
    tangents: tuple[complex, ...]
    flags: int

    def spans(self):
        """Extract each nonzero knot interval by evaluating its local blossom."""
        p, knots = self.degree, np.asarray(self.knots)
        controls = np.asarray(self.controls)
        weights = np.asarray(self.weights) if self.weights else np.ones(len(controls))
        weights = weights / weights.max()
        homogeneous = np.column_stack((controls.real * weights, controls.imag * weights, weights))
        local = np.arange(p + 1)
        for k in range(p, len(controls)):
            lower, upper = knots[k:k + 2]
            if lower == upper:
                continue
            values = np.broadcast_to(homogeneous[k - p:k + 1], (p + 1, p + 1, 3)).copy()
            # A span's j-th Bézier control has p-j left arguments and j
            # right arguments. Evaluate all p+1 blossoms together using
            # the de Boor interpolation on just this interval.
            for r in range(1, p + 1):
                j = local[r:]
                low = knots[k - p + j]
                high = knots[k + 1 + j - r]
                arguments = np.where(local <= p - r, lower, upper)[:, None]
                alpha = ((arguments - low) / (high - low))[:, :, None]
                values = (1 - alpha) * values[:, :-1] + alpha * values[:, 1:]
            net = values[:, 0]
            points = tuple(complex(x / w, y / w) for x, y, w in net)
            if all(point == points[0] for point in points):
                continue
            if not self.weights and p <= 3:
                yield (Line, QuadraticBezier, CubicBezier)[p - 1](*points)
            else:
                yield BezierSpan(points, tuple(net[:, 2]) if self.weights else ())


def read_spline(entity, xy):
    attrs = entity.dxf
    tangents = tuple(attrs.get(name) for name in ("start_tangent", "end_tangent")
                     if attrs.hasattr(name))
    return read_spline_data(attrs.degree, entity.control_points, entity.knots,
                            entity.weights, entity.fit_points, tangents, attrs.flags, xy)


def read_spline_data(degree, controls, knots, weights, fit_points, tangents, flags, xy):
    from ezdxf.entities import Spline
    from ezdxf.math import fit_points_to_cad_cv, open_uniform_knot_vector

    controls = tuple(map(xy, controls))
    knots, weights = tuple(knots), tuple(weights)
    fit_points, tangents = tuple(map(xy, fit_points)), tuple(map(xy, tangents))
    if not controls:
        if flags & Spline.PERIODIC:
            raise ValueError("A periodic fit-only DXF SPLINE needs control points and knots")
        if not 2 <= len(fit_points) <= _MAX_FIT_POINTS or any(
            a == b for a, b in zip(fit_points, fit_points[1:])
        ):
            raise ValueError("Invalid or degenerate DXF SPLINE fit points")
        if len(tangents) == 1 or any(tangent == 0 for tangent in tangents):
            raise ValueError("DXF SPLINE fit points require two nonzero or no end tangents")
        if weights or knots:
            raise ValueError("DXF SPLINE knots and weights require control points")
        try:
            fitted = fit_points_to_cad_cv(
                [(p.real, p.imag, 0.) for p in fit_points],
                tangents=[(v.real, v.imag, 0.) for v in tangents] or None,
            )
        except (ZeroDivisionError, np.linalg.LinAlgError) as exc:
            raise ValueError("Cannot reconstruct DXF SPLINE from fit points") from exc
        degree = fitted.degree
        controls = tuple(xy(point) for point in fitted.control_points)
        knots = tuple(fitted.knots())
    if not 1 <= degree <= _MAX_DEGREE or len(controls) <= degree:
        raise ValueError(f"DXF SPLINE needs degree 1 to {_MAX_DEGREE} and enough control points")
    if not knots:
        if flags & Spline.PERIODIC:
            raise ValueError("A periodic DXF SPLINE requires explicit knots")
        knots = tuple(open_uniform_knot_vector(len(controls), degree + 1))
    if (len(knots) != len(controls) + degree + 1 or not all(map(math.isfinite, knots))
            or any(a > b for a, b in zip(knots, knots[1:]))):
        raise ValueError("Invalid DXF SPLINE knot vector")
    first, last = knots[degree], knots[len(controls)]
    if not 0 < last - first or not math.isfinite(knots[-1] - knots[0]):
        raise ValueError("DXF SPLINE knot interval must have positive finite length")
    if any(first < knot < last and sum(1 for _ in group) > degree
           for knot, group in groupby(knots)):
        raise ValueError("Discontinuous DXF SPLINE knot vector")
    if weights and (len(weights) != len(controls)
                    or not all(math.isfinite(w) and w > 0 for w in weights)
                    or min(weights) / max(weights) < np.finfo(float).tiny):
        raise ValueError("DXF SPLINE needs finite positive weights, one per control point")
    return _Spline(degree, controls, knots, weights, fit_points, tangents, flags)
