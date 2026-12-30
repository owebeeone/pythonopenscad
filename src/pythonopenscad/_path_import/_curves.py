"""Planar curves with NumPy batch evaluation in parameter order."""

from dataclasses import dataclass, replace
from functools import cached_property
import math
from numbers import Real

import numpy as np

from ._provenance import SourceLocation, provenance_field


IDENTITY = (1., 0., 0., 1., 0., 0.)
Affine = tuple[float, float, float, float, float, float]


def affine_vector(value, matrix: Affine):
    """Apply only the linear part of an affine transform to complex XY values."""
    a, b, c, d, _, _ = matrix
    return complex(a, b) * value.real + complex(c, d) * value.imag


def affine_point(value, matrix: Affine):
    return affine_vector(value, matrix) + complex(matrix[4], matrix[5])


def _xy(values):
    # Complex arrays store the adjacent real and imaginary float64 components.
    values = np.ascontiguousarray(values, dtype=np.complex128)
    return values.view(np.float64).reshape(-1, 2)


@dataclass(frozen=True)
class _Curve:
    provenance: SourceLocation | None = provenance_field()

    @property
    def _native(self):
        return self

    def sample_parameters(self, *, fa=None, fs=None):
        """Return native parameters for angle/length sampling, including both ends."""
        from ._sampling import circle_radius, curve_parameters, uniform_parameters, validate_resolution

        validate_resolution(None, fa, fs)
        if fa is None and fs is None:
            return uniform_parameters((0., 1.), 1)
        ellipse = getattr(self, "ellipse", None)
        return curve_parameters(
            self, (0., 1.), lambda t: self._sample(t, True), fa=fa, fs=fs,
            linear=isinstance(self._native, Line)
            or (isinstance(self._native, Arc) and ellipse is None),
            radius=circle_radius(self), sweep=ellipse.sweep_angle if ellipse is not None else None,
        )

    def evaluate(self, parameters, *, matrix: Affine = IDENTITY, direction=None):
        """Evaluate parameter samples, optionally with a derivative or unit direction.

        Returns float64 XY positions of shape parameters.shape + (2,). Pass
        direction='derivative', 'tangent', or 'normal' to also receive an array
        of the same shape. The normal is the left-hand planar unit direction,
        rotated from the tangent after transformation. Zero derivatives produce
        zero tangents and normals.
        """
        if direction not in (None, "derivative", "tangent", "normal"):
            raise ValueError(f"Unknown curve direction {direction!r}")
        t = np.asarray(parameters, dtype=np.float64)
        shape = t.shape + (2,)
        positions, derivative = self._sample(t, direction is not None)
        if matrix != IDENTITY:
            positions = affine_point(positions, matrix)
            if derivative is not None:
                derivative = affine_vector(derivative, matrix)
        xy = _xy(positions).reshape(shape)
        if direction is None:
            return xy

        if direction != "derivative":
            speed = np.abs(derivative)
            derivative = np.divide(derivative, speed, out=np.zeros_like(derivative),
                                   where=speed != 0)
            if direction == "normal":
                derivative *= 1j
        return xy, _xy(derivative).reshape(shape)


@dataclass(frozen=True)
class _Rotation:
    unit: complex
    translation: complex

    @classmethod
    def about(cls, value, pivot):
        # Converter-only consumers can load the native curves without linear.
        from anchorscad_lib.linear import Angle, angle

        if not isinstance(value, (Angle, Real)):
            raise TypeError("Rotation requires an anchorscad-linear Angle or a number in degrees")
        radians = angle(degrees=value).radians()
        pivot = complex(pivot)
        if not all(map(math.isfinite, (radians, pivot.real, pivot.imag))):
            raise ValueError("Rotation angle and pivot must be finite")
        unit = complex(math.cos(radians), math.sin(radians))
        # Use 1 - cos(angle) without cancellation for small angles.
        translation = complex(2 * math.sin(radians / 2)**2, -unit.imag) * pivot
        return cls(unit, translation)

    def point(self, point):
        return self.unit * point + self.translation


@dataclass(frozen=True)
class _RotatedCurve(_Curve):
    """Rigidly transform a native curve without rebuilding its parameters."""

    curve: _Curve
    rotation: _Rotation

    @classmethod
    def from_curve(cls, curve, rotation):
        if isinstance(curve, cls):
            rotation = _Rotation(rotation.unit * curve.rotation.unit,
                                 rotation.point(curve.rotation.translation))
            curve = curve.curve
        return cls(curve, rotation, provenance=curve.provenance)

    @property
    def _native(self):
        return self.curve

    @property
    def start(self):
        return self.rotation.point(self.curve.start)

    @property
    def end(self):
        return self.rotation.point(self.curve.end)

    @cached_property
    def ellipse(self):
        ellipse = getattr(self.curve, "ellipse", None)
        if ellipse is None:
            return None
        return replace(ellipse, x_axis=self.rotation.unit * ellipse.x_axis,
                       y_axis=self.rotation.unit * ellipse.y_axis)

    def _sample(self, t, with_derivative):
        position, derivative = self.curve._sample(t, with_derivative)
        if with_derivative:
            derivative = self.rotation.unit * derivative
        return self.rotation.point(position), derivative


@dataclass(frozen=True)
class Move:
    end: complex


@dataclass(frozen=True)
class Line(_Curve):
    start: complex
    end: complex

    def _sample(self, t, with_derivative):
        vector = self.end - self.start
        positions = (1 - t) * self.start + t * self.end
        derivative = np.broadcast_to(vector, t.shape) if with_derivative else None
        return positions, derivative


@dataclass(frozen=True)
class Close(Line):
    """The closing edge of a source subpath."""


@dataclass(frozen=True)
class QuadraticBezier(_Curve):
    start: complex
    control: complex
    end: complex

    def _sample(self, t, with_derivative):
        u = 1 - t
        positions = (u*u) * self.start + (2*u*t) * self.control + (t*t) * self.end
        derivative = None
        if with_derivative:
            derivative = (2*u) * (self.control - self.start) + (2*t) * (self.end - self.control)
        return positions, derivative


@dataclass(frozen=True)
class CubicBezier(_Curve):
    start: complex
    control1: complex
    control2: complex
    end: complex

    def _sample(self, t, with_derivative):
        u = 1 - t
        uu, tt = u*u, t*t
        positions = ((uu*u) * self.start + (3*uu*t) * self.control1
                     + (3*u*tt) * self.control2 + (tt*t) * self.end)
        derivative = None
        if with_derivative:
            derivative = ((3*uu) * (self.control1 - self.start)
                          + (6*u*t) * (self.control2 - self.control1)
                          + (3*tt) * (self.end - self.control2))
        return positions, derivative


@dataclass(frozen=True)
class BezierSpan(_Curve):
    """A higher-degree polynomial or positive-weight rational Bézier span."""

    points: tuple[complex, ...]
    weights: tuple[float, ...] = ()

    @property
    def start(self):
        return self.points[0]

    @property
    def end(self):
        return self.points[-1]

    @staticmethod
    def _casteljau(controls, t):
        values = controls
        for _ in range(len(controls) - 1):
            values = (1 - t) * values[:-1] + t * values[1:]
        return values[0]

    def _sample(self, t, with_derivative):
        points = np.asarray(self.points)
        degree = len(points) - 1
        t = t[np.newaxis, ...]
        if not self.weights:
            positions = self._casteljau(points.reshape((-1,) + (1,) * (t.ndim - 1)), t)
            derivative = None
            if with_derivative:
                controls = (degree * np.diff(points)).reshape((-1,) + (1,) * (t.ndim - 1))
                derivative = self._casteljau(controls, t)
            return positions, derivative

        weights = np.asarray(self.weights)
        shape = (-1,) + (1,) * (t.ndim - 1)
        # Translate before applying the quotient rule to avoid cancelling two
        # large terms for a small curve far from the drawing origin.
        numerator = ((points - self.start) * weights).reshape(shape)
        denominator = weights.reshape(shape)
        weight = self._casteljau(denominator, t)
        offset = self._casteljau(numerator, t) / weight
        derivative = None
        if with_derivative:
            d_num = self._casteljau(degree * np.diff(numerator, axis=0), t)
            d_weight = self._casteljau(degree * np.diff(denominator, axis=0), t)
            derivative = (d_num - offset * d_weight) / weight
        positions = np.where(t[0] == 1, self.end, self.start + offset)
        return positions, derivative


@dataclass(frozen=True)
class _Ellipse:
    x_axis: complex
    y_axis: complex
    start_angle: float
    sweep_angle: float


class _EllipticalCurve(_Curve):
    def _sample(self, t, with_derivative):
        ellipse = self.ellipse
        if ellipse is None:
            return Line(self.start, self.end)._sample(t, with_derivative)

        half_turn = (ellipse.sweep_angle / 2) * t
        midpoint_angle = ellipse.start_angle + half_turn
        # Evaluate the displacement from the start using trig differences.
        # Adding the center and radius terms can lose the entire displacement
        # when a short arc lies on a very large ellipse.
        displacement = (2 * np.sin(half_turn)
                        * (np.cos(midpoint_angle) * ellipse.y_axis
                           - np.sin(midpoint_angle) * ellipse.x_axis))
        positions = np.asarray(self.start + displacement)
        # Keep adjacent segments joined exactly at their source endpoints.
        np.copyto(positions, self.end, where=t == 1)
        derivative = None
        if with_derivative:
            angle = midpoint_angle + half_turn
            derivative = (np.cos(angle) * (ellipse.sweep_angle * ellipse.y_axis)
                          - np.sin(angle) * (ellipse.sweep_angle * ellipse.x_axis))
        return positions, derivative


@dataclass(frozen=True)
class Arc(_EllipticalCurve):
    """An ellipse specified by endpoints, axes, and the selected sweep."""

    start: complex
    end: complex
    radius: complex
    rotation: float
    large: bool
    sweep: bool

    @cached_property
    def ellipse(self):
        """Convert endpoint parameters using the SVG 2 implementation notes."""
        rx, ry = abs(self.radius.real), abs(self.radius.imag)
        if self.start == self.end or rx == 0 or ry == 0:
            return None

        rotation = math.radians(self.rotation % 360)
        axis = complex(math.cos(rotation), math.sin(rotation))
        half_chord = (self.start / 2 - self.end / 2) * axis.conjugate()
        chord = complex(half_chord.real / rx, half_chord.imag / ry)
        length = abs(chord)
        if length == 0 or not math.isfinite(length):
            raise ValueError("Elliptical arc exceeds numeric range")

        # Enlarge both radii together if the requested ellipse cannot reach
        # both endpoints. The normalized half-chord then spans a diameter.
        direction = chord / length
        if length > 1:
            rx *= length
            ry *= length
            length = 1.

        center_offset = math.sqrt((1 - length) * (1 + length))
        if self.large == self.sweep:
            center_offset = -center_offset
        normal_center = direction * (-center_offset * 1j)
        x_axis, y_axis = rx * axis, ry * axis * 1j
        start_unit = length * direction - normal_center
        start_angle = math.atan2(start_unit.imag, start_unit.real)
        minor = 2 * math.asin(length)
        sweep_angle = math.tau - minor if self.large else minor
        if not self.sweep:
            sweep_angle = -sweep_angle
        return _Ellipse(x_axis, y_axis, start_angle, sweep_angle)


@dataclass(frozen=True)
class EllipticalArc(_EllipticalCurve):
    """A center-defined arc with signed angular travel and explicit ellipse axes."""

    center: complex
    x_axis: complex
    y_axis: complex
    start_angle: float
    sweep_angle: float

    @cached_property
    def ellipse(self):
        return _Ellipse(self.x_axis, self.y_axis, self.start_angle, self.sweep_angle)

    def _point_at_angle(self, angle):
        return self.center + math.cos(angle) * self.x_axis + math.sin(angle) * self.y_axis

    @cached_property
    def start(self):
        return self._point_at_angle(self.start_angle)

    @cached_property
    def end(self):
        if abs(self.sweep_angle) == math.tau:
            return self.start
        return self._point_at_angle(self.start_angle + self.sweep_angle)

    def reversed(self):
        return EllipticalArc(self.center, self.x_axis, self.y_axis,
                             self.start_angle + self.sweep_angle, -self.sweep_angle,
                             provenance=self.provenance)


Segment = Move | Line | QuadraticBezier | CubicBezier | Arc | EllipticalArc | BezierSpan
