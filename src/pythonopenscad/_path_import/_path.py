"""Public analytic path, source addresses, and boundary records."""

from copy import copy
from dataclasses import dataclass, field, replace
import cmath
import math
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._provenance import SourceLocation, provenance_field
from ._provenance import capture_provenance
from ._analytic import direction_roots, extent_parameters, validate_curve, xy_bounds
from ._curves import (
    Arc, BezierSpan, CubicBezier, EllipticalArc, Line, QuadraticBezier,
    _RotatedCurve, _Rotation,
)

if TYPE_CHECKING:
    from anchorscad_lib.linear import Angle


_AUTO = object()
Curve = Line | QuadraticBezier | CubicBezier | BezierSpan | Arc | EllipticalArc | _RotatedCurve
Side = Literal["left", "right"]
Bounds = tuple[tuple[float, float], tuple[float, float]]


class PathTopologyError(ValueError):
    """The source or offset topology could not be resolved."""


class AzimuthError(ValueError):
    """The requested azimuth solution does not exist on the source."""


class BoundaryAnchorError(LookupError):
    """The addressed parameter is unavailable on this boundary."""

    def __init__(self, address, reason):
        self.address = address
        self.reason = reason
        super().__init__(f"{address!r}: {reason}")


@dataclass(frozen=True)
class SourceAddress:
    segment_id: str
    t: float
    side: Side | None = None

    def __post_init__(self):
        if self.side not in (None, "left", "right"):
            raise ValueError("side must be 'left', 'right', or None")
        if not math.isfinite(self.t):
            raise ValueError("An address parameter must be finite")


@dataclass(frozen=True)
class JoinId:
    incoming: SourceAddress
    outgoing: SourceAddress


@dataclass(frozen=True)
class JoinAddress:
    join_id: JoinId
    t: float

    def __post_init__(self):
        if not math.isfinite(self.t):
            raise ValueError("An address parameter must be finite")


@dataclass(frozen=True)
class Frame:
    """A position, unit tangent, and unit normal in the XY plane."""

    position: complex
    tangent: complex
    normal: complex


@dataclass(frozen=True)
class CurveSpan:
    """A native curve over an increasing interval of the source parameter."""

    curve: Curve
    provenance: SourceLocation | None = provenance_field()
    t_range: tuple[float, float] = (0., 1.)

    def __post_init__(self):
        a, b = self.t_range
        object.__setattr__(self, "t_range", (a, b))
        if not (math.isfinite(a) and math.isfinite(b) and 0 < b - a < math.inf):
            raise ValueError("A curve span needs a finite, increasing parameter interval")
        if not isinstance(self.curve, (Line, QuadraticBezier, CubicBezier,
                                       BezierSpan, Arc, EllipticalArc, _RotatedCurve)):
            raise TypeError("Expected a native analytic curve")
        validate_curve(self.curve)

    def _local(self, t):
        a, b = self.t_range
        return (t - a) / (b - a)

    def _parameter(self, u):
        a, b = self.t_range
        if u == 1:
            return b
        return a + (b - a) * u

    def _frame(self, t, orientation):
        point, derivative = self.curve._sample(np.asarray(self._local(t)), True)
        tangent = complex(derivative / abs(derivative))
        return Frame(complex(point), tangent, -1j * orientation * tangent)

    def _rotated(self, rotation):
        return replace(self, curve=_RotatedCurve.from_curve(self.curve, rotation))

    def _extent_parameters(self, t_range):
        lo, hi = t_range
        return extent_parameters(self.curve, self._local(lo), self._local(hi))


@dataclass(frozen=True)
class SourceSegment:
    id: str
    spans: tuple[CurveSpan, ...]
    provenance: SourceLocation | None = provenance_field()

    def __post_init__(self):
        object.__setattr__(self, "spans", tuple(self.spans))
        if not isinstance(self.id, str) or not self.id or not self.spans:
            raise ValueError("A source segment needs a nonempty ID and at least one span")
        for first, second in zip(self.spans, self.spans[1:]):
            if first.t_range[1] != second.t_range[0]:
                raise ValueError("Source span parameter intervals must meet exactly")

    @classmethod
    def from_curve(cls, id, curve, t_range=(0., 1.), *, provenance=_AUTO):
        if provenance is _AUTO:
            provenance = capture_provenance()
        return cls(id, (CurveSpan(curve, t_range, provenance=provenance),), provenance=provenance)

    @property
    def t_range(self):
        return self.spans[0].t_range[0], self.spans[-1].t_range[1]

    def _select_span(self, t, side):
        lo, hi = self.t_range
        if not lo <= t <= hi or (t == lo and side == "left") or (t == hi and side == "right"):
            raise ValueError(f"Parameter and side outside source segment {self.id!r}")
        for span in self.spans:
            a, b = span.t_range
            if a <= t < b and side != "left":
                return span
            if a < t <= b and (side == "left" or t == hi):
                return span
        raise ValueError(f"Parameter outside source segment {self.id!r}")


@dataclass(frozen=True)
class Contour:
    segments: tuple[SourceSegment, ...]
    provenance: SourceLocation | None = provenance_field()

    def __post_init__(self):
        object.__setattr__(self, "segments", tuple(self.segments))
        if not self.segments:
            raise ValueError("A contour needs at least one source segment")


@dataclass(frozen=True)
class Path:
    contours: tuple[Contour, ...]
    provenance: SourceLocation | None = provenance_field()
    fill_rule: Literal["even_odd", "nonzero"] = "even_odd"
    tolerance: float = 1e-4
    _segments: dict = field(init=False, repr=False, compare=False)
    _orientations: tuple = field(init=False, repr=False, compare=False)
    _region: object = field(init=False, repr=False, compare=False)
    _precision: float = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        from ._topology import source_region

        object.__setattr__(self, "contours", tuple(self.contours))
        if self.fill_rule not in ("even_odd", "nonzero"):
            raise ValueError("fill_rule must be 'even_odd' or 'nonzero'")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        segments = {}
        for index, contour in enumerate(self.contours):
            for segment in contour.segments:
                if segment.id in segments:
                    raise ValueError(f"Duplicate source segment ID {segment.id!r}")
                segments[segment.id] = segment, index
        object.__setattr__(self, "_segments", segments)
        region, orientations, precision = source_region(self)
        object.__setattr__(self, "_region", region)
        object.__setattr__(self, "_orientations", orientations)
        object.__setattr__(self, "_precision", precision)

    def _source(self, segment_id):
        segment, index = self._segments[segment_id]
        return segment, self._orientations[index] or 1

    def frame(self, address: SourceAddress) -> Frame:
        """Evaluate a design anchor even if the segment has no offset boundary."""
        segment, orientation = self._source(address.segment_id)
        span = segment._select_span(address.t, address.side)
        return span._frame(address.t, orientation)

    def azimuth(self, segment_id, angle, *, t_range=None, root=0) -> SourceAddress:
        """Find a directed normal angle in radians in the original source domain."""
        if not math.isfinite(angle):
            raise ValueError("angle must be finite")
        if not isinstance(root, int) or root < 0:
            raise ValueError("root must be a nonnegative integer")
        segment, orientation = self._source(segment_id)
        start, end = segment.t_range if t_range is None else t_range
        lo, hi = sorted((start, end))
        if not segment.t_range[0] <= lo < hi <= segment.t_range[1]:
            raise ValueError("t_range must be a nonempty interval within the source segment")

        reverse = start > end
        reference_side = "left" if reverse else "right"
        reference = self.frame(SourceAddress(segment_id, start, reference_side))
        target = 1j * orientation * reference.normal * cmath.exp(1j * angle)
        spans = reversed(segment.spans) if reverse else segment.spans
        previous_continuum_end = None
        roots = []
        for span in spans:
            a, b = span.t_range
            low, high = max(a, lo), min(b, hi)
            if low >= high:
                continue
            matches = direction_roots(span.curve, target, span._local(low), span._local(high))
            entry, exit = (high, low) if reverse else (low, high)
            if matches is None:
                parameters = [] if previous_continuum_end == entry else [entry]
            else:
                parameters = sorted((span._parameter(u) for u in matches), reverse=reverse)
                parameters = [min(high, max(low, t)) for t in parameters]
                if previous_continuum_end == entry:
                    parameters = [t for t in parameters if t != entry]
            for t in parameters:
                side = "left" if t == b else "right" if t == a else None
                if roots and t == roots[-1].t:
                    continue
                roots.append(SourceAddress(segment_id, t, side))
            previous_continuum_end = exit if matches is None else None

        if root >= len(roots):
            raise AzimuthError(f"Azimuth root {root} does not exist on {segment_id!r}")
        return roots[root]

    def offset(self, distance: float, *, provenance=_AUTO) -> "OffsetBoundary":
        """Return oriented analytic boundary pieces at signed distance from this path."""
        from ._offset import offset_path

        if provenance is _AUTO:
            provenance = capture_provenance()
        return offset_path(self, distance, provenance=provenance)

    def rotated(self, angle: "Angle | float", *, about: complex = 0j) -> "Path":
        """Rotate counterclockwise about an XY point using an Angle or numeric degrees."""
        return self._rotated(_Rotation.about(angle, about))

    def _rotated(self, rotation):
        if rotation.unit == 1 and rotation.translation == 0:
            return self
        contours = tuple(
            replace(contour, segments=tuple(
                replace(segment, spans=tuple(span._rotated(rotation) for span in segment.spans))
                for segment in contour.segments))
            for contour in self.contours
        )
        segments = {segment.id: (segment, index)
                    for index, contour in enumerate(contours) for segment in contour.segments}
        region, precision = self._region.rotated(rotation, self.tolerance)
        # A rigid transform preserves fill and nesting. Keep the original
        # orientations and rotate their existing distance trace with the curves.
        rotated = copy(self)
        object.__setattr__(rotated, "contours", contours)
        object.__setattr__(rotated, "_segments", segments)
        object.__setattr__(rotated, "_region", region)
        object.__setattr__(rotated, "_precision", precision)
        return rotated

    def bounds(self) -> Bounds | None:
        """Return ((min_x, min_y), (max_x, max_y)), or None for an empty path."""
        return xy_bounds(
            span.curve._sample(span._extent_parameters(span.t_range), False)[0]
            for contour in self.contours for segment in contour.segments for span in segment.spans
        )


@dataclass(frozen=True)
class BoundarySample:
    address: SourceAddress | JoinAddress
    frame: Frame


@dataclass(frozen=True)
class BoundaryPiece:
    source_id: str | None
    join_id: JoinId | None
    t_range: tuple[float, float]
    direction: Literal[-1, 1]
    _candidate: object = field(repr=False, compare=False)

    @property
    def traversal_range(self):
        return self.t_range if self.direction == 1 else self.t_range[::-1]

    def address(self, t: float) -> SourceAddress | JoinAddress:
        if not self.t_range[0] <= t <= self.t_range[1]:
            raise ValueError("Parameter outside the boundary piece")
        return self._candidate.address(t)

    def frame(self, t: float) -> Frame:
        self.address(t)
        return self._candidate.frame(t)

    def sample(self, tolerance=1e-4, *, fn=None, fa=None, fs=None) -> tuple[BoundarySample, ...]:
        """Sample in traversal order, using fn or angle/length when supplied."""
        from ._sampling import uniform_parameters, validate_resolution
        from ._topology import trace

        validate_resolution(fn, fa, fs)
        if fn is not None:
            parameters = uniform_parameters(self.traversal_range, 1 if self._candidate.linear else fn)
        elif fa is not None or fs is not None:
            parameters = self._candidate.sampling_parameters(self.traversal_range, fa=fa, fs=fs)
        else:
            if not math.isfinite(tolerance) or tolerance <= 0:
                raise ValueError("tolerance must be finite and positive")
            if isinstance(self._candidate.span.curve, Line):
                parameters = self.traversal_range
            else:
                parameters = trace(self._candidate, self.traversal_range, tolerance)[0]
        return tuple(BoundarySample(self.address(t), self.frame(t)) for t in parameters)


@dataclass(frozen=True)
class OffsetBoundary:
    path: Path
    distance: float
    rings: tuple[tuple[BoundaryPiece, ...], ...]
    provenance: SourceLocation | None = provenance_field()

    def frame(self, address: SourceAddress | JoinAddress) -> Frame:
        if isinstance(address, SourceAddress):
            segment, _ = self.path._source(address.segment_id)
            span = segment._select_span(address.t, address.side)
            matching = [p for ring in self.rings for p in ring if p.source_id == address.segment_id]
            if not matching:
                raise BoundaryAnchorError(address, "segment_disappeared")
            matching = [p for p in matching if p._candidate.span is span]
        else:
            matching = [p for ring in self.rings for p in ring if p.join_id == address.join_id]
            if not matching:
                raise BoundaryAnchorError(address, "join_unavailable")
        for piece in matching:
            if piece.t_range[0] <= address.t <= piece.t_range[1]:
                return piece.frame(address.t)
        raise BoundaryAnchorError(address, "parameter_trimmed")

    def azimuth(self, segment_id, angle, *, t_range=None, root=0) -> SourceAddress:
        address = self.path.azimuth(segment_id, angle, t_range=t_range, root=root)
        self.frame(address)
        return address

    def rotated(self, angle: "Angle | float", *, about: complex = 0j) -> "OffsetBoundary":
        """Rotate the resolved boundary using an Angle or numeric degrees."""
        rotation = _Rotation.about(angle, about)
        path = self.path._rotated(rotation)
        if path is self.path:
            return self

        def rotate_piece(piece):
            candidate = piece._candidate
            if piece.source_id is None:
                span = candidate.span._rotated(rotation)
            else:
                segment, _ = path._source(piece.source_id)
                span = segment._select_span(candidate.span.t_range[0], "right")
            return replace(piece, _candidate=replace(candidate, span=span))

        rings = tuple(tuple(rotate_piece(piece) for piece in ring) for ring in self.rings)
        return replace(self, path=path, rings=rings)

    def bounds(self) -> Bounds | None:
        """Return ((min_x, min_y), (max_x, max_y)), or None for an empty boundary."""
        from ._offset import piece_positions

        lines, batches = [], []
        for ring in self.rings:
            for piece in ring:
                if isinstance(piece._candidate.span.curve, Line):
                    lines.append(piece)
                else:
                    batches.append(piece._candidate.extent_points(piece.t_range))
        if lines:
            batches.append(piece_positions(lines, [piece.t_range for piece in lines]))
        return xy_bounds(batches)

    def sample(self, tolerance=None, *, fn=None, fa=None, fs=None) -> tuple[tuple[tuple[BoundarySample, ...], ...], ...]:
        """Return rings of sampled pieces, including both addresses at each corner."""
        from ._sampling import validate_resolution

        validate_resolution(fn, fa, fs)
        tolerance = self.path.tolerance if tolerance is None else tolerance
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")
        return tuple(
            tuple(piece.sample(tolerance, fn=fn, fa=fa, fs=fs) for piece in ring)
            for ring in self.rings
        )
