"""Open analytic offset curves for profiled extrusions."""

from dataclasses import dataclass, field
import math
from numbers import Integral

import numpy as np


_AUTO = object()


@dataclass(frozen=True, init=False)
class ExtrusionProfile:
    """Ordered SourceSegments in (outward offset, physical height or degrees).

    Source addresses use the supplied span domains, even with reverse=True.
    segment_fn maps selected segment IDs to their subdivision counts.
    """

    segments: tuple
    segment_fn: tuple
    reverse: bool
    join: str
    miter_limit: float
    provenance: object = field(repr=False, compare=False)

    def __init__(self, segments, *, segment_fn=None, reverse=False, join="round", miter_limit=2.,
                 provenance=_AUTO):
        import pythonopenscad_path as path
        from pythonopenscad_path import SourceSegment

        if provenance is _AUTO:
            provenance = path.capture_provenance() if hasattr(path, "capture_provenance") else None
        object.__setattr__(self, "provenance", provenance)

        segments = tuple(segments)
        counts = {} if segment_fn is None else dict(segment_fn)
        if not segments or any(not isinstance(segment, SourceSegment) for segment in segments):
            raise TypeError("ExtrusionProfile needs an ordered sequence of SourceSegments")
        names = {segment.id for segment in segments}
        if len(names) != len(segments) or not counts.keys() <= names:
            raise ValueError("Profile segment IDs must be unique and subdivision keys must refer to them")
        if join not in ("round", "miter", "square"):
            raise ValueError("Outline join must be round, miter, or square")
        if not math.isfinite(miter_limit) or miter_limit < 2:
            raise ValueError("Profile miter limit must be finite and at least 2")
        for value in counts.values():
            positive_subdivisions(value)
        spans = [span for segment in segments for span in segment.spans]
        for first, following in zip(spans, spans[1:]):
            a, b = first.curve.evaluate(1.), following.curve.evaluate(0.)
            if not np.allclose(a, b, rtol=1e-12, atol=1e-10):
                raise ValueError("ExtrusionProfile segments must form one connected open chain")
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "segment_fn", tuple(counts.items()))
        object.__setattr__(self, "reverse", bool(reverse))
        object.__setattr__(self, "join", join)
        object.__setattr__(self, "miter_limit", float(miter_limit))

    def frame(self, address):
        """Return (XY position, XY derivative) at a one-sided SourceAddress.

        The derivative is taken in the original source parameter, with X the
        offset and Y the physical sweep coordinate.
        """
        segment = next((segment for segment in self.segments if segment.id == address.segment_id), None)
        if segment is None:
            raise ValueError(f"Unknown extrusion profile segment {address.segment_id!r}")
        for span in segment.spans:
            lo, hi = span.t_range
            if (lo < address.t < hi
                    or address.t == lo and address.side != "left"
                    or address.t == hi and (address.side == "left"
                                            or address.side is None and hi == segment.t_range[1])):
                position, derivative = span.curve.evaluate((address.t - lo) / (hi - lo),
                                                           direction="derivative")
                return position, derivative / (hi - lo)
        raise ValueError(f"Parameter or side outside extrusion profile segment {address.segment_id!r}")

    def endpoints(self):
        first = self.segments[0].spans[0].curve.evaluate(0.)
        last = self.segments[-1].spans[-1].curve.evaluate(1.)
        return (last, first) if self.reverse else (first, last)


def positive_subdivisions(value):
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
        raise ValueError("Profile subdivision counts must be positive integers")
    return int(value)


def positive_sampling_limit(value):
    number = float(value)
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        raise ValueError("Angle and length sampling settings must be finite and positive")
    return number


def open_profile(value):
    if not isinstance(value, ExtrusionProfile):
        raise TypeError("profile= requires an ExtrusionProfile of open SourceSegments")
    return value


@dataclass(frozen=True)
class _ProfileStrip:
    """One sampled interval and its exact one-sided endpoint derivatives."""

    start: np.ndarray
    end: np.ndarray
    start_derivative: np.ndarray
    end_derivative: np.ndarray


def _refine_interval(curve, a, b, start, end, max_step):
    if abs(start - end) <= max_step * (1 + 1e-10):
        return [b]
    count = math.ceil(abs(start - end) / max_step - 1e-10)
    samples = np.linspace(a, b, count + 1)
    positions = curve.evaluate(samples)[:, 1]
    return [parameter
            for lo, hi, p, q in zip(samples, samples[1:], positions, positions[1:])
            for parameter in _refine_interval(curve, lo, hi, p, q, max_step)]


def _sample_profile(profile, profile_fn, fn, max_step, *, fa=None, fs=None):
    from pythonopenscad_path import Line
    from shapely import LineString

    overrides = dict(profile.segment_fn)
    strips = []
    segments = reversed(profile.segments) if profile.reverse else profile.segments
    for segment in segments:
        spans = reversed(segment.spans) if profile.reverse else segment.spans
        count = overrides.get(segment.id, profile_fn)
        split_controls = count is None and (fa is not None or fs is not None)
        if not split_controls and count is None and fn and fn > 0:
            count = fn
        for span in spans:
            if split_controls:
                samples = span.curve.sample_parameters(fa=fa, fs=fs)
            else:
                divisions = (overrides.get(segment.id, 1) if isinstance(span.curve, Line)
                             else (count or 16))
                samples = np.linspace(0., 1., divisions + 1)
            if profile.reverse:
                samples = samples[::-1]
            points = span.curve.evaluate(samples)
            refined = [samples[0]]
            for a, b, start, end in zip(samples, samples[1:], points, points[1:]):
                refined.extend(_refine_interval(span.curve, a, b, start[1], end[1], max_step))
            points, derivatives = span.curve.evaluate(refined, direction="derivative")
            if profile.reverse:
                derivatives = -derivatives
            strips.extend(_ProfileStrip(a, b, da, db)
                          for a, b, da, db in zip(points, points[1:], derivatives, derivatives[1:]))
    points = np.array([*(strip.start for strip in strips), strips[-1].end])
    if not np.isfinite(points).all() or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 1e-12):
        raise ValueError("Extrusion profile contains duplicate or nonfinite samples")
    if not LineString(points).is_simple:
        raise ValueError("Extrusion profile retraces or crosses itself")
    return strips


class _DefaultExtent(float):
    """Distinguish omitted extent from explicitly supplying the same number."""


def extrusion_extent(value):
    return value if isinstance(value, _DefaultExtent) else float(value)


def resolve_extent(value, profile, rotational):
    if profile is None:
        return float(value) if isinstance(value, _DefaultExtent) else value
    start, end = profile.endpoints()
    extent = float(end[1])
    if not math.isclose(start[1], 0., abs_tol=1e-9) or not math.isfinite(extent) or abs(extent) <= 1e-9:
        raise ValueError("Extrusion profile must start at zero and end at a finite nonzero extent")
    if rotational:
        if abs(extent) > 360 + 1e-9:
            raise ValueError("Rotational extrusion profile cannot exceed one turn")
        if math.isclose(abs(extent), 360., rel_tol=0, abs_tol=1e-9):
            extent = math.copysign(360., extent)
    if value is not None and not isinstance(value, _DefaultExtent):
        if not math.isclose(extent, value, abs_tol=1e-9, rel_tol=0):
            raise ValueError("Profile endpoint conflicts with explicit height or angle")
    return extent
