"""Choose render layers without changing a factory's required parameters."""

from bisect import bisect_right
from functools import cache, cached_property, lru_cache
from itertools import pairwise
import math

import numpy as np

from ._path_import._offset import piece_positions
from ._profiled_extrude import _placements
from .modifier import get_fragments_from_fn_fa_fs


_MAX_DEPTH = 20
_MAX_ADDED_LAYERS = 4096


@lru_cache
def _domain_probes(lo, hi):
    return tuple(np.linspace(lo, hi, 5).tolist())


class _TrackKeys:
    """Names for the probe points of an outline: source span and parameter."""

    def __init__(self, spans):
        self.parameters = []
        self.names = []
        for key, domain, (lo, hi) in spans:
            # Probe stable parameters in the original span domain,
            # including trim endpoints when they still match.
            values = (lo, *(t for t in _domain_probes(*domain) if lo < t < hi), hi)
            self.parameters.append(values)
            self.names.extend((key, t) for t in values)

    @cached_property
    def index(self):
        return {name: i for i, name in enumerate(self.names)}


# Successive layers usually keep the same spans, so they share one instance.
_track_keys = lru_cache(maxsize=16)(_TrackKeys)


class _Probe:
    def __init__(self, layer, boundary, position, placement, rotation):
        self.layer = layer
        self.boundary = boundary
        self.position = position
        self.placement = placement
        self.rotation = rotation
        if boundary is None:
            point = layer.point
            self.bounds = ((point.real, point.imag), (point.real, point.imag))
        else:
            self.bounds = boundary.bounds()
            if self.bounds is None:
                raise ValueError("PathFactory layers need nonempty closed outlines")

    def place(self, xy):
        return xy @ self.placement[:, :2].T + self.placement[:, 2]

    @cached_property
    def corners(self):
        (xmin, ymin), (xmax, ymax) = self.bounds
        return self.place(np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]))

    @cached_property
    def tracks(self):
        pieces = [piece for ring in self.boundary.rings for piece in ring]
        spans = []
        for piece in pieces:
            if piece.source_id is None:
                spans.append((piece.join_id, (0., 1.), piece.t_range))
            else:
                domain = piece._candidate.span.t_range
                spans.append(((piece.source_id, *domain), domain, piece.t_range))
        keys = _track_keys(tuple(spans))
        points = piece_positions(pieces, keys.parameters)
        return keys, self.place(np.column_stack((points.real, points.imag)))


def _placed_deviation(first, probe, last, r_fraction):
    step = last.position - first.position
    fraction = np.clip((probe.position - first.position) / step, 0., 1.) if step else r_fraction
    # An apex is the common end of every track. If source correspondence
    # is unavailable, use the sampled section envelopes as an error proxy.
    regular = [layer.tracks for layer in (first, probe, last) if layer.boundary is not None]
    # Layers usually keep the same spans, so their points already line up.
    aligned = len({id(keys) for keys, _ in regular}) == 1
    shared = aligned or regular and tuple(set.intersection(*(set(keys.index) for keys, _ in regular)))
    if shared:
        def points(layer):
            if layer.boundary is None:
                return layer.corners[0]
            keys, points = layer.tracks
            return points if aligned else points[[keys.index[name] for name in shared]]

        a, q, b = (points(layer) for layer in (first, probe, last))
    else:
        a, q, b = first.corners, probe.corners, last.corners
    error = (q - a) - fraction * (b - a)
    return np.max(np.linalg.norm(error, axis=-1))


def _uniform_parameters(parameters, slices):
    if slices is None:
        return parameters
    extra = []
    for r in np.linspace(0., 1., slices + 1)[1:-1]:
        i = bisect_right(parameters, r)
        if all(abs(r - s) > 4 * math.ulp(r) for s in parameters[i - 1:i + 1]):
            extra.append(float(r))
    return tuple(sorted((*parameters, *extra)))


def sweep_samples(factory, evaluate, extent, *, rotational, center, twist, scale, slices, fn, fa, fs,
                  path_sampling):
    """Return the refined r, evaluated factory sections, and their resolved outlines."""
    from .path import PathFactorySamplingContext

    if any(value is not None and (not math.isfinite(value) or value <= 0) for value in (fa, fs)):
        raise ValueError("PathFactory extrusion needs positive finite $fa and $fs")

    @cache
    def at(r):
        layer, boundary = evaluate(r)
        if boundary is None and r not in (0., 1.):
            raise ValueError("A PathFactory apex is only valid at a sweep endpoint")
        position = 0. if r == 0. else extent if r == 1. else layer.position
        placement, rotation = _placements(np.array([position]), extent, center, twist, scale, rotational)
        return _Probe(layer, boundary, position, placement[0], rotation[0])

    first, last = at(0.), at(1.)
    apex_sweep = first.boundary is None or last.boundary is None

    def checked(r):
        probe = at(r)
        if apex_sweep and probe.boundary is not None and len(probe.boundary.rings) != 1:
            raise ValueError("A PathFactory apex sweep requires exactly one contour per regular section")
        return probe

    if abs(first.layer.position) > 1e-9 or not math.isclose(last.layer.position, extent, abs_tol=1e-9, rel_tol=0):
        raise ValueError("PathFactory sweep endpoints changed")
    if rotational and abs(extent) == 360. and apex_sweep:
        raise ValueError("A full-turn PathFactory rotation cannot end or start at an apex")
    reference = [checked(0.), checked(1.)]
    if all(probe.boundary is None for probe in reference):
        reference.append(checked(.5))
    tolerance = min(probe.boundary.path.tolerance for probe in reference if probe.boundary is not None)
    if rotational:
        radius = max(abs(x) for probe in reference for x, _ in probe.bounds)
        rate = 1.
        angle_step = min(45., 360. / get_fragments_from_fn_fa_fs(radius, fn, fa, fs))
    elif twist:
        radius = max(math.hypot(*corner) for probe in reference for corner in probe.bounds) * max(1., *scale)
        rate = abs(twist / extent)
        segments = slices or (fn if fn is not None and fn > 0 else 16)
        angle_step = min(45., abs(twist) / segments)
    else:
        radius, rate, angle_step = 0., 0., 0.
    # Use the existing angular tessellation resolution to set a world-space
    # chord-error floor for rotating points. Straight sweeps use path tolerance.
    tolerance = max(tolerance, 2 * radius * math.sin(math.radians(angle_step) / 4)**2)
    context = PathFactorySamplingContext(
        extent=extent, mode="rotational" if rotational else "linear", tolerance=tolerance,
        twist=twist, scale=tuple(scale), slices=slices, fn=fn, fa=fa, fs=fs,
        path_fn=path_sampling.get("fn"), path_fa=path_sampling.get("fa"), path_fs=path_sampling.get("fs"),
    )
    requested = _uniform_parameters(factory.parameters(context), slices)
    if all(checked(r).boundary is None for r in requested):
        raise ValueError("A PathFactory apex sweep needs at least one regular section")
    added = 0
    # Ignore arithmetic noise when a probe lands on the configured bound.
    error_limit = tolerance * (1 + 1e-10)

    def refine(lo, hi, depth=0):
        nonlocal added
        a, b = checked(lo), checked(hi)
        step = hi - lo
        angular_limit = angle_step * (1 + 1e-12)
        deviates = rate * abs(b.position - a.position) > angular_limit
        if not deviates:
            for fraction in (.5, .25, .75):
                probe = checked(lo + fraction * step)
                angular_span = max(abs(probe.position - a.position), abs(b.position - probe.position))
                if rate * angular_span > angular_limit or _placed_deviation(a, probe, b, fraction) > error_limit:
                    deviates = True
                    break
        if not deviates:
            if (a.position == b.position and a.boundary is not None and b.boundary is not None
                    and a.boundary.path.contours == b.boundary.path.contours
                    and a.boundary.rings == b.boundary.rings and a.boundary.distance == b.boundary.distance):
                raise ValueError("PathFactory has coincident layers with identical outlines")
            yield hi
            return
        mid = lo + .5 * step
        if depth == _MAX_DEPTH or added == _MAX_ADDED_LAYERS or not lo < mid < hi:
            raise ValueError(
                f"PathFactory could not refine sweep interval [{lo:.12g}, {hi:.12g}] "
                "within the sampling limits; check for discontinuities or an overly tight tolerance"
            )
        added += 1
        yield from refine(lo, mid, depth + 1)
        yield from refine(mid, hi, depth + 1)

    parameters = (requested[0], *(r for lo, hi in pairwise(requested) for r in refine(lo, hi)))
    return parameters, [at(r) for r in parameters]
