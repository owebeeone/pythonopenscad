"""Measure how far the sides of a PathFactory extrusion are from the factory's outlines.

Call ``factory_deviations()`` on a ``Linear_Extrude`` or ``Rotate_Extrude`` whose
``path=`` is a ``PathFactory``. Printing the report lists the places to fix::

    print(Linear_Extrude(path=factory).factory_deviations(tolerance=0.1))
"""

from dataclasses import dataclass, replace
from itertools import pairwise
import math
from numbers import Real
from typing import Literal

import numpy as np
import shapely

from ._path_import import JoinAddress, SourceAddress

__all__ = ["Deviation", "DeviationReport", "MeshCorner", "SweepSampling"]

_CUTS = (.25, .5, .75)
_PRECISION = .01  # of the tolerance, for the exact outline and for the search
_PRINTED = 20


@dataclass(frozen=True)
class SweepSampling:
    """The settings that chose the layers, and the points along each outline. None is not set."""

    slices: int | None = None
    fn: int | None = None
    fa: float | None = None
    fs: float | None = None
    path_fn: int | None = None
    path_fa: float | None = None
    path_fs: float | None = None

    def __str__(self):
        return ", ".join(f"{key}={value:g}" for key, value in vars(self).items() if value is not None)


@dataclass(frozen=True)
class MeshCorner:
    """A corner of a side triangle, as a place on one of the factory's layers."""

    r: float
    point: tuple[float, float, float]
    addresses: tuple[SourceAddress | JoinAddress, ...]
    boundary: str | None = None
    corner: str | None = None

    def __str__(self):
        names = [f"{kind} {name!r}" for kind, name in (("boundary", self.boundary), ("corner", self.corner)) if name]
        places = " = ".join(map(_describe, self.addresses))
        return f"r={self.r:.6g} {places} ({', '.join(names) or 'unnamed'})"


@dataclass(frozen=True)
class Deviation:
    """The worst place on one contour between two adjacent layers.

    ``point`` is on the model and ``address`` is the place on the factory's
    outline at ``r`` that it is ``distance`` millimetres from. ``side`` says
    whether the model has excess or missing material there.
    """

    distance: float
    side: Literal["excess", "missing"]
    r: float
    position: float
    point: tuple[float, float, float]
    contour: str
    address: SourceAddress | JoinAddress
    between: tuple[float, float]
    triangle: tuple[MeshCorner, MeshCorner, MeshCorner]

    def __str__(self):
        x, y, z = self.point
        return (f"{self.distance:.3g} mm {self.side} at r={self.r:.6g}, position {self.position:.6g}, "
                f"point ({x:.2f}, {y:.2f}, {z:.2f}), contour {self.contour!r}, {_describe(self.address)}\n"
                f"  between r={self.between[0]:.6g} and r={self.between[1]:.6g}, in the triangle\n"
                + "\n".join(f"    {corner}" for corner in self.triangle))


@dataclass(frozen=True)
class DeviationReport:
    """Where a PathFactory extrusion is over ``tolerance`` from its outlines, worst first.

    No deviations means that none was found at the cuts, which are a quarter,
    half and three quarters of the way between layers in ``r``. It does not
    prove that the surface is within tolerance everywhere.
    """

    tolerance: float
    sampling: SweepSampling
    layers: tuple[float, ...]
    deviations: tuple[Deviation, ...]

    def __str__(self):
        count = len(self.deviations)
        found = f"{count or 'No'} deviation{'' if count == 1 else 's'} over {self.tolerance:g} mm"
        head = ", ".join(filter(None, (found, f"{len(self.layers)} layers", str(self.sampling))))
        lines = [head, *map(str, self.deviations[:_PRINTED])]
        if count > _PRINTED:
            lines.append(f"and {count - _PRINTED} smaller ones in .deviations")
        return "\n".join(lines)


def _describe(address):
    if isinstance(address, JoinAddress):
        join = address.join_id
        return f"join {join.incoming.segment_id!r} to {join.outgoing.segment_id!r} t={address.t:.4g}"
    return f"segment {address.segment_id!r} t={address.t:.4g}"


def _address_at(edge, fraction):
    first, last = (sample.address for sample in edge)
    if fraction <= 0. or fraction >= 1.:
        return last if fraction >= 1. else first
    t = first.t + fraction * (last.t - first.t)
    return SourceAddress(first.segment_id, t) if isinstance(first, SourceAddress) else replace(first, t=t)


def _project(points, segments):
    """The closest fraction along each paired segment, and the distance to it."""
    a, side = segments[:, 0], segments[:, 1] - segments[:, 0]
    length = np.sum(side**2, axis=1)
    fraction = np.clip(np.sum((points - a) * side, axis=1) / np.where(length, length, 1.), 0., 1.)
    return fraction, np.linalg.norm(a + fraction[:, None] * side - points, axis=1)


def _farthest(source, target, floor, slack):
    """Find the point of the source segments that is farthest from the target segments.

    Returns the distance, source index, fraction along it, and target index.
    The distance is within slack of the maximum when that exceeds floor.
    """
    tree = shapely.STRtree(shapely.linestrings(target))

    def nearest(points):
        found, distance = tree.query_nearest(shapely.points(points), all_matches=False, return_distance=True)
        return found[1], distance

    index, lo, hi = np.arange(len(source)), np.zeros(len(source)), np.ones(len(source))
    (near_lo, d_lo), (near_hi, d_hi) = nearest(source[:, 0]), nearest(source[:, 1])
    top = int(d_lo.argmax())
    best = d_lo[top], top, 0., near_lo[top]
    lengths = np.linalg.norm(source[:, 1] - source[:, 0], axis=1)

    def at(index, fraction):
        return source[index, 0] + fraction[:, None] * (source[index, 1] - source[index, 0])

    while True:
        top = int(d_hi.argmax())
        if d_hi[top] > best[0]:
            best = d_hi[top], index[top], hi[top], near_hi[top]
        # The distance to one segment is convex, so its ends bound the distance
        # between them. Distance also cannot change faster than position.
        a, b = at(index, lo), at(index, hi)
        bound = np.minimum.reduce((np.maximum(d_lo, _project(b, target[near_lo])[1]),
                                   np.maximum(d_hi, _project(a, target[near_hi])[1]),
                                   (d_lo + d_hi + lengths[index] * (hi - lo)) / 2))
        keep = bound > max(best[0], floor) + slack
        if not keep.any():
            return float(best[0]), int(best[1]), float(best[2]), int(best[3])
        index, lo, hi, near_lo, near_hi, d_lo, d_hi = (
            values[keep] for values in (index, lo, hi, near_lo, near_hi, d_lo, d_hi))
        mid = (lo + hi) / 2
        near, d = nearest(at(index, mid))
        index, lo, hi = np.tile(index, 2), np.concatenate((lo, mid)), np.concatenate((mid, hi))
        near_lo, near_hi = np.concatenate((near_lo, near)), np.concatenate((near, near_hi))
        d_lo, d_hi = np.concatenate((d_lo, d)), np.concatenate((d, d_hi))


def _inside(point, segments):
    a, b = segments[:, 0], segments[:, 1]
    crossing = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    a, b = a[crossing], b[crossing]
    x = a[:, 0] + (point[1] - a[:, 1]) / (b[:, 1] - a[:, 1]) * (b[:, 0] - a[:, 0])
    return np.count_nonzero(x > point[0]) % 2 == 1


def _closed(ring):
    return np.stack((ring, np.roll(ring, -1, axis=0)), axis=1)


class _Plane:
    """Millimetre coordinates in the plane of a placed outline."""

    def __init__(self, placement):
        self.placement = placement
        u, v, self.origin = placement.T
        self.normal = np.cross(u, v)
        self.normal /= np.linalg.norm(self.normal)
        e = u / np.linalg.norm(u)
        self.basis = np.column_stack((e, np.cross(self.normal, e)))

    def outline(self, xy):
        return xy @ self.placement[:, :2].T @ self.basis

    def cut(self, triangles, upper):
        """Cut each triangle that joins two layers on either side of the plane."""
        height = (triangles - self.origin) @ self.normal
        alone = np.where(upper.sum(1) == 1, upper.argmax(1), (~upper).argmax(1))
        rows = np.arange(len(triangles))
        tip, h = triangles[rows, alone], height[rows, alone]
        ends = []
        for other in ((alone + 1) % 3, (alone + 2) % 3):
            fraction = h / (h - height[rows, other])
            ends.append(tip + fraction[:, None] * (triangles[rows, other] - tip))
        return (np.stack(ends, axis=1) - self.origin) @ self.basis

    def point(self, xy):
        return tuple(map(float, self.origin + self.basis @ xy))


def _holes(layer):
    """Names of the contours that bound the material from inside."""
    rings = {name: _closed(np.asarray(ring)) for name, ring in layer.contours.items()}
    return {name for name, ring in rings.items()
            if sum(_inside(ring[0, 0], other) for key, other in rings.items() if key != name) % 2}


def _corner(loft, name, layer, local, point):
    if loft.loop and layer == len(loft.layers):
        layer = len(loft.parameters) - 1
        local = (local + loft.seam_shifts[name]) % len(loft.rings[layer][name][0].outline)
    ring, named = loft.rings[layer][name]
    corners = loft.corners(layer, name)
    return MeshCorner(loft.parameters[layer], tuple(map(float, point)), tuple(ring.incident[local]),
                      next((key for key, i in named.items() if i == local), None),
                      next((key for key, i in corners.items() if i == local), None))


def _worst(model, outline, floor, slack):
    """Compare closed sets of segments both ways.

    Returns the distance, the model segment and point, the outline segment and
    fraction, and whether the model encloses more than the outline there.
    """
    ahead, back = _farthest(model, outline, floor, slack), _farthest(outline, model, floor, slack)
    if ahead[0] >= back[0]:
        distance, i, fraction, j = ahead
        point = model[i, 0] + fraction * (model[i, 1] - model[i, 0])
        return distance, i, point, j, float(_project(point[None], outline[j:j + 1])[0][0]), not _inside(point, outline)
    distance, j, fraction, i = back
    true = outline[j, 0] + fraction * (outline[j, 1] - outline[j, 0])
    along = _project(true[None], model[i:i + 1])[0][0]
    return distance, i, model[i, 0] + along * (model[i, 1] - model[i, 0]), j, fraction, _inside(true, model)


def measure_deviations(loft, tolerance, sampling):
    """Compare the joined sides of a factory loft with its outlines between layers."""
    if not isinstance(tolerance, Real) or isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be a positive number of millimetres")
    tolerance = float(tolerance)
    if loft.layers is None:
        raise ValueError("factory_deviations() does not support a PathFactory that starts or ends at an apex")
    loft.build()  # An extrusion that cannot be built has no sides to measure.

    holes = _holes(loft.layers[0])
    count = len(loft.layers)
    meshes = {name: loft.sides(name) for name in loft.layers[0].contours}
    starts = {name: 0 for name in meshes}
    found = []
    for lower, upper in pairwise(range(count + loft.loop)):
        a, b = loft.parameters[lower], loft.parameters[upper]
        ends = loft.samples[lower].position, loft.samples[upper].position
        cuts = []
        if ends[0] != ends[1]:
            for fraction in _CUTS:
                r = a + fraction * (b - a)
                sample = loft.evaluate(r)
                if not min(ends) < sample.position < max(ends):
                    raise ValueError(f"PathFactory position at r={r:.6g} must be between those of its "
                                     f"layers at r={a:.6g} and r={b:.6g}")
                cuts.append((r, sample, loft.outlines(sample, tolerance * _PRECISION), _Plane(sample.placement)))
                if cuts[-1][2].keys() != meshes.keys():
                    raise ValueError(f"PathFactory contour names change at r={r:.6g}")
        for name, (vertices, faces, offsets) in meshes.items():
            rings = [lower, upper % count]
            size = sum(offsets[i + 1] - offsets[i] for i in rings)
            strip = faces[starts[name]:starts[name] + size]
            starts[name] += size
            if not cuts:
                continue  # A flat ledge has nothing between its layers.
            triangles = vertices[strip]
            above = (strip >= offsets[rings[1]]) & (strip < offsets[rings[1] + 1])
            worst = None
            for r, sample, outlines, plane in cuts:
                ring = outlines[name]
                segments, outline = plane.cut(triangles, above), _closed(plane.outline(ring.outline))
                result = _worst(segments, outline, tolerance, tolerance * _PRECISION)
                if result[0] > max(tolerance, worst[0][0] if worst else 0.):
                    worst = result, r, sample.position, ring, plane
            if worst is None:
                continue
            (distance, face, point, edge, along, larger), r, position, ring, plane = worst
            corners = tuple(
                _corner(loft, name, upper if above[face, k] else lower,
                        int(strip[face, k] - offsets[rings[int(above[face, k])]]), triangles[face, k])
                for k in range(3))
            found.append(Deviation(distance, "excess" if larger != (name in holes) else "missing", r, float(position),
                                   plane.point(point), name, _address_at(ring.edges[edge], along), (a, b), corners))
    found.sort(key=lambda item: (-item.distance, item.r, item.contour))
    return DeviationReport(tolerance, sampling, tuple(loft.parameters), tuple(found))
