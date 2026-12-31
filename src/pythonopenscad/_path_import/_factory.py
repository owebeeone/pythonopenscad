"""Analytic outlines and derivatives along a variable sweep."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Literal

from ._provenance import SourceLocation, provenance_field
from ._path import JoinAddress, OffsetBoundary, Path, SourceAddress


PathAddress = SourceAddress | JoinAddress


@dataclass(frozen=True)
class PathFactorySamplingContext:
    """Sweep settings for selecting extra sections in normalized parameter space."""

    extent: float
    mode: Literal["linear", "rotational"]
    tolerance: float
    twist: float = 0.
    scale: tuple[float, float] = (1., 1.)
    slices: int | None = None
    fn: int | None = None
    fa: float | None = None
    fs: float | None = None
    path_fn: int | None = None
    path_fa: float | None = None
    path_fs: float | None = None

    def __post_init__(self):
        from ._sampling import validate_resolution

        validate_resolution(self.path_fn, self.path_fa, self.path_fs)
        if self.mode not in ("linear", "rotational"):
            raise ValueError("PathFactory sampling mode must be linear or rotational")
        if not math.isfinite(self.extent) or self.extent == 0 or not math.isfinite(self.twist):
            raise ValueError("PathFactory sampling needs a finite nonzero extent and finite twist")
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("PathFactory sampling tolerance must be finite and positive")
        x, y = self.scale
        if not all(math.isfinite(value) and value > 0 for value in (x, y)):
            raise ValueError("PathFactory sampling scale must contain two positive finite factors")
        if self.slices is not None and self.slices < 1:
            raise ValueError("PathFactory sampling slices must be positive")
        object.__setattr__(self, "scale", (x, y))


@dataclass(frozen=True)
class PathFactoryApex:
    """A sweep endpoint at a physical height or angle and a local XY point."""

    position: float
    point: complex
    provenance: SourceLocation | None = provenance_field()

    def __post_init__(self):
        point = complex(self.point)
        if not all(map(math.isfinite, (self.position, point.real, point.imag))):
            raise ValueError("PathFactory apex position and point must be finite")
        object.__setattr__(self, "position", float(self.position))
        object.__setattr__(self, "point", point)


@dataclass(frozen=True)
class PathFactoryLayer:
    """A planar outline at physical height or angle, with optional ring selectors."""

    position: float
    outline: Path | OffsetBoundary
    provenance: SourceLocation | None = provenance_field()
    contours: Mapping[str, PathAddress] = field(default_factory=dict)

    def __post_init__(self):
        if not math.isfinite(self.position):
            raise ValueError("PathFactory layer position must be finite")
        if not isinstance(self.outline, (Path, OffsetBoundary)):
            raise TypeError("PathFactory layer outline must be a Path or OffsetBoundary")
        selectors = dict(self.contours)
        if any(not isinstance(name, str) or not name or not isinstance(address, (SourceAddress, JoinAddress))
               for name, address in selectors.items()):
            raise ValueError("PathFactory contours need nonempty names and analytic addresses")
        object.__setattr__(self, "position", float(self.position))
        object.__setattr__(self, "contours", MappingProxyType(selectors))


class PathFactory(ABC):
    """Supply analytic sections along a normalized sweep parameter r in [0, 1]."""

    @abstractmethod
    def samples(self) -> Iterable[float]:
        """Yield the ordered render parameters, including 0 and 1."""

    @abstractmethod
    def layer(self, r: float) -> PathFactoryLayer | PathFactoryApex:
        """Evaluate a section at any r, or an apex at r=0 or r=1."""

    @abstractmethod
    def derivative(self, r: float, address: PathAddress) -> tuple[float, float, float] | None:
        """Return exact (dx/dr, dy/dr, dposition/dr) at a fixed address, or None.

        At an apex this is the one-sided limit at the address before collapse.
        """

    def apex_tangent(self, r: float, address: PathAddress) -> complex | None:
        """Return the limiting local XY tangent in ring traversal order, or None.

        The address belongs to the entering or leaving contour. The renderer
        can query interior source parameters to shade individual fan faces.
        """
        return None

    def boundaries(self, r: float) -> Mapping[str, PathAddress]:
        """Map stable feature names to addresses to pin between sampled layers."""
        return {}

    def corners(self, r: float) -> Mapping[str, PathAddress]:
        """Map names to the addresses of corners that begin or end along the sweep.

        Where only one of two adjacent layers has a name, the other layer gets
        a point beside that corner. Without it, the corner joins to the nearest
        existing points, which can leave long thin triangles. Corners are not
        pinned, so they may move past the features named by boundaries().
        """
        return {}

    def additional_samples(self, context: PathFactorySamplingContext) -> Iterable[float]:
        """Suggest additional parameters for the sweep settings."""
        return ()

    def parameters(self, context: PathFactorySamplingContext | None = None) -> tuple[float, ...]:
        """Return a validated snapshot of the factory's sampling schedule."""
        samples = tuple(float(value) for value in self.samples())
        if (len(samples) < 2 or samples[0] != 0. or samples[-1] != 1.
                or not all(map(math.isfinite, samples))
                or any(a >= b for a, b in zip(samples, samples[1:]))):
            raise ValueError("PathFactory samples must strictly increase from 0 to 1")
        if context is None:
            return samples
        extra = tuple(float(value) for value in self.additional_samples(context))
        if any(not 0. <= value <= 1. for value in extra):
            raise ValueError("Additional PathFactory samples must be finite and within [0, 1]")
        return tuple(sorted(set(samples).union(extra)))
