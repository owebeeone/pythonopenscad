"""Measure an evaluated model, for use in Python or as JSON."""
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType

import manifold3d as m3d

from .m3dapi import RenderContextManifold
from .materials import _regions

FORMAT = "pythonopenscad-measurements"
FORMAT_VERSION = 1
_NONE = MappingProxyType({})


@dataclass(frozen=True)
class Measurement:
    """The size of a model when it was measured. Lengths are in millimetres.

    ``min`` and ``max`` are opposite corners of the bounding box, and are None
    for an empty model. Solids have a ``volume`` and 2D shapes have an ``area``.
    The other one is None. ``pieces`` counts the disconnected parts, so one
    printed part should have ``pieces == 1``.

    The totals cover printable geometry. ``materials`` measures each named
    material, and ``references`` each nonprinting one, such as an anchor.
    """
    dimensions: int
    min: tuple[float, ...] | None
    max: tuple[float, ...] | None
    volume: float | None
    area: float | None
    pieces: int
    materials: Mapping[str, "Measurement"] = field(default=_NONE, hash=False)
    references: Mapping[str, "Measurement"] = field(default=_NONE, hash=False)

    @property
    def size(self) -> tuple[float, ...]:
        """The extent along each axis."""
        if self.min is None:
            return (0.0,) * self.dimensions
        return tuple(b - a for a, b in zip(self.min, self.max))

    @property
    def center(self) -> tuple[float, ...] | None:
        """The middle of the bounding box, or None for an empty model."""
        if self.min is None:
            return None
        return tuple((a + b) / 2 for a, b in zip(self.min, self.max))

    def to_dict(self) -> dict:
        """Return plain values, rounded to a millionth, that ``json`` can write."""
        def plain(value):
            if isinstance(value, tuple):
                return [plain(v) for v in value]
            # Adding zero turns -0.0 into 0.0.
            return round(value, 6) + 0.0 if isinstance(value, float) else value

        result = {name: plain(getattr(self, name))
                  for name in ("dimensions", "min", "max", "size", "center")}
        measure = "volume" if self.dimensions == 3 else "area"
        result[measure] = plain(getattr(self, measure))
        result["pieces"] = self.pieces
        for name in ("materials", "references"):
            parts = getattr(self, name)
            if parts:
                result[name] = {key: part.to_dict() for key, part in parts.items()}
        return result

    def write_json(self, filename):
        """Write the measurements with their units and format version."""
        data = {"format": FORMAT, "version": FORMAT_VERSION, "units": "mm", **self.to_dict()}
        Path(filename).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                                  encoding="utf-8")

    def __str__(self):
        def number(value):
            # Hide rounding noise, such as -2.7e-16.
            return f"{round(value, 6) + 0.0:.6g}"

        amount = (f"volume {number(self.volume)} mm^3" if self.dimensions == 3
                  else f"area {number(self.area)} mm^2")
        if self.min is None:
            return f"empty, {amount}, pieces 0"
        spans = "  ".join(f"{axis} {number(a)}..{number(b)}"
                          for axis, a, b in zip("xyz", self.min, self.max))
        return f"{spans}  {amount}  pieces {self.pieces}"


def _merged(shapes):
    return sum(shapes[1:], start=shapes[0]) if shapes else None


def _measure_shape(shape, dimensions, materials=_NONE, references=_NONE):
    amount, low, high, pieces = 0.0, None, None, 0
    if shape is not None and not shape.is_empty():
        if dimensions == 3:
            if shape.status() != m3d.Error.NoError:
                raise ValueError(f"Cannot measure an invalid solid: {shape.status()}")
            box, amount = shape.bounding_box(), float(shape.volume())
        else:
            box, amount = shape.bounds(), float(shape.area())
        low = tuple(float(v) for v in box[:dimensions])
        high = tuple(float(v) for v in box[dimensions:])
        pieces = len(shape.decompose())
    return Measurement(dimensions, low, high, amount if dimensions == 3 else None,
                       amount if dimensions == 2 else None, pieces, materials, references)


def measure_regions(regions, dimensions=3):
    """Measure (material name, printable, shape) regions of one model."""
    printable, groups = [], ({}, {})
    for name, physical, shape in regions:
        if physical:
            printable.append(shape)
        if name is not None:
            groups[not physical].setdefault(name, []).append(shape)
    materials, references = (
        MappingProxyType({name: _measure_shape(_merged(shapes), dimensions)
                          for name, shapes in group.items()}) for group in groups)
    return _measure_shape(_merged(printable), dimensions, materials, references)


def measure(model, *, session=None) -> Measurement:
    """Evaluate a 2D or 3D model and measure it. See ``Measurement``."""
    regions, kinds = [], set()
    for material, context in _regions(model, session, exporting=False):
        solid = isinstance(context, RenderContextManifold)
        physical = material is None or material.physical
        shapes = [_merged(context._apply_transforms(context.get_solids))]
        if not physical:
            shapes.append(_merged(context._apply_transforms(context.get_shells)))
        for shape in shapes:
            if shape is not None and not shape.is_empty():
                kinds.add(3 if solid else 2)
                regions.append((material.name if material else None, physical, shape))
    if len(kinds) > 1:
        raise ValueError("Cannot measure 2D shapes and solids together. Measure them separately")
    return measure_regions(regions, *kinds)
