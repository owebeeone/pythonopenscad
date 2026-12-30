# SPDX-License-Identifier: LGPL-2.1-or-later
"""Represent analytic planar paths and convert SVG or DXF geometry into contours.

Canonical source: https://github.com/owebeeone/pythonopenscad-path
The Python OpenSCAD distribution includes the license in pythonopenscad/LICENSE.
"""

from ._provenance import SourceLocation, capture_provenance
from ._curves import Arc, BezierSpan, CubicBezier, EllipticalArc, Line, QuadraticBezier
from ._dxf import dxf_to_contours
from ._factory import PathAddress, PathFactory, PathFactoryApex, PathFactoryLayer, PathFactorySamplingContext
from ._path import (
    AzimuthError, BoundaryAnchorError, BoundaryPiece, BoundarySample, Contour,
    CurveSpan, Frame, JoinAddress, JoinId, OffsetBoundary, Path,
    PathTopologyError, SourceAddress, SourceSegment,
)
from ._svg import svg_to_contours

__all__ = [
    "SourceLocation", "capture_provenance",
    "Arc", "AzimuthError", "BezierSpan", "BoundaryAnchorError", "BoundaryPiece",
    "BoundarySample", "Contour", "CubicBezier", "CurveSpan", "EllipticalArc",
    "Frame", "JoinAddress", "JoinId", "Line", "OffsetBoundary", "Path",
    "PathAddress", "PathFactory", "PathFactoryApex", "PathFactoryLayer", "PathFactorySamplingContext",
    "PathTopologyError", "QuadraticBezier", "SourceAddress", "SourceSegment",
    "dxf_to_contours", "svg_to_contours",
]
