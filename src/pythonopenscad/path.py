"""Public path primitives shared by model authors and extrusion backends.

The bundled converter supplies planar curves even without the optional
analytic package. Never mix its curve types with a standalone Path.
"""

try:
    import pythonopenscad_path as _native
except ModuleNotFoundError as error:
    if error.name != "pythonopenscad_path":
        raise
    _native = None


if hasattr(_native, "Path"):
    from pythonopenscad_path import (
        Arc, AzimuthError, BezierSpan, BoundaryAnchorError, BoundaryPiece,
        BoundarySample, Contour, CubicBezier, CurveSpan, EllipticalArc, Frame,
        JoinAddress, JoinId, Line, OffsetBoundary, Path, PathTopologyError,
        QuadraticBezier, SourceAddress, SourceSegment, dxf_to_contours,
        svg_to_contours,
    )
else:
    from ._path_import import dxf_to_contours, svg_to_contours
    from ._path_import._curves import Arc, BezierSpan, CubicBezier, EllipticalArc, Line, QuadraticBezier


def supports_extrusion():
    """Whether the installed backend supports analytic paths, profiles and factories."""
    if not hasattr(_native, "PathFactorySamplingContext"):
        return False
    try:
        from pythonopenscad_lofter import loft_rings, loft_solid
    except ImportError:
        return False
    return callable(loft_rings) and callable(loft_solid)


__all__ = [
    "Arc", "BezierSpan", "CubicBezier", "EllipticalArc", "Line", "QuadraticBezier",
    "dxf_to_contours", "svg_to_contours", "supports_extrusion",
]

if hasattr(_native, "Path"):
    __all__ += [
        "AzimuthError", "BoundaryAnchorError", "BoundaryPiece", "BoundarySample",
        "Contour", "CurveSpan", "Frame", "JoinAddress", "JoinId", "OffsetBoundary",
        "Path", "PathTopologyError", "SourceAddress", "SourceSegment",
    ]
    # Older analytic installations may predate factories or provenance.
    for _name in ("PathAddress", "PathFactory", "PathFactoryApex", "PathFactoryLayer",
                  "PathFactorySamplingContext", "SourceLocation", "capture_provenance"):
        if hasattr(_native, _name):
            globals()[_name] = getattr(_native, _name)
            __all__.append(_name)
