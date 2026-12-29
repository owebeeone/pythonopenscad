"""Read DXF model-space outlines and resolve them with even-odd filling."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
import math
from pathlib import Path

from ._curves import (
    IDENTITY, Arc, BezierSpan, CubicBezier, EllipticalArc, Line, QuadraticBezier, Segment,
)
from ._dxf_spline import _Spline, read_spline, read_spline_data
from ._geometry import GRID, MAX_COORDINATE, _CurveTrace, contours_in_units, filled_paths

_PLANE_TOLERANCE = 1e-9
_MAX_BLOCK_DEPTH = 32
_MAX_BLOCK_INSTANCES = 10_000
_NEIGHBOR_OFFSETS = tuple(product((-1, 0, 1), repeat=2))


@dataclass(frozen=True)
class _Entity:
    handle: str | None
    source_index: int
    layer: str
    kind: str
    segments: tuple[Segment, ...]
    closed: bool
    spline: _Spline | None = None
    insert_handles: tuple[str, ...] = ()
    associated_handles: tuple[str, ...] = ()
    boundary_index: int | None = None

    def label(self):
        label = f"{self.kind} handle={self.handle!r} layer={self.layer!r}"
        if self.boundary_index is not None:
            label += f" boundary={self.boundary_index}"
        if self.insert_handles:
            label += f" through INSERT {self.insert_handles}"
        return label


def _xy(point):
    x, y, z = point
    if not (abs(x) <= MAX_COORDINATE and abs(y) <= MAX_COORDINATE):
        raise ValueError(f"DXF coordinates must be within ±{MAX_COORDINATE} drawing units")
    if not abs(z) <= _PLANE_TOLERANCE:
        raise ValueError("DXF profiles must lie in the world XY plane at Z=0")
    return complex(x, y)


def _xy_extrusion(entity):
    x, y, z = entity.dxf.extrusion
    if (not math.isfinite(z) or z == 0 or not abs(x) <= abs(z) * _PLANE_TOLERANCE
            or not abs(y) <= abs(z) * _PLANE_TOLERANCE):
        raise ValueError("DXF profiles require extrusion parallel to the world Z axis")


def _bulge_edge(start, end, bulge):
    bulge = float(bulge)
    if bulge == 0:
        return Line(start, end)
    if start == end or not math.isfinite(bulge):
        raise ValueError("Invalid DXF polyline bulge")
    magnitude = abs(bulge)
    # tan(sweep / 4) = bulge; this form avoids squaring a large bulge.
    radius = (abs(end - start) / 4) * (magnitude + 1 / magnitude)
    if not math.isfinite(radius):
        raise ValueError("DXF polyline bulge exceeds numeric range")
    return Arc(start, end, complex(radius, radius), 0., magnitude > 1, bulge > 0)


def _polyline_segments(entity):
    kind = entity.dxftype()
    if kind == "POLYLINE" and (not entity.is_2d_polyline or entity.dxf.flags & 6):
        raise ValueError("Only unfitted 2D DXF POLYLINE entities are supported")
    if entity.has_width:
        raise ValueError("DXF polyline widths are unsupported")

    _xy_extrusion(entity)
    ocs = entity.ocs()
    sign = 1 if entity.dxf.extrusion.z > 0 else -1
    if kind == "LWPOLYLINE":
        z = entity.dxf.elevation
        points = [(_xy(ocs.to_wcs((x, y, z))), sign * bulge)
                  for x, y, bulge in entity.get_points("xyb")]
    else:
        z = entity.dxf.elevation.z
        points = [(_xy(ocs.to_wcs((v.dxf.location.x, v.dxf.location.y, z))),
                   sign * v.dxf.bulge) for v in entity.vertices]
    if len({point for point, _ in points}) < 2:
        raise ValueError("Degenerate DXF polyline")
    following_points = points[1:] + points[:1] if entity.is_closed else points[1:]
    return tuple(_bulge_edge(point, following[0], bulge)
                 for (point, bulge), following in zip(points, following_points)
                 if bulge or point != following[0])


def _ellipse_segment(entity, kind):
    from ezdxf.math import arc_angle_span_deg, ellipse_param_span

    _xy_extrusion(entity)
    attrs = entity.dxf
    if kind == "ELLIPSE":
        if not 0 < attrs.ratio <= 1:
            raise ValueError("Invalid DXF ellipse axis ratio")
        center = _xy(attrs.center)
        x_axis, y_axis = _xy(attrs.major_axis), _xy(entity.minor_axis)
        start = attrs.start_param
        sweep = ellipse_param_span(start, attrs.end_param)
    else:
        ocs = entity.ocs()
        center = _xy(ocs.to_wcs(attrs.center))
        if not (0 < attrs.radius <= MAX_COORDINATE):
            raise ValueError("Invalid DXF circle or arc radius")
        x_axis = _xy(ocs.to_wcs((attrs.radius, 0, 0)))
        y_axis = _xy(ocs.to_wcs((0, attrs.radius, 0)))
        if kind == "CIRCLE":
            start, sweep = 0., math.tau
        else:
            start = math.radians(attrs.start_angle)
            sweep = math.radians(arc_angle_span_deg(attrs.start_angle, attrs.end_angle))
    if not x_axis or not y_axis or not math.isfinite(start) or not (0 < sweep <= math.tau):
        raise ValueError("Invalid or degenerate DXF elliptical arc")
    return EllipticalArc(center, x_axis, y_axis, start, sweep)


def _map_segment(segment, point, vector):
    if isinstance(segment, Line):
        return Line(point(segment.start), point(segment.end))
    if isinstance(segment, CubicBezier):
        return CubicBezier(point(segment.start), point(segment.control1),
                           point(segment.control2), point(segment.end))
    if isinstance(segment, QuadraticBezier):
        return QuadraticBezier(point(segment.start), point(segment.control), point(segment.end))
    if isinstance(segment, BezierSpan):
        return BezierSpan(tuple(map(point, segment.points)), segment.weights)
    if isinstance(segment, Arc):
        ellipse = segment.ellipse
        radial = (math.cos(ellipse.start_angle) * ellipse.x_axis
                  + math.sin(ellipse.start_angle) * ellipse.y_axis)
        center = segment.start - radial
    else:
        ellipse, center = segment, segment.center
    return EllipticalArc(point(center), vector(ellipse.x_axis), vector(ellipse.y_axis),
                         ellipse.start_angle, ellipse.sweep_angle)


def _reverse(segment):
    if isinstance(segment, Line):
        return Line(segment.end, segment.start)
    if isinstance(segment, QuadraticBezier):
        return QuadraticBezier(segment.end, segment.control, segment.start)
    if isinstance(segment, CubicBezier):
        return CubicBezier(segment.end, segment.control2, segment.control1, segment.start)
    if isinstance(segment, BezierSpan):
        return BezierSpan(segment.points[::-1], segment.weights[::-1])
    if isinstance(segment, Arc):
        return Arc(segment.end, segment.start, segment.radius, segment.rotation,
                   segment.large, not segment.sweep)
    return segment.reversed()


def _hatch_edges(path, point, vector):
    from ezdxf.entities import Spline
    from ezdxf.entities.boundary_paths import ArcEdge, EllipseEdge, LineEdge, PolylinePath, SplineEdge
    from ezdxf.math import arc_angle_span_deg, ellipse_param_span

    if isinstance(path, PolylinePath):
        if not path.is_closed:
            raise ValueError("Open DXF HATCH polyline boundary")
        sign = 1 if (vector((1., 0.)).conjugate() * vector((0., 1.))).imag > 0 else -1
        vertices = [(point((x, y)), sign * bulge) for x, y, bulge in path.vertices]
        return tuple(_bulge_edge(a, b, bulge)
                     for (a, bulge), (b, _) in zip(vertices, vertices[1:] + vertices[:1])
                     if bulge or a != b)

    segments = []
    for edge in path.edges:
        if isinstance(edge, LineEdge):
            segments.append(Line(point(edge.start), point(edge.end)))
        elif isinstance(edge, SplineEdge):
            flags = Spline.PERIODIC if edge.periodic else 0
            spline = read_spline_data(edge.degree, edge.control_points, edge.knot_values,
                                      edge.weights, edge.fit_points,
                                      [t for t in (edge.start_tangent, edge.end_tangent)
                                       if t is not None], flags, point)
            spans = tuple(spline.spans())
            if not spans:
                raise ValueError("Degenerate DXF HATCH spline edge")
            segments.extend(spans)
        elif isinstance(edge, (ArcEdge, EllipseEdge)):
            if isinstance(edge, ArcEdge):
                if not 0 < edge.radius <= MAX_COORDINATE:
                    raise ValueError("Invalid DXF HATCH arc radius")
                axes = ((edge.radius, 0.), (0., edge.radius))
                start = math.radians(edge.start_angle)
                sweep = math.radians(arc_angle_span_deg(edge.start_angle, edge.end_angle))
            else:
                if not 0 < edge.ratio <= 1:
                    raise ValueError("Invalid DXF HATCH ellipse axis ratio")
                x, y = edge.major_axis
                axes = ((x, y), (-y * edge.ratio, x * edge.ratio))
                start = edge.start_param
                sweep = ellipse_param_span(start, edge.end_param)
            major, minor = map(vector, axes)
            if not major or not minor or not math.isfinite(start) or not 0 < sweep <= math.tau:
                raise ValueError("Invalid DXF HATCH elliptical edge")
            curve = EllipticalArc(point(edge.center), major, minor, start, sweep)
            segments.append(curve if edge.ccw else curve.reversed())
        else:
            raise ValueError(f"Unsupported DXF HATCH edge {type(edge).__name__}")
    return tuple(segments)


def _hatch_boundaries(entity, source, transform_segments, join_tolerance):
    _xy_extrusion(entity)
    ocs, elevation = entity.ocs(), entity.dxf.elevation.z
    _xy(ocs.to_wcs((0., 0., elevation)))

    def point(value):
        x, y = value
        return _xy(ocs.to_wcs((x, y, elevation)))

    def vector(value):
        x, y = value
        return _xy(ocs.to_wcs((x, y, 0.)))

    selected = {id(path) for path in entity.paths.rendering_paths(entity.dxf.hatch_style)}
    for index, path in enumerate(entity.paths.paths):
        if id(path) not in selected:
            continue
        boundary = replace(source, boundary_index=index)
        try:
            segments = transform_segments(_hatch_edges(path, point, vector))
            if not segments:
                raise ValueError("Empty DXF HATCH boundary")
            joined = []
            for segment, following in zip(segments, segments[1:] + segments[:1]):
                joined.append(segment)
                gap = abs(segment.end - following.start)
                if gap > join_tolerance:
                    raise ValueError("Open DXF HATCH boundary")
                if gap:
                    joined.append(Line(segment.end, following.start))
        except ValueError as exc:
            raise ValueError(f"{boundary.label()}: {exc}") from exc
        associated = tuple(path.source_boundary_objects) if entity.dxf.associative else ()
        yield replace(boundary, segments=tuple(joined), closed=True, associated_handles=associated)


def _read_entities(filename, layer, join_tolerance=1 / GRID):
    import ezdxf
    from ezdxf.xclip import XClip

    try:
        drawing = ezdxf.readfile(filename)
    except ezdxf.DXFError as exc:
        raise ValueError(f"Cannot read DXF drawing: {exc}") from exc
    except OSError as exc:
        # ezdxf uses a plain OSError without errno for non-DXF file contents.
        if exc.errno is not None:
            raise
        raise ValueError(f"Cannot read DXF drawing: {exc}") from exc

    instances = 0

    def visit(entity, index, parent_layer="0", transform=None, blocks=(), handles=()):
        nonlocal instances
        attrs = entity.dxf
        kind, handle = entity.dxftype(), attrs.handle
        layer_name = parent_layer if attrs.layer == "0" else attrs.layer
        if layer and layer_name != layer and kind != "INSERT":
            return
        source = _Entity(handle, index, layer_name, kind, (), False, insert_handles=handles)

        def transform_segments(segments):
            if transform is None:
                return segments

            def point(value):
                return _xy(transform.transform((value.real, value.imag, 0.)))

            def vector(value):
                return _xy(transform.transform_direction((value.real, value.imag, 0.)))

            return tuple(_map_segment(segment, point, vector) for segment in segments)

        try:
            if kind == "INSERT":
                block = entity.block()
                if block is None or block.block.is_xref:
                    raise ValueError("Missing or external DXF block")
                name = block.name.casefold()
                if name in blocks or len(blocks) >= _MAX_BLOCK_DEPTH:
                    raise ValueError("Cyclic or excessively nested DXF block reference")
                clip = XClip(entity)
                if clip.has_clipping_path and clip.is_clipping_enabled:
                    raise ValueError("Clipped DXF block references are unsupported")
                instances += attrs.row_count * attrs.column_count
                if instances > _MAX_BLOCK_INSTANCES:
                    raise ValueError("DXF block expansion exceeds the instance limit")
                placements = entity.multi_insert() if entity.mcount > 1 else (entity,)
                for placement in placements:
                    matrix = placement.matrix44()
                    if transform is not None:
                        matrix = matrix @ transform
                    _xy(matrix.transform((0., 0., 0.)))
                    x_axis = _xy(matrix.transform_direction((1., 0., 0.)))
                    y_axis = _xy(matrix.transform_direction((0., 1., 0.)))
                    if (x_axis.conjugate() * y_axis).imag == 0:
                        raise ValueError("Degenerate DXF block transform")
                    for item in block:
                        yield from visit(item, index, layer_name, matrix, (*blocks, name),
                                         (*handles, handle))
                return

            if kind == "HATCH":
                yield from _hatch_boundaries(entity, source, transform_segments, join_tolerance)
                return

            spline = None
            if attrs.is_supported("thickness") and attrs.thickness != 0:
                raise ValueError("DXF entity thickness is unsupported")
            if kind in ("POLYLINE", "LWPOLYLINE"):
                segments, closed = _polyline_segments(entity), entity.is_closed
            elif kind == "LINE":
                segment = Line(_xy(attrs.start), _xy(attrs.end))
                if segment.start == segment.end:
                    raise ValueError("Zero-length DXF LINE")
                segments, closed = (segment,), False
            elif kind in ("ARC", "CIRCLE", "ELLIPSE"):
                segment = _ellipse_segment(entity, kind)
                segments, closed = (segment,), segment.sweep_angle == math.tau
            elif kind == "SPLINE":
                spline = read_spline(entity, _xy)
                segments = tuple(spline.spans())
                if not segments:
                    raise ValueError("Degenerate DXF SPLINE")
                closed = bool(spline.flags & (entity.CLOSED | entity.PERIODIC))
            else:
                raise ValueError(f"Unsupported DXF entity {kind}")

            segments = transform_segments(segments)
            if kind in ("SPLINE", "POLYLINE", "LWPOLYLINE"):
                endpoints_match = abs(segments[0].start - segments[-1].end) <= join_tolerance
                if kind == "SPLINE" and closed and not endpoints_match:
                    raise ValueError("Closed or periodic DXF SPLINE endpoints do not meet")
                closed = closed or endpoints_match
        except (ezdxf.DXFError, ArithmeticError, ValueError) as exc:
            raise ValueError(f"{source.label()}: {exc}") from exc
        yield _Entity(handle, index, layer_name, kind, segments, closed, spline, handles)

    for index, entity in enumerate(drawing.modelspace()):
        yield from visit(entity, index)


def _endpoint_pairs(entities, tolerance):
    points = [p for entity in entities for p in (entity.segments[0].start, entity.segments[-1].end)]
    cells = defaultdict(list)
    indices = []
    for index, point in enumerate(points):
        _xy((point.real, point.imag, 0.))
        cell = (math.floor(point.real / tolerance), math.floor(point.imag / tolerance))
        cells[cell].append(index)
        indices.append(cell)

    pairs = []
    for index, (point, (x, y)) in enumerate(zip(points, indices)):
        mate = None
        for dx, dy in _NEIGHBOR_OFFSETS:
            for candidate in cells.get((x + dx, y + dy), ()):
                if candidate // 2 == index // 2 or abs(points[candidate] - point) > tolerance:
                    continue
                if mate is not None:
                    raise ValueError(f"Ambiguous DXF endpoints near {point} "
                                     f"for {entities[index // 2].label()}")
                mate = candidate
        if mate is None:
            raise ValueError(f"Open DXF outline near {point} for {entities[index // 2].label()}")
        pairs.append(mate)
    return pairs


def _joined_paths(entities, tolerance):
    pairs = _endpoint_pairs(entities, tolerance)
    used = set()
    for index in range(len(entities)):
        if index in used:
            continue
        segments = []
        endpoint = index * 2
        while endpoint // 2 not in used:
            edge, reverse = divmod(endpoint, 2)
            chain = entities[edge].segments
            if reverse:
                chain = tuple(_reverse(segment) for segment in reversed(chain))
            if segments and segments[-1].end != chain[0].start:
                segments.append(Line(segments[-1].end, chain[0].start))
            segments.extend(chain)
            used.add(edge)
            endpoint = pairs[endpoint ^ 1]
        # Closing endpoints within tolerance are joined by the polygon closing edge.
        yield segments


def _without_associative_duplicates(entities):
    # A complete set of selected source objects defines the outline already.
    # If some sources are missing (for example, on other layers), prefer the
    # embedded loop and remove any selected fragments of that same loop.
    sources = {(entity.insert_handles, entity.handle)
               for entity in entities if entity.kind != "HATCH"}
    skip_hatches, skip_sources = set(), set()
    for index, entity in enumerate(entities):
        if not entity.associated_handles:
            continue
        keys = {(entity.insert_handles, handle) for handle in entity.associated_handles}
        if keys <= sources:
            skip_hatches.add(index)
        else:
            skip_sources.update(keys & sources)
    return (entity for index, entity in enumerate(entities)
            if index not in skip_hatches
            and (entity.insert_handles, entity.handle) not in skip_sources)


def dxf_to_contours(
    filename: str | Path, *, layer: str | None = None, tolerance: float = 0.01,
    join_tolerance: float = 1 / GRID,
) -> list[list[tuple[float, float]]]:
    """Return CCW outer and CW hole contours in original XY drawing units."""
    contours, _ = _dxf_profile(filename, layer=layer, tolerance=tolerance,
                               join_tolerance=join_tolerance, trace_curves=False)
    return contours


def _dxf_profile(filename, *, layer=None, tolerance=0.01, join_tolerance=1 / GRID,
                 trace_curves=True):
    trace = _CurveTrace() if trace_curves else None
    if not math.isfinite(tolerance) or tolerance < 1 / GRID:
        raise ValueError(f"DXF tolerance must be finite and at least {1 / GRID} drawing units")
    if not math.isfinite(join_tolerance) or join_tolerance < 1 / GRID:
        raise ValueError(f"DXF join tolerance must be finite and at least {1 / GRID} drawing units")
    try:
        closed, loose = [], []
        selected = list(_read_entities(filename, layer, join_tolerance))
        for entity in _without_associative_duplicates(selected):
            if entity.closed:
                closed.append(entity.segments)
            else:
                loose.append(entity)
        closed.extend(_joined_paths(loose, join_tolerance))
        polygons = filled_paths(closed, IDENTITY, tolerance, even_odd=True, trace=trace)
        contours = contours_in_units(polygons)
        return contours, trace.boundaries(contours) if trace is not None else None
    except ValueError as exc:
        raise ValueError(f"Invalid or unsupported DXF {filename}: {exc}") from exc
