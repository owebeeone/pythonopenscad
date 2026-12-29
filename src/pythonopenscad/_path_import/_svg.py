"""Convert SVG path fills to polygon contours in millimetres."""

from dataclasses import dataclass
import math
from pathlib import Path
import re
from xml.etree import ElementTree

from ._curves import IDENTITY, Affine, Segment
from ._geometry import GRID, _CurveTrace, filled_paths, union_contours
from ._svg_path import NUMBER, parse_segments

_SVG_NAMESPACE = "http://www.w3.org/2000/svg"
_STYLE_TAGS = {"style", f"{{{_SVG_NAMESPACE}}}style"}
_PX = 25.4 / 96
_UNIT_MM = {"": _PX, "px": _PX, "mm": 1., "cm": 10., "Q": .25,
            "in": 25.4, "pt": 25.4 / 72, "pc": 25.4 / 6}
_LENGTH = re.compile(rf"({NUMBER})([A-Za-z]*)")
_TRANSFORM = re.compile(r"([A-Za-z]+)\s*\(([^()]*)\)")
_NUMBERS = re.compile(rf"{NUMBER}(?:\s*,\s*{NUMBER}|\s+{NUMBER})*")
_NUMBER = re.compile(NUMBER)
_ALIGNMENT = re.compile(r"x(Min|Mid|Max)Y(Min|Mid|Max)")
_ALIGN_FRACTION = {"Min": 0., "Mid": .5, "Max": 1.}

_PRESENTATION = {"fill", "fill-rule", "display", "visibility", "opacity", "fill-opacity",
                 "clip-path", "mask", "filter", "overflow", "transform-origin",
                 "transform-box", "marker", "marker-start", "marker-mid", "marker-end"}
_IGNORED_STYLE = {"color", "stroke", "stroke-width", "stroke-opacity", "stroke-dasharray",
                  "stroke-dashoffset", "stroke-linecap", "stroke-linejoin",
                  "stroke-miterlimit", "vector-effect", "paint-order"}


def _number_list(value):
    value = value.strip()
    if not _NUMBERS.fullmatch(value):
        raise ValueError(f"Invalid SVG number list {value!r}")
    numbers = tuple(float(match.group()) for match in _NUMBER.finditer(value))
    if not all(map(math.isfinite, numbers)):
        raise ValueError(f"Non-finite SVG number in {value!r}")
    return numbers


def _length_mm(value):
    match = _LENGTH.fullmatch(value.strip())
    if not match or match[2] not in _UNIT_MM:
        raise ValueError(f"Unsupported SVG viewport length {value!r}")
    length = float(match[1]) * _UNIT_MM[match[2]]
    if not math.isfinite(length) or length < 0:
        raise ValueError(f"Invalid SVG viewport length {value!r}")
    return length


def _compose(outer, inner):
    a, b, c, d, e, f = outer
    g, h, i, j, k, l = inner
    return (a*g + c*h, b*g + d*h, a*i + c*j, b*i + d*j,
            a*k + c*l + e, b*k + d*l + f)


def _translation(x, y):
    return (1., 0., 0., 1., x, y)


def _transform_matrix(name, values):
    if name == "matrix" and len(values) == 6:
        return values
    if name == "translate" and len(values) in (1, 2):
        return _translation(values[0], values[-1] if len(values) == 2 else 0.)
    if name == "scale" and len(values) in (1, 2):
        return (values[0], 0., 0., values[-1], 0., 0.)
    if name == "rotate" and len(values) in (1, 3):
        angle = math.radians(values[0])
        c, s = math.cos(angle), math.sin(angle)
        rotation = (c, s, -s, c, 0., 0.)
        if len(values) == 3:
            x, y = values[1:]
            return _compose(_translation(x, y), _compose(rotation, _translation(-x, -y)))
        return rotation
    if name in ("skewX", "skewY") and len(values) == 1:
        skew = math.tan(math.radians(values[0]))
        return (1., 0., skew, 1., 0., 0.) if name == "skewX" else (1., skew, 0., 1., 0., 0.)
    raise ValueError(f"Unsupported or invalid SVG transform {name}({values})")


def _transform_list(value):
    if value is None or value.strip() == "none":
        return IDENTITY
    result = IDENTITY
    end = 0
    for match in _TRANSFORM.finditer(value):
        separator = value[end:match.start()].strip()
        if separator and (not end or separator != ","):
            raise ValueError(f"Invalid SVG transform list {value!r}")
        result = _compose(result, _transform_matrix(match[1], _number_list(match[2])))
        end = match.end()
    if not end or value[end:].strip():
        raise ValueError(f"Invalid SVG transform list {value!r}")
    return result


def _viewport(root):
    """Return the user-space-to-viewport transform and viewport height in mm."""
    dimensions = [root.get(name) for name in ("width", "height")]
    width, height = [None if value is None else _length_mm(value) for value in dimensions]
    if width == 0 or height == 0:
        return None, 0.
    box = root.get("viewBox")
    if box is None:
        return (_PX, 0., 0., _PX, 0., 0.), height or 0.

    values = _number_list(box)
    if len(values) != 4 or min(values[2:]) < 0:
        raise ValueError(f"Invalid SVG viewBox {box!r}")
    x, y, box_w, box_h = values
    if box_w == 0 or box_h == 0:
        return None, 0.
    if width is None:
        width = box_w * _PX if height is None else height * (box_w / box_h)
    if height is None:
        height = width * (box_h / box_w)

    sx, sy = width / box_w, height / box_h
    alignment = root.get("preserveAspectRatio", "xMidYMid meet").split()
    if alignment in (["none"], ["none", "meet"], ["none", "slice"]):
        return (sx, 0., 0., sy, -x*sx, -y*sy), height
    match = _ALIGNMENT.fullmatch(alignment[0]) if alignment else None
    if not match or alignment[1:] not in ([], ["meet"]):
        raise ValueError("SVG preserveAspectRatio supports 'none' and aligned 'meet'")
    scale = min(sx, sy)
    dx = (width - box_w*scale) * _ALIGN_FRACTION[match[1]]
    dy = (height - box_h*scale) * _ALIGN_FRACTION[match[2]]
    return (scale, 0., 0., scale, dx - x*scale, dy - y*scale), height


def _tag(element):
    namespace, _, name = element.tag.rpartition("}")
    if namespace not in ("", "{" + _SVG_NAMESPACE):
        raise ValueError(f"Unsupported SVG element {element.tag}")
    return name


def _presentation(element):
    properties = {name: element.get(name).strip() for name in _PRESENTATION if name in element.attrib}
    for declaration in element.get("style", "").split(";"):
        if not declaration.strip():
            continue
        name, colon, value = declaration.partition(":")
        name, value = name.strip().lower(), value.strip()
        if not colon or not value or "!" in value:
            raise ValueError(f"Unsupported SVG style declaration {declaration!r}")
        if name in _PRESENTATION:
            properties[name] = value
        elif name not in _IGNORED_STYLE:
            raise ValueError(f"Unsupported SVG style property {name!r}")
    return properties


def _inherits(properties, name, inherited, default):
    value = properties.get(name, "inherit").lower()
    if value in ("inherit", "unset"):
        return inherited
    return default if value == "initial" else value


def _opacity(value):
    number = value[:-1] if value.endswith("%") else value
    if not _NUMBER.fullmatch(number):
        raise ValueError(f"Unsupported SVG opacity {value!r}")
    return float(number)


@dataclass(frozen=True)
class _Path:
    element_id: str | None
    source_index: int
    segments: tuple[Segment, ...]
    matrix: Affine
    fill_rule: str


def _walk(element, matrix, path_indices, inherited=("black", "nonzero", "visible", "1"), *, root=False):
    tag = _tag(element)
    if tag in ("title", "desc", "metadata", "defs"):
        return

    try:
        properties = _presentation(element)
        if properties.get("display", "").lower() == "none":
            return
        if _opacity(properties.get("opacity", "1")) <= 0:
            return
        if tag not in ("g", "path") and not (root and tag == "svg"):
            raise ValueError(f"Unsupported SVG element <{tag}>")
        for name in ("clip-path", "mask", "filter", "marker", "marker-start",
                     "marker-mid", "marker-end"):
            if properties.get(name, "none").lower() != "none":
                raise ValueError(f"Unsupported SVG {name}")
        for name in ("transform-origin", "transform-box", "overflow"):
            if name in properties:
                raise ValueError(f"Unsupported SVG {name}")
        if root and any(_length_mm(element.get(name, "0")) for name in ("x", "y")):
            raise ValueError("Unsupported nonzero x or y on the root SVG viewport")

        fill = _inherits(properties, "fill", inherited[0], "black")
        rule = _inherits(properties, "fill-rule", inherited[1], "nonzero")
        visibility = _inherits(properties, "visibility", inherited[2], "visible")
        opacity = _inherits(properties, "fill-opacity", inherited[3], "1")
        if rule not in ("nonzero", "evenodd"):
            raise ValueError(f"Unsupported SVG fill-rule {rule!r}")
        if visibility not in ("visible", "hidden", "collapse"):
            raise ValueError(f"Unsupported SVG visibility {visibility!r}")
        # The root transform is already incorporated in the viewport matrix.
        if not root:
            matrix = _compose(matrix, _transform_list(element.get("transform")))
        if tag == "path":
            if fill == "none" or visibility != "visible" or _opacity(opacity) <= 0:
                return
            if re.search(r"url\s*\(", fill) or fill in ("context-fill", "context-stroke"):
                raise ValueError(f"Unsupported SVG fill paint {fill!r}")
            yield _Path(element.get("id"), path_indices[element],
                        parse_segments(element.get("d", "")), matrix, rule)
            return
    except ValueError as exc:
        identifier = f" id={element.get('id')!r}" if "id" in element.attrib else ""
        raise ValueError(f"<{tag}{identifier}>: {exc}") from exc

    for child in element:
        yield from _walk(child, matrix, path_indices, (fill, rule, visibility, opacity))


def _read_paths(filename):
    """Yield filled paths with IDs and transformed-space matrices before clipping."""
    with open(filename, "rb") as file:
        tree = ElementTree.iterparse(file, events=("end", "pi"))
        for event, element in tree:
            if event == "pi":
                if (element.text or "").split(maxsplit=1)[:1] == ["xml-stylesheet"]:
                    raise ValueError("External SVG stylesheets are unsupported")
            elif element.tag in _STYLE_TAGS:
                raise ValueError("SVG stylesheets are unsupported")
    root = tree.root
    if _tag(root) != "svg":
        raise ValueError("Expected an <svg> root element")
    viewport, height = _viewport(root)
    if viewport is None:
        return
    y_up = (1., 0., 0., -1., 0., height)
    # The outer SVG transform uses CSS pixels, while the viewport uses mm.
    a, b, c, d, x, y = _transform_list(root.get("transform"))
    root_transform = (a, b, c, d, x * _PX, y * _PX)
    matrix = _compose(y_up, _compose(root_transform, viewport))
    path_tags = {"path", f"{{{_SVG_NAMESPACE}}}path"}
    path_elements = (element for element in root.iter() if element.tag in path_tags)
    path_indices = {element: index for index, element in enumerate(path_elements)}
    yield from _walk(root, matrix, path_indices, root=True)


def svg_to_contours(filename: str | Path, *, tolerance: float = 0.01) -> list[list[tuple[float, float]]]:
    """Read filled paths. Return CCW outer and CW hole contours in XY millimetres.

    The Y axis points upward. Tolerance controls curve flattening in output mm.
    Raises ValueError for unsupported geometry or malformed SVG.
    """
    contours, _ = _svg_profile(filename, tolerance=tolerance, trace_curves=False)
    return contours


def _svg_profile(filename, *, tolerance=0.01, trace_curves=True):
    trace = _CurveTrace() if trace_curves else None
    if not math.isfinite(tolerance) or tolerance < 1 / GRID:
        raise ValueError(f"SVG tolerance must be finite and at least {1 / GRID} mm")
    try:
        polygons = []
        for path in _read_paths(filename):
            try:
                polygons.extend(filled_paths((path.segments,), path.matrix, tolerance,
                                             even_odd=path.fill_rule == "evenodd", trace=trace))
            except (ArithmeticError, ValueError) as exc:
                identifier = f" id={path.element_id!r}" if path.element_id is not None else ""
                raise ValueError(f"<path{identifier}>: {exc}") from exc
        contours = union_contours(polygons)
        return contours, trace.boundaries(contours) if trace is not None else None
    except (ElementTree.ParseError, ValueError) as exc:
        raise ValueError(f"Invalid or unsupported SVG {filename}: {exc}") from exc
