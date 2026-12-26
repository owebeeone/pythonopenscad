"""Share the rendered geometry of shapes that repeat within one render."""
import numpy as np

from pythonopenscad.modifier import SHOW_ONLY, PoscRendererBase

# Names and lookup data that never affect geometry. Children and modifiers are
# compared separately.
_IGNORED = frozenset((
    '_uid', '_children', '_modules', '_osc_modifier', '_metabase_name', '_metabase_descriptor'))
_PLAIN = frozenset((type(None), bool, int, float, str, bytes))


class RenderCache:
    """Finds shapes by content, so separate copies of a shape share one result.

    It lives for one top-level render. That bounds its memory and means that a
    shape edited between renders is always built again.
    """

    def __init__(self):
        self._shape_ids = {}  # id(shape): (shape, shape id). Holding the shape keeps id() unique.
        self._known = {}      # Content: shape id. Exact, unlike a digest.
        self._results = {}

    def is_empty(self):
        return not (self._shape_ids or self._known or self._results)

    def clear(self):
        self._shape_ids.clear()
        self._known.clear()
        self._results.clear()

    def render(self, shape: PoscRendererBase, renderer):
        """Render ``shape``, or return the result of an identical one in the same colour."""
        shape_id = self.shape_id(shape)
        if shape_id is None:
            return shape.renderObj(renderer)
        key = (shape_id, type(renderer), np.asarray(renderer.color_prop, dtype=float).tobytes())
        if key not in self._results:
            self._results[key] = shape.renderObj(renderer)
        return self._results[key]

    def shape_id(self, shape: PoscRendererBase) -> int | None:
        """Equal shapes have the same id. None means that the shape can't be shared."""
        entry = self._shape_ids.get(id(shape))
        if entry is None:
            entry = self._shape_ids[id(shape)] = (shape, self._find_id(shape))
        return entry[1]

    def _find_id(self, shape):
        children = shape.children() if shape.can_have_children() else ()
        child_ids = tuple([self.shape_id(child) for child in children])
        # SHOW_ONLY also changes the renderer's state, so that branch must really run.
        if None in child_ids or shape.has_modifier(SHOW_ONLY):
            return None
        content = (
            type(shape), shape.get_modifiers(), child_ids,
            tuple([(name, _comparable(value))
                   for name, value in vars(shape).items() if name not in _IGNORED]))
        return self._known.setdefault(content, len(self._known))


def _comparable(value):
    """Convert a value to one that is equal only for the same type and content."""
    kind = type(value)
    if kind is float:
        return kind, value.hex()  # 0.0 == -0.0, but they are not interchangeable.
    if kind in _PLAIN:
        return kind, value
    if kind is list or kind is tuple:
        return kind, tuple([_comparable(item) for item in value])
    if isinstance(value, (np.ndarray, np.generic)) and not value.dtype.hasobject:
        return kind, value.dtype.str, value.shape, value.tobytes()
    # Anything else matches only itself. The shape keeps it alive.
    return kind, id(value)
