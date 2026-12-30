"""Share the rendered geometry of shapes that repeat."""
import marshal
import os

import numpy as np

from pythonopenscad.modifier import SHOW_ONLY, PoscRendererBase

# Names and lookup data that never affect geometry. Children and modifiers are
# compared separately.
_IGNORED = frozenset((
    '_uid', '_children', '_modules', '_osc_modifier', '_metabase_name', '_metabase_descriptor'))
# Shapes that only place or combine others. Manifold evaluates these lazily, in an
# order that depends on which operands it has already evaluated. Reusing one inside
# a model would give the same solid with its seams in other places.
_COMBINING = frozenset((
    'union', 'lazy_union', 'module', 'difference', 'intersection', 'translate', 'rotate', 'scale',
    'resize', 'mirror', 'multmatrix', 'color', 'render'))
_PLAIN = {type(None), bool, int, float, str, bytes}


class _SHARED:
    """Marks a shape for ``share``. Copies of the shape keep the mark."""


def share(shape: PoscRendererBase):
    """Evaluate a combined shape once, wherever it is used in a render.

    Use it for something that many other shapes are cut by. It is evaluated on
    its own, so the result doesn't depend on which of them is rendered first.
    """
    return shape.setDescriptor(_SHARED)


def immutable(cls):
    """Mark a value type whose instances never change, so equal ones can be shared."""
    _PLAIN.add(cls)
    return cls


class RenderCache:
    """Finds shapes by content, so separate copies of a shape share one result.

    Results are dropped after each top-level render, or on ``clear`` with
    ``keep``. Shapes are compared afresh in every render, so edits made between
    renders are always noticed.
    """

    def __init__(self, keep=False):
        self._keep = keep
        self._renders = 0
        self._shape_ids = {}  # id(shape): (shape, shape id). Holding the shape keeps id() unique.
        self._known = {}      # Content: shape id. Exact, unlike a digest.
        self._results = {}

    def is_empty(self):
        return not (self._shape_ids or self._known or self._results)

    def end_render(self):
        self._renders += 1
        self._shape_ids.clear()
        if not self._keep:
            self.clear()

    def clear(self):
        self._shape_ids.clear()
        self._known.clear()
        self._results.clear()

    def render(self, shape: PoscRendererBase, renderer):
        """Render ``shape``, or return the result of an identical one in the same colour."""
        shared = shape.getDescriptor() is _SHARED
        if renderer.state.depth and not shared and shape.OSC_API_SPEC.openscad_name in _COMBINING:
            return shape.renderObj(renderer)
        shape_id = self.shape_id(shape)
        if shape_id is None:
            return shape.renderObj(renderer)
        key = (shape_id, type(renderer), np.asarray(renderer.color_prop, dtype=float).tobytes())
        if key not in self._results:
            result = self._results[key] = shape.renderObj(renderer)
            if shared and hasattr(result, "get_solid_manifold"):  # Not a 2D shape.
                result.get_solid_manifold().status()  # Evaluates it now.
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
            tuple([(name, self._comparable(value))
                   for name, value in vars(shape).items() if name not in _IGNORED]),
            _file_state(getattr(shape, 'file', None)))
        return self._known.setdefault(content, len(self._known))

    def _comparable(self, value):
        """Convert a value to one that is equal only for the same type and content."""
        kind = type(value)
        if kind is float:
            return kind, value.hex()  # 0.0 == -0.0, but they are not interchangeable.
        if kind in _PLAIN:
            return kind, value
        # Mesh points and triangle indices can dominate a region's key.
        # Snapshot plain numeric triples in one pass through the binary encoder
        # instead of allocating a key per coordinate. Re-read on every render
        # so in-place edits between yields still invalidate the cached solid.
        if kind is list and len(value) >= 32 and type(value[0]) is list and len(value[0]) == 3:
            scalar = type(value[0][0])
            if (scalar is int or scalar is float) and all(
                    type(row) is list and len(row) == 3 and type(row[0]) is scalar
                    and type(row[1]) is scalar and type(row[2]) is scalar for row in value):
                # Format 2 stores binary floats (including signed zero) and
                # ignores object sharing. These bytes are local, never loaded.
                return kind, marshal.dumps(value, 2)
        if kind is list or kind is tuple:
            return kind, tuple([self._comparable(item) for item in value])
        if isinstance(value, (np.ndarray, np.generic)) and not value.dtype.hasobject:
            return kind, value.dtype.str, value.shape, value.tobytes()
        # Anything else matches only itself, within one render. It could change
        # later, or be freed and its id used again.
        return kind, id(value), self._renders


def _file_state(file):
    """An imported file can change while the shape that names it does not."""
    if not isinstance(file, (str, os.PathLike)):
        return None
    try:
        status = os.stat(file)
    except (OSError, ValueError):
        return None
    return os.path.abspath(file), status.st_mtime_ns, status.st_size
