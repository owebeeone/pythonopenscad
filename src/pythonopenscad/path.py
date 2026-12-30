"""Public curve, boundary and factory types shared with the extrusion backend."""
from ._path_import import *
from ._path_import import __all__ as _exports

__all__ = [*_exports, "supports_extrusion"]


def supports_extrusion():
    """Retained for clients that also support older converter-only installations."""
    return True
