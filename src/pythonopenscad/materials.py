"""Resolve named regions without flattening the outer lazy union."""
from dataclasses import dataclass

from .base import LazyUnion
from .components import Component
from .m3dapi import RenderContextManifold
from .modifier import DISABLE, SHOW_ONLY, TRANSPARENT
from .session import RenderSession


@dataclass(frozen=True)
class Material:
    """Optional descriptor for standalone Python OpenSCAD models."""
    name: str
    physical: bool = True
    component: Component | None = None
    part: str | None = None


class ExportRegion(tuple):
    """A region's material name, whether it is printable, and its solid.

    ``component`` is separate so that the three values unpack as they always have.
    """
    component: Component | None
    part: str | None

    def __new__(cls, material, printable, solid, component=None, part=None):
        region = super().__new__(cls, (material, printable, solid))
        region.component = component
        region.part = part
        return region


def _has_selection(node):
    if node.has_modifier(DISABLE):
        return False
    return node.has_modifier(SHOW_ONLY) or any(_has_selection(c) for c in node.children())


def _visible_children(node):
    # Match renderChildren: a direct selection takes precedence over nested ones.
    children = [c for c in node.children() if not c.has_modifier(DISABLE)]
    for child in children:
        if child.has_modifier(SHOW_ONLY):
            return [child]
    for child in children:
        if _has_selection(child):
            return [child]
    return children


def _materials(node):
    descriptor = node.getDescriptor()
    if isinstance(descriptor, Material):
        yield descriptor
    elif callable(getattr(descriptor, "get_material", None)):
        # AnchorSCAD PartMaterial, without importing AnchorSCAD.
        material = descriptor.get_material()
        get_part = getattr(descriptor, "get_part", None)
        part = getattr(get_part(), "name", None) if callable(get_part) else None
        yield Material(material.name, getattr(getattr(material, "kind", None), "physical", True),
                       getattr(descriptor, "component", None), part)
    else:
        for child in _visible_children(node):
            yield from _materials(child)


def has_materials(model):
    return isinstance(model, LazyUnion) and any(m.physical for m in _materials(model))


def _regions(model, session, *, exporting):
    if session is None:
        # The regions of one model often share shapes too.
        with RenderSession() as session:
            yield from _regions(model, session, exporting=exporting)
        return
    if model.has_modifier(DISABLE) or model.has_modifier(TRANSPARENT):
        return
    children = _visible_children(model) if isinstance(model, LazyUnion) else [model]
    for child in children:
        materials = set(_materials(child))
        if exporting and len(materials) > 1:
            raise ValueError("Use separate LazyUnion children for distinct materials and components")
        context = session.render(child)
        if exporting and not isinstance(context, RenderContextManifold):
            raise ValueError("3MF export requires 3D solids")
        yield next(iter(materials)) if len(materials) == 1 else None, context


def render_regions(model, *, printable=True, session=None):
    for material, context in _regions(model, session, exporting=printable):
        if printable and material and not material.physical:
            continue
        yield material.name if material and material.physical else None, context


def export_regions(model, *, session=None):
    """Preserve explicitly nonphysical regions, including their preview shells."""
    for material, context in _regions(model, session, exporting=True):
        physical = material is None or material.physical
        solids = [context.get_solid_manifold()]
        if not physical:
            solids.append(context.get_shell_manifold())
        for solid in solids:
            if not solid.is_empty():
                yield ExportRegion(material.name if material else None, physical, solid,
                                   material.component if material else None,
                                   material.part if material else None)
