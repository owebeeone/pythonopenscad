"""Label the components of a model, and describe how the labels are related.

A label doesn't change the geometry. Files that can hold it, 3MF and GLB, store
it with the shapes, for finding and grouping them later.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
import json


def _plain(value, owner):
    """Copy data as it will read back from a file."""
    if not isinstance(value, Mapping):
        raise TypeError(f"The data of {owner} must be a dictionary")
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"The data of {owner} must be plain JSON values: {exc}") from exc


def _name(value):
    if not isinstance(value, str) or not value:
        raise ValueError(f"Expected a name, not {value!r}")
    return value


@dataclass(frozen=True)
class Component:
    """One thing in a model, such as a part on a circuit board.

    ``id`` identifies it, and is unique in the model. ``label`` is a name for
    people, and ``data`` holds anything else worth storing with it.
    """
    id: str
    label: str | None = None
    data: Mapping = field(default_factory=dict, hash=False)

    def __post_init__(self):
        _name(self.id)
        if self.label is not None:
            _name(self.label)
        object.__setattr__(self, "data", _plain(self.data, f"component {self.id}"))


@dataclass(frozen=True)
class Ontology:
    """What the names in a model mean, as links from a name to a broader one.

    A name can have several broader ones, but the links can't form a loop::

        Ontology((("power/C1", "bulk capacitor"),
                  ("power/C1", "net/+3V3"),
                  ("bulk capacitor", "capacitor")),
                 {"net/+3V3": {"volts": 3.3}})

    Names are component ids or any others. ``nodes`` holds data about names.
    Set one as a model's descriptor to store it in the files made from it.
    """
    edges: tuple[tuple[str, str], ...] = ()
    nodes: Mapping = field(default_factory=dict, hash=False)

    def __post_init__(self):
        edges, graph = [], {}
        for edge in self.edges:
            if isinstance(edge, str) or len(edge) != 2:
                raise ValueError(f"Expected a name and a broader name, not {edge!r}")
            name, broader = map(_name, edge)
            if broader not in graph.setdefault(name, {}):
                graph[name][broader] = True
                edges.append((name, broader))
        try:
            TopologicalSorter(graph).prepare()
        except CycleError as exc:
            raise ValueError(f"The ontology has a loop: {' -> '.join(reversed(exc.args[1]))}") from None
        object.__setattr__(self, "edges", tuple(edges))
        object.__setattr__(self, "nodes", {
            _name(name): _plain(data, name) for name, data in dict(self.nodes).items()})


def model_ontology(model) -> Ontology | None:
    descriptor = model.getDescriptor()
    return descriptor if isinstance(descriptor, Ontology) else None


def annotations(regions, ontology=None) -> dict | None:
    """Everything known about the components of exported regions, as plain data."""
    components = {}
    for region in regions:
        component = getattr(region, "component", None)
        if component and components.setdefault(component.id, component) != component:
            raise ValueError(f"Component {component.id} has two different descriptions")
    result = {}
    if components:
        result["components"] = {c.id: describe(c) for c in components.values()}
    if ontology:
        result["ontology"] = {"edges": [list(edge) for edge in ontology.edges],
                              "nodes": dict(ontology.nodes)}
    return result or None


def describe(component) -> dict:
    result = {}
    if component.label is not None:
        result["label"] = component.label
    if component.data:
        result["data"] = component.data
    return result
