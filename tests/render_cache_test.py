"""Repeated shapes are rendered once per render, without changing the result."""
import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer


@pytest.fixture
def built(monkeypatch):
    """Record the size of every cube that is really built."""
    calls = []
    original = M3dRenderer._cube

    def cube(self, size, center=False):
        calls.append(size)
        return original(self, size, center)

    monkeypatch.setattr(M3dRenderer, '_cube', cube)
    return calls


def cubes(*sizes):
    return [p.Cube(size).translate([5 * i, 0, 0]) for i, size in enumerate(sizes)]


def arrays(context):
    result = []
    for objects in (context.get_solids(), context.get_shells()):
        for manifold in objects:
            mesh = manifold.to_mesh()
            result.append((mesh.vert_properties, mesh.tri_verts))
    return result


def colours(context):
    return {tuple(row) for props, _ in arrays(context) for row in np.round(props[:, 6:], 3).tolist()}


def test_equal_shapes_are_built_once(built):
    context = p.Union()(*cubes(1, 1, 1)).renderObj(M3dRenderer())
    assert len(built) == 1
    assert context.get_solid_manifold().volume() == pytest.approx(3)


def test_different_shapes_are_all_built(built):
    context = p.Union()(*cubes(1, 2, 3)).renderObj(M3dRenderer())
    assert len(built) == 3
    assert context.get_solid_manifold().volume() == pytest.approx(36)


def test_repeated_branch_is_built_once(built):
    def part():
        return p.Difference()(p.Cube(2), p.Cube(1)).translate([1, 0, 0])

    p.Union()(part(), part().rotate([0, 0, 90])).renderObj(M3dRenderer())
    assert len(built) == 2


def test_names_do_not_make_shapes_different(built):
    p.Union()(p.Cube(1).setMetadataName('a'), p.Cube(1).setMetadataName('b')).renderObj(M3dRenderer())
    assert len(built) == 1


def test_same_shape_keeps_each_colour(built):
    red, blue = p.Color('red')(p.Cube(1)), p.Color('blue')(p.Cube(1)).translate([3, 0, 0])
    context = p.Union()(red, blue, p.Cube(1).translate([6, 0, 0])).renderObj(M3dRenderer())
    assert len(built) == 3
    assert {(1, 0, 0, 1), (0, 0, 1, 1)} < colours(context)
    assert len(colours(context)) == 3


@pytest.mark.parametrize('modifier', [p.DEBUG, p.TRANSPARENT, p.DISABLE])
def test_modified_shape_is_not_confused_with_a_plain_one(modifier):
    model = p.Union()(p.Cube(1), p.Cube(1).add_modifier(modifier).translate([3, 0, 0]))
    context = model.renderObj(M3dRenderer())
    if modifier is p.DEBUG:
        assert {c[3] for c in colours(context)} == {1, 0.5}
    else:
        assert sum(m.volume() for m in context.get_solids()) == pytest.approx(1)
        assert len(context.get_shells()) == (modifier is p.TRANSPARENT)


def test_show_only_still_selects_one_shape():
    model = p.Union()(p.Cube(1), p.Union()(p.Cube(1), p.Cube(2).add_modifier(p.SHOW_ONLY)), p.Cube(3))
    renderer = M3dRenderer()
    for _ in range(2):
        assert model.renderObj(renderer).get_solid_manifold().volume() == pytest.approx(8)


def test_edits_show_up_when_a_renderer_is_reused(built):
    child = p.Cube(1)
    model, renderer = p.Union()(child), M3dRenderer()
    assert model.renderObj(renderer).get_solid_manifold().volume() == pytest.approx(1)
    child.size = [2.0, 2.0, 2.0]
    assert model.renderObj(renderer).get_solid_manifold().volume() == pytest.approx(8)


@pytest.mark.parametrize('fail', [False, True])
def test_nothing_is_kept_after_a_render(fail, tmp_path):
    renderer = M3dRenderer()
    model = p.Union()(p.Cube(1), p.Cube(1))
    if fail:
        with pytest.raises(FileNotFoundError):
            model.append(p.Surface(file=str(tmp_path / 'missing.dat'))).renderObj(renderer)
    else:
        model.renderObj(renderer)
    assert renderer.state.cache.is_empty()


def test_shapes_holding_unknown_values_are_always_built(built):
    first, second = p.Cube(1), p.Cube(1)
    first.extra, second.extra = object(), object()
    p.Union()(first, second).renderObj(M3dRenderer())
    assert len(built) == 2


def test_value_types_are_told_apart():
    from pythonopenscad.render_cache import RenderCache

    cache, parts = RenderCache(), []
    for value in (1, 1.0, True, '1', None, 0.0, -0.0, [1], np.array([1]), np.array([1.0]),
                  np.array([[1]]), np.float32(1)):
        cube = p.Cube(1)
        cube.extra = value
        parts.append(cache.shape_id(cube))
    assert None not in parts and len(set(parts)) == len(parts)


def test_object_arrays_are_not_compared_by_address():
    from pythonopenscad.render_cache import RenderCache

    value = object()
    first, second = np.array([value]), np.array([value])
    compare = RenderCache()._comparable
    assert compare(first) == compare(first) != compare(second)


def test_mesh_matches_one_built_without_sharing(monkeypatch):
    def model():
        def pin(x):
            return p.Cylinder(h=4, r=0.5, _fn=12).translate([x, 0, 0]) + p.Cube(1).translate([x, 0, 0])
        plate = p.linear_extrude(height=1)(p.Square([12, 3]) - p.Circle(r=1, _fn=20))
        return p.Union()(plate - pin(3) - pin(6), p.Color('red')(pin(9)), pin(9).translate([0, 5, 0]))

    shared = arrays(model().renderObj(M3dRenderer()))
    from pythonopenscad.render_cache import RenderCache
    monkeypatch.setattr(RenderCache, 'shape_id', lambda self, shape: None)
    plain = arrays(model().renderObj(M3dRenderer()))
    assert len(shared) == len(plain)
    for a, b in zip(shared, plain):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize('wrap', [
    lambda s: s, lambda s: p.Union()(s), lambda s: s.translate([0, 0, 0]), lambda s: s.rotate([0, 0, 90]),
    lambda s: s.scale([1, 1, 2]), lambda s: s.mirror([1, 0, 0]), lambda s: p.Color('red')(s),
    lambda s: s.multmatrix(np.eye(4)), lambda s: s.resize([3, 3, 3]), lambda s: p.Render()(s),
    lambda s: p.Module('m')(s), lambda s: p.LazyUnion()(s), lambda s: p.Intersection()(s, p.Cube(9))])
def test_combined_branches_are_not_shared(monkeypatch, wrap):
    """Manifold orders its Booleans by which operands are already evaluated.

    Reusing one would give the same solid with its seams in other places.
    """
    calls = []
    original = M3dRenderer._difference
    monkeypatch.setattr(M3dRenderer, '_difference', lambda *a: calls.append(a) or original(*a))

    def part():
        return wrap(p.Difference()(p.Cube(2), p.Cube(1)))

    p.Union()(part(), part()).renderObj(M3dRenderer())
    assert len(calls) == 2


def test_finished_shapes_made_from_a_branch_are_shared(monkeypatch):
    calls = []
    original = M3dRenderer._difference
    monkeypatch.setattr(M3dRenderer, '_difference', lambda *a: calls.append(a) or original(*a))

    def part():
        return p.Linear_Extrude(height=2)(p.Square(4) - p.Circle(r=1))

    p.Union()(part(), part().translate([5, 0, 0])).renderObj(M3dRenderer())
    assert len(calls) == 1


@pytest.mark.parametrize('scalar', [int, float])
def test_numeric_mesh_keys_track_content_and_ignore_aliasing(scalar):
    from pythonopenscad.render_cache import RenderCache

    key = RenderCache()._comparable
    rows = [[scalar(0), scalar(1), scalar(2)] for _ in range(100)]
    snapshot = key(rows)
    assert snapshot == key([rows[0]] * len(rows))
    rows[-1][0] = -0.0 if scalar is float else 2 ** 80
    assert key(rows) != snapshot
    rows[-1][0] = 0 if scalar is float else 0.0
    assert key(rows) != snapshot
    rows[-1] = tuple(rows[0])
    assert key(rows) != snapshot
