"""A RenderSession shares repeated shapes between renders until it is closed."""
import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad.materials import Material, export_regions, render_regions


@pytest.fixture
def built(monkeypatch):
    """Record the size of every cube that is really built."""
    calls = []
    original = p.M3dRenderer._cube

    def cube(self, size, center=False):
        calls.append(size)
        return original(self, size, center)

    monkeypatch.setattr(p.M3dRenderer, '_cube', cube)
    return calls


def volume(context):
    return context.get_solid_manifold().volume()


def region(name, *shapes, physical=True):
    return p.Module(name)(*shapes).setDescriptor(Material(name, physical))


def arrays(regions):
    result = []
    for name, physical, solid in regions:
        mesh = solid.to_mesh()
        result.append((name, physical, mesh.vert_properties, mesh.tri_verts))
    return result


def assert_same(first, second):
    assert len(first) == len(second) > 0
    for a, b in zip(first, second):
        assert a[:2] == b[:2]
        assert np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3])


def test_equal_shapes_in_separate_renders_are_built_once(built):
    with p.RenderSession() as session:
        first = session.render(p.Union()(p.Cube(1)))
        second = session.render(p.Cube(1).translate([4, 0, 0]))
        assert volume(first) == volume(second) == pytest.approx(1)
        assert second.get_solid_manifold().bounding_box()[0] == pytest.approx(4)
        session.render(p.Cube(1))
    assert len(built) == 1


def test_sessions_do_not_share(built):
    for _ in range(2):
        with p.RenderSession() as session:
            session.render(p.Cube(1))
    assert len(built) == 2


def test_colours_stay_separate():
    with p.RenderSession() as session:
        seen = [session.render(p.Color(c)(p.Cube(1))).get_solid_manifold().to_mesh().vert_properties[0, 6:10]
                for c in ('red', 'blue', 'red')]
    assert np.allclose(seen, [[1, 0, 0, 1], [0, 0, 1, 1], [1, 0, 0, 1]])


def test_edits_between_renders_show_up():
    child = p.Cube(1)
    model = p.Union()(child)
    with p.RenderSession() as session:
        assert volume(session.render(model)) == pytest.approx(1)
        child.size = [2.0, 2.0, 2.0]
        assert volume(session.render(model)) == pytest.approx(8)
        model.append(p.Cube(1).translate([5, 0, 0]))
        assert volume(session.render(model)) == pytest.approx(9)
        child.add_modifier(p.DISABLE)
        assert volume(session.render(model)) == pytest.approx(1)


def test_values_that_cannot_be_compared_are_not_shared_between_renders(built):
    cube = p.Cube(1)
    cube.extra = object()
    with p.RenderSession() as session:
        session.render(cube)
        session.render(cube)
    assert len(built) == 2


@pytest.mark.parametrize('center', [True, False])
def test_true_and_false_options_are_shared(built, center):
    with p.RenderSession() as session:
        for _ in range(2):
            session.render(p.Cube(1, center=center))
    assert len(built) == 1


def test_a_changed_import_is_read_again(tmp_path):
    path = tmp_path / 'part.stl'
    with p.RenderSession() as session:
        for size in (1, 22):
            p.generate_resources(p.Cube(size), stl=path)
            assert volume(session.render(p.Union()(p.Import(file=str(path))))) == pytest.approx(size ** 3)


def test_show_only_does_not_leak_into_the_next_render():
    with p.RenderSession() as session:
        chosen = p.Union()(p.Cube(1), p.Cube(2).add_modifier(p.SHOW_ONLY))
        for _ in range(2):
            assert volume(session.render(chosen)) == pytest.approx(8)
            assert volume(session.render(p.Union()(p.Cube(1), p.Cube(3).translate([5, 0, 0])))) == pytest.approx(28)


def test_a_failed_render_does_not_spoil_the_session(tmp_path):
    with p.RenderSession() as session:
        with pytest.raises(FileNotFoundError):
            session.render(p.Union()(p.Cube(1), p.Surface(file=str(tmp_path / 'missing.dat'))))
        assert volume(session.render(p.Union()(p.Cube(1)))) == pytest.approx(1)


def test_closing_releases_the_shapes_but_not_the_results():
    session = p.RenderSession()
    context = session.render(p.Union()(p.Cube(1)))
    assert not context.api.state.cache.is_empty()
    session.close()
    session.close()
    assert context.api.state.cache.is_empty()
    assert volume(context) == pytest.approx(1)
    for use in (session.render, lambda m: list(session.export_regions(m)),
                lambda m: list(session.render_regions(m)), session.__enter__):
        with pytest.raises(RuntimeError, match='closed'):
            use(*(() if use == session.__enter__ else (p.Cube(1),)))


def parts():
    """Two parts and the whole model, sharing shapes as AnchorSCAD does."""
    def base():
        return p.Color('blue')(p.Cube([8, 8, 2])) - p.Cylinder(h=6, r=1, _fn=16).translate([4, 4, -1])
    lid = p.Color('red')(p.Cube([4, 4, 3]).translate([1, 1, 1]))
    first, second = region('base', base() - lid), region('lid', lid, p.Cube(1).translate([9, 0, 0]))
    ghost = region('ghost', p.Cube(3).translate([20, 0, 0]), physical=False)
    return p.LazyUnion()(first, second, ghost), p.LazyUnion()(first), p.LazyUnion()(second)


def test_regions_match_those_built_without_a_session():
    with p.RenderSession() as session:
        shared = [arrays(session.export_regions(model)) for model in parts()]
    alone = [arrays(export_regions(model)) for model in parts()]
    for a, b in zip(shared, alone):
        assert_same(a, b)


def test_regions_of_one_model_share_shapes(built):
    model = p.LazyUnion()(region('a', p.Cube(1)), region('b', p.Cube(1).translate([3, 0, 0])))
    assert len(list(export_regions(model))) == 2
    assert len(built) == 1
    assert [name for name, _ in render_regions(model)] == ['a', 'b']
    assert len(built) == 2


def test_generate_resources_shares_shapes_between_files(tmp_path, built):
    whole, *separate = parts()
    with p.RenderSession() as session:
        session.generate_resources(whole, stl=tmp_path / 'whole.stl', three_mf=tmp_path / 'whole.3mf')
        count = len(built)
        for i, part in enumerate(separate):
            written = session.generate_resources(part, stl=tmp_path / f'{i}.stl')
            assert written == {'stl': tmp_path / f'{i}.stl'}
    assert len(built) == count
    for i, part in enumerate(separate):
        p.generate_resources(part, stl=tmp_path / f'alone-{i}.stl')
        assert (tmp_path / f'{i}.stl').read_bytes()[84:] == (tmp_path / f'alone-{i}.stl').read_bytes()[84:]


def test_a_repeated_model_is_rendered_once(monkeypatch):
    calls = []
    original = p.M3dRenderer._difference
    monkeypatch.setattr(p.M3dRenderer, '_difference', lambda *a: calls.append(a) or original(*a))
    with p.RenderSession() as session:
        for _ in range(2):
            assert volume(session.render(p.Cube(2) - p.Cube(1))) == pytest.approx(7)
    assert len(calls) == 1


@pytest.mark.parametrize('method', ['render_regions', 'export_regions'])
def test_shared_geometry_can_change_between_regions(method):
    cube = p.Cube(1)
    model = p.LazyUnion()(region('a', cube), region('b', cube))
    with p.RenderSession() as session:
        pending = getattr(session, method)(model)
        for size in (1, 2):
            cube.size = [float(size)] * 3
            result = next(pending)[-1]
            solid = result if method == 'export_regions' else result.get_solid_manifold()
            assert solid.volume() == pytest.approx(size ** 3)
        pending.close()


@pytest.mark.parametrize('regions', [render_regions, export_regions])
def test_region_helpers_accept_render_only_adapter(regions):
    class Adapter:
        def render(self, model):
            return model.renderObj(p.M3dRenderer())

    assert len(list(regions(p.Cube(1), session=Adapter()))) == 1


def test_suspended_and_interrupted_exports_do_not_capture_other_renders():
    cube = p.Cube(1)
    model = p.LazyUnion()(region('a', cube), region('b', cube))
    with p.RenderSession() as session:
        pending = session.export_regions(model)
        assert next(pending)[2].volume() == pytest.approx(1)
        assert not session._cache._shape_ids
        cube.size = [2., 2., 2.]
        assert volume(session.render(cube)) == pytest.approx(8)
        assert next(pending)[2].volume() == pytest.approx(8)
        pending.close()
        assert not session._cache._shape_ids
        cube.size = [3., 3., 3.]
        assert [r[2].volume() for r in session.export_regions(model)] == pytest.approx([27, 27])


def test_failed_region_export_drops_comparisons(tmp_path):
    cube = p.Cube(1)
    model = p.LazyUnion()(region('a', cube), region('b', p.Surface(file=str(tmp_path / 'missing.dat'))))
    with p.RenderSession() as session:
        with pytest.raises(FileNotFoundError):
            list(session.export_regions(model))
        assert not session._cache._shape_ids
        cube.size = [2., 2., 2.]
        assert volume(session.render(cube)) == pytest.approx(8)


@pytest.mark.parametrize('method', ['render_regions', 'export_regions'])
def test_mesh_edit_between_regions(method):
    mesh = p.Polyhedron(points=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                        faces=[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    model = p.LazyUnion()(region('a', mesh), region('b', mesh))
    with p.RenderSession() as session:
        pending = getattr(session, method)(model)
        for n in (1, 2):
            mesh.points[1][0] = float(n)
            result = next(pending)[-1]
            solid = result if method == 'export_regions' else result.get_solid_manifold()
            assert solid.volume() == pytest.approx(n / 6)
        pending.close()
