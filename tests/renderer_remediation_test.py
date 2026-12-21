"""Merged review round 1 counterexamples (M1--M14). No native windows."""
import io
import itertools

import manifold3d as m3d
import numpy as np
import pytest
from stl import mesh

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, RenderContextCrossSection, RenderContextManifold, manifold_to_stl
from pythonopenscad.viewer.model import Model


def context(model, renderer=None):
    return model.renderObj(renderer or M3dRenderer())


def solid(model):
    return context(model).get_solid_manifold()


@pytest.mark.parametrize('planar', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('shift', [0, 7])
def test_m1_operand_grouping(planar, reverse, shift):
    factory = p.Square if planar else p.Cube
    a, b = factory(1), factory(1).translate([2, 0, 0])
    clip = factory([3, 1] if planar else [3, 1, 1])
    group = p.Union()(a, b).translate([shift, 0, 0])
    clip = clip.translate([shift, 0, 0])
    operands = [group, clip]
    model = p.Intersection()(*(operands[::-1] if reverse else operands))
    distributed = (a.translate([shift, 0, 0]) * clip) + (b.translate([shift, 0, 0]) * clip)
    if planar:
        model, distributed = model.linear_extrude(height=1), distributed.linear_extrude(height=1)
    result, expected = solid(model), solid(distributed)
    assert result.volume() == pytest.approx(2)
    assert (result - expected).volume() == pytest.approx(0)
    assert (expected - result).volume() == pytest.approx(0)


@pytest.mark.parametrize('kind,volume', [('projection', 2), ('cut', 2), ('offset', 18), ('fill', 2)])
def test_m2_multichild(kind, volume):
    if kind in ('projection', 'cut'):
        model = p.Projection(cut=kind == 'cut')(p.Cube(1, center=True), p.Cube(1, center=True).translate([2, 0, 0]))
    else:
        op = p.Offset(delta=1) if kind == 'offset' else p.Fill()
        model = op(p.Square(1), p.Square(1).translate([4, 0, 0]))
    assert solid(model.linear_extrude(height=1)).volume() == pytest.approx(volume)


@pytest.mark.parametrize('angles,bounds', [([90,0,0], [0,-4,0,2,0,3]), ([0,90,0], [0,0,-2,4,3,0]), ([0,0,90], [-3,0,0,0,2,4])])
def test_m3_euler_axes(angles, bounds):
    np.testing.assert_allclose(solid(p.Cube([2,3,4]).rotate(angles)).bounding_box(), bounds, atol=1e-6)


def test_m3_euler_mixed_vertices():
    points = np.array(list(itertools.product([0,2], [0,3], [0,4])), dtype=float)
    expected = points.copy()
    for axis, angle in enumerate([17,29,43]):
        s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
        i, j = [(1,2),(2,0),(0,1)][axis]
        x, y = expected[:,i].copy(), expected[:,j].copy()
        expected[:,i], expected[:,j] = c*x-s*y, s*x+c*y
    actual = solid(p.Cube([2,3,4]).rotate([17,29,43])).to_mesh().vert_properties[:,:3]
    assert max(min(np.linalg.norm(actual-v, axis=1)) for v in expected) < 1e-5
    assert max(min(np.linalg.norm(expected-v, axis=1)) for v in actual) < 1e-5


def test_m4_scalar_rotation():
    model = p.Square([2,1]).rotate(90).linear_extrude(height=1)
    result = solid(model)
    assert result.volume() == pytest.approx(2)
    np.testing.assert_allclose(result.bounding_box(), [-1,0,0,0,2,1], atol=1e-6)
    np.testing.assert_allclose(result.bounding_box(), solid(p.Square([2,1]).rotate(90,[0,0,1]).linear_extrude(height=1)).bounding_box(), atol=1e-6)


@pytest.mark.parametrize('profile,size,auto,volume', [
    (p.Square([2,1]), [4,2,0], False, 8),
    (p.Square(1), [2,2,0], False, 4),
    (p.Square([2,1]).translate([4,5,0]), [4,0], True, 8),
    (p.Square([2,1]).rotate([0,0,90]).translate([4,5,0]), [2,4], False, 8),
])
def test_m5_planar_resize(profile, size, auto, volume):
    result = solid(profile.resize(size, auto=auto).linear_extrude(height=1))
    assert result.volume() == pytest.approx(volume)
    bounds = result.bounding_box()
    assert bounds[3]-bounds[0] == pytest.approx(size[0])


def test_m5_preserve_3d_resize():
    result = solid(p.Cube([2,3,4]).rotate([0,0,90]).resize([4,2,6]))
    bounds = result.bounding_box()
    np.testing.assert_allclose(np.array(bounds[3:])-bounds[:3], [4,2,6], atol=1e-6)


def test_m6_negative_revolve():
    positive = solid(p.Square(1).translate([2,0,0]).rotate_extrude(_fn=32))
    negative = solid(p.Square(1).translate([-3,0,0]).rotate_extrude(_fn=32))
    assert negative.volume() == pytest.approx(positive.volume())
    assert (positive-negative).volume() == pytest.approx(0, abs=1e-5)
    partial = solid(p.Square(1).translate([-3,0,0]).rotate_extrude(angle=90, _fn=32))
    np.testing.assert_allclose(partial.bounding_box(), [-3,-3,0,0,0,1], atol=1e-6)
    expected = solid(p.Square(1).translate([2,0,0]).rotate_extrude(angle=90, _fn=32)).rotate([0,0,180])
    assert (partial-expected).volume() == pytest.approx(0, abs=1e-5)
    with pytest.raises(ValueError, match='spans'):
        solid(p.Square(2, center=True).rotate_extrude())


@pytest.mark.parametrize('modifier', [p.DEBUG, p.BACKGROUND])
@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('revolve', [False, True])
def test_m7_planar_modifiers(modifier, grouped, revolve):
    profile = p.Square(1)
    if grouped:
        profile = p.Union()(profile, p.Square(1).translate([2,0,0])).translate([2,3,0])
    elif revolve:
        profile = profile.translate([2,0,0])
    profile.add_modifier(modifier)
    ctx2 = context(profile)
    assert isinstance(ctx2, RenderContextCrossSection)
    ctx = context(profile.rotate_extrude(_fn=32) if revolve else profile.linear_extrude(height=1))
    geometry = ctx.get_solid_manifold() if modifier == p.DEBUG else ctx.get_shell_manifold()
    assert geometry.status() == m3d.Error.NoError
    assert geometry.volume() > 0
    assert np.isfinite(Model.from_manifold(geometry).data).all()
    assert np.allclose(geometry.to_mesh().vert_properties[:,9], 0.5)
    if modifier == p.BACKGROUND:
        assert ctx.get_solid_manifold().is_empty()


@pytest.mark.parametrize('wrapper', ['translate','rotate','scale','color'])
@pytest.mark.parametrize('reverse', [False,True])
def test_m8_disabled_wrapper(wrapper, reverse):
    args = {'translate':[2,0,0], 'rotate':[0,0,45], 'scale':[2,2,1], 'color':'red'}
    disabled = getattr(p.Square(1), wrapper)(args[wrapper]).add_modifier(p.DISABLE)
    items = [disabled, p.Square(1)]
    if reverse: items.reverse()
    assert solid(p.Union()(*items).linear_extrude(height=1)).volume() == pytest.approx(1)
    assert solid(p.Union()(disabled).linear_extrude(height=1)).is_empty()


@pytest.mark.parametrize('scale', [0,0.0,[0,0]])
def test_m9_zero_scale(scale):
    result = solid(p.Square(2).linear_extrude(height=3, scale=scale))
    assert result.volume() == pytest.approx(4)
    vertices = result.to_mesh().vert_properties[:,:3]
    top = vertices[np.isclose(vertices[:,2],3)]
    assert len(top) > 0
    np.testing.assert_allclose(top[:,:2], 0, atol=1e-6)
    assert solid(p.Square(2).linear_extrude(height=3)).volume() == pytest.approx(12)


@pytest.mark.parametrize('op', ['fill','offset','projection','cut','intersection','linear','revolve'])
@pytest.mark.parametrize('disabled', [False,True])
def test_m10_empty_propagation(op, disabled):
    planar = op in ('fill','offset','linear','revolve')
    children = [(p.Square(1) if planar else p.Cube(1)).add_modifier(p.DISABLE)] if disabled else []
    factories = {'fill':p.Fill(), 'offset':p.Offset(delta=1), 'projection':p.Projection(),
                 'cut':p.Projection(cut=True), 'intersection':p.Intersection(),
                 'linear':p.Linear_Extrude(height=1), 'revolve':p.Rotate_Extrude()}
    ctx = context(factories[op](*children))
    if op in ('fill','offset','projection','cut'):
        assert isinstance(ctx, RenderContextCrossSection)
        assert sum(s.area() for s in ctx.get_solids()) == 0
    else:
        assert isinstance(ctx, RenderContextManifold)
        assert ctx.get_solid_manifold().is_empty()


def test_m10_background_projection():
    assert solid(p.Cube(1).add_modifier(p.BACKGROUND).projection().linear_extrude(height=1)).is_empty()


@pytest.mark.parametrize('name,alpha,expected', [('transparent',None,0), ('transparent',0.7,0.7), ('red',None,1)])
def test_m11_named_alpha(name, alpha, expected):
    result = solid(p.Color(name, alpha=alpha)(p.Cube(1)))
    assert result.volume() == pytest.approx(1)
    data = Model.from_manifold(result).data.reshape(-1,10)
    np.testing.assert_allclose(data[:,6],expected)


@pytest.mark.parametrize('failure', [False,True])
def test_m12_render_state_recovery(failure):
    renderer = M3dRenderer()
    if failure:
        model = p.Polyhedron(points=[[0,0,0],[1,0,0],[0,1,0]], faces=[[0,1,2]]).add_modifier(p.SHOW_ONLY)
        with pytest.raises(m3d.ManifoldError): context(model, renderer)
    else:
        model = p.Cube(1).add_modifier(p.SHOW_ONLY)
        assert context(model, renderer).get_solid_manifold().volume() == pytest.approx(1)
        model.remove_modifier(p.SHOW_ONLY)
        assert context(model, renderer).get_solid_manifold().volume() == pytest.approx(1)
    assert context(p.Cube(1), renderer).get_solid_manifold().volume() == pytest.approx(1)
    assert not renderer.is_skip_rest()
    chosen = p.Color('red')(p.Cube(1).add_modifier(p.SHOW_ONLY))
    assert context(p.Union()(p.Cube(2),chosen,p.Cube(3)),renderer).get_solid_manifold().volume() == pytest.approx(1)


def stl_vertices(manifold):
    stream = io.BytesIO()
    manifold_to_stl(manifold,'model.stl',file_obj=stream)
    stream.seek(0)
    return mesh.Mesh.from_file('model.stl',fh=stream).vectors


def test_m13_consolidation_ownership():
    obj = p.Union()(p.Cube(1),p.Cube(1).translate([3,0,0]).add_modifier(p.BACKGROUND)).scale([2,3,4]).rotate([17,23,41]).translate([2,5,7])
    original = context(obj)
    expected = [original.get_solid_manifold(),original.get_shell_manifold()]
    current = original
    for _ in range(3):
        current = current.to_single_solid()
        for a,b in zip([current.get_solid_manifold(),current.get_shell_manifold()],expected):
            np.testing.assert_allclose(a.bounding_box(),b.bounding_box(),atol=1e-5)
            assert a.volume() == pytest.approx(b.volume())
            np.testing.assert_allclose(stl_vertices(a),stl_vertices(b),atol=1e-5)
    np.testing.assert_allclose(original.get_solid_manifold().bounding_box(),expected[0].bounding_box())


def test_m14_context_insertion():
    original = context(p.Cube(1).translate([2,0,0]))
    extra = m3d.Manifold.cube().translate([5,0,0])
    extended = original.with_solid(extra).with_shell(extra.translate([3,0,0]))
    assert extended.get_solid_manifold().volume() == pytest.approx(2)
    np.testing.assert_allclose(extended.get_solid_manifold().bounding_box(),[2,0,0,6,1,1])
    np.testing.assert_allclose(extended.get_shell_manifold().bounding_box(),[8,0,0,9,1,1])
    np.testing.assert_allclose(original.get_solid_manifold().bounding_box(),[2,0,0,3,1,1])
    assert original.get_shell_manifold().is_empty()


def test_m7_mixed_debug_regions_do_not_recolor_unrelated_profiles():
    profile = p.Union()(p.Square(1).add_modifier(p.DEBUG),
                        p.Square(1).translate([3,0,0])).rotate([0,0,90]).translate([7,8,0])
    ctxt = context(profile.linear_extrude(height=1))
    assert ctxt.get_solid_manifold().volume() == pytest.approx(2)
    # Shading must preserve regions, not demand independent solid partitions.
    data = ctxt.get_solid_manifold().to_mesh().vert_properties
    assert np.allclose(data[data[:,1] < 10,9],0.5)
    assert np.allclose(data[data[:,1] > 10,9],1.0)


@pytest.mark.parametrize('operation', ['union','difference','intersection'])
def test_m7_debug_boolean_and_consolidation(operation):
    a = p.Square(2).add_modifier(p.DEBUG).translate([2,3,0])
    b = p.Square(1).translate([2,3,0])
    constructor = {'union':p.Union, 'difference':p.Difference, 'intersection':p.Intersection}[operation]
    ctx2 = context(constructor()(a,b)).to_single_solid().to_single_solid()
    result = M3dRenderer()._linear_extrude([ctx2],1)
    assert result.get_solid_manifold().volume() == pytest.approx({'union':4,'difference':3,'intersection':1}[operation])
    assert np.allclose(result.get_solid_manifold().to_mesh().vert_properties[:,9],0.5)


@pytest.mark.parametrize('background', [False,True])
@pytest.mark.parametrize('operation', ['offset','fill'])
def test_m7_planar_consumers_preserve_modifiers(background, operation):
    model = p.Square(1).add_modifier(p.BACKGROUND if background else p.DEBUG)
    model = p.Offset(delta=1)(model) if operation=='offset' else p.Fill()(model)
    result = context(model.linear_extrude(height=1))
    manifold = result.get_shell_manifold() if background else result.get_solid_manifold()
    assert manifold.volume() > 0
    assert np.allclose(manifold.to_mesh().vert_properties[:,9],0.5)
    if background: assert result.get_solid_manifold().is_empty()
