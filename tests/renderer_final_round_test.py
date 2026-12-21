"""Final ordinary remediation round: direct skips, empty operands and shading invariance."""
import io

import manifold3d as m3d
import numpy as np
import pytest
from stl import mesh

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, RenderContextCrossSection, RenderContextManifold, manifold_to_stl


def render(model, renderer=None):
    return model.renderObj(renderer or M3dRenderer())


def solid(model):
    return render(model).get_solid_manifold()


@pytest.mark.parametrize('model', [
    p.Cube(1), p.Sphere(r=1), p.Cylinder(h=1,r=1),
    p.Union()(p.Cube(1)), p.Cube(1).translate([1,2,3]),
    p.Cube(1).rotate([10,20,30]), p.Cube(1).scale([2,3,4]),
    p.Color('red')(p.Cube(1)), p.Square(1).linear_extrude(height=1),
    p.Square(1).translate([2,0,0]).rotate_extrude(),
])
def test_n1_direct_disabled_3d_roots(model):
    renderer = M3dRenderer()
    ctx = render(model.add_modifier(p.DISABLE),renderer)
    assert isinstance(ctx,RenderContextManifold)
    assert ctx.get_solid_manifold().is_empty()
    assert ctx.get_solid_manifold().status() == m3d.Error.NoError
    output=io.BytesIO()
    manifold_to_stl(ctx.get_solid_manifold(),'empty.stl',file_obj=output)
    assert len(output.getvalue()) > 0
    assert render(p.Cube(1),renderer).get_solid_manifold().volume() == pytest.approx(1)
    assert renderer.state.depth == 0 and not renderer.is_skip_rest()


@pytest.mark.parametrize('wrapper', ['union','translate','rotate','scale','color'])
def test_n1_direct_disabled_planar_wrapper(wrapper):
    model={'union':lambda:p.Union()(p.Square(1)),
           'translate':lambda:p.Square(1).translate([1,2,0]),
           'rotate':lambda:p.Square(1).rotate(30),
           'scale':lambda:p.Square(1).scale([2,3,1]),
           'color':lambda:p.Color('red')(p.Square(1))}[wrapper]()
    renderer=M3dRenderer()
    ctx=render(model.add_modifier(p.DISABLE),renderer)
    assert isinstance(ctx,RenderContextCrossSection)
    assert sum(obj.area() for obj in ctx.get_solids())==0
    assert solid(model.linear_extrude(height=1)).is_empty()
    assert render(p.Cube(1),renderer).get_solid_manifold().volume()==pytest.approx(1)


@pytest.mark.parametrize('wrapper', ['union','translate'])
@pytest.mark.parametrize('nested', [False,True])
@pytest.mark.parametrize('operation', ['hull','difference','union','intersection'])
@pytest.mark.parametrize('reverse', [False,True])
def test_n2_nested_empty_operands(wrapper,nested,operation,reverse):
    leaf=p.Square(1).add_modifier(p.DISABLE)
    empty=p.Union()(leaf) if wrapper=='union' else p.Translate([2,3,0])(leaf)
    if nested: empty=p.Union()(empty).rotate([0,0,30]).translate([2,4,0])
    operands=[empty,p.Square(1)]
    if reverse: operands.reverse()
    constructor={'hull':p.Hull,'difference':p.Difference,'union':p.Union,'intersection':p.Intersection}[operation]
    result=solid(constructor()(*operands).linear_extrude(height=1))
    expected=0 if operation=='intersection' or operation=='difference' and not reverse else 1
    assert result.status()==m3d.Error.NoError
    assert result.volume()==pytest.approx(expected)


def canonical_stl(manifold):
    stream=io.BytesIO()
    manifold_to_stl(manifold,'model.stl',file_obj=stream)
    stream.seek(0)
    data=mesh.Mesh.from_file('model.stl',fh=stream).vectors
    return np.array(sorted(tuple(sorted(map(tuple,face))) for face in data))


@pytest.mark.parametrize('twist', [0,90,180])
@pytest.mark.parametrize('scale', [1,0.5,[0.5,1.2]])
@pytest.mark.parametrize('transformed', [False,True])
def test_n3_debug_does_not_change_solid(twist,scale,transformed):
    def profile(debug):
        a=p.Square(2)
        if debug: a.add_modifier(p.DEBUG)
        model=p.Union()(a,p.Square(2).translate([1,0,0]))
        return model.rotate([0,0,17]).translate([2,1,0]) if transformed else model
    params=dict(height=3,twist=twist,slices=3,scale=scale)
    plain=solid(profile(False).linear_extrude(**params))
    highlighted=solid(profile(True).linear_extrude(**params))
    external=solid(profile(False).linear_extrude(**params).add_modifier(p.DEBUG))
    for candidate in [highlighted,external]:
        assert (plain-candidate).volume()==pytest.approx(0,abs=1e-5)
        assert (candidate-plain).volume()==pytest.approx(0,abs=1e-5)
        np.testing.assert_allclose(candidate.bounding_box(),plain.bounding_box(),atol=1e-6)
        np.testing.assert_allclose(canonical_stl(candidate),canonical_stl(plain),atol=1e-6)
    assert np.isfinite(highlighted.to_mesh().vert_properties).all()
    alphas=highlighted.to_mesh().vert_properties[:,9]
    assert np.any(np.isclose(alphas,0.5)) and np.any(np.isclose(alphas,1))


@pytest.mark.parametrize('transformed', [False,True])
def test_n4_hull_preserves_debug(transformed):
    a=p.Square(1).add_modifier(p.DEBUG)
    if transformed: a=a.rotate([0,0,30]).translate([2,3,0])
    result=solid(p.Hull()(a).linear_extrude(height=1))
    assert result.volume()==pytest.approx(1,rel=1e-5)
    assert np.allclose(result.to_mesh().vert_properties[:,9],0.5)


def test_n4_mixed_hull_does_not_tint_everything():
    model=p.Hull()(p.Square(1).add_modifier(p.DEBUG),p.Square(1).translate([3,0,0]))
    result=solid(model.linear_extrude(height=1))
    assert result.volume()==pytest.approx(4)
    data=result.to_mesh().vert_properties
    assert np.allclose(data[np.isclose(data[:,0],0),9],0.5)
    assert np.allclose(data[np.isclose(data[:,0],4),9],1)


@pytest.mark.parametrize('negative', [False,True])
def test_n3_revolve_and_background_stay_geometrically_separate(negative):
    def profile(highlight):
        a=p.Square(1)
        if highlight: a.add_modifier(p.DEBUG)
        return p.Union()(a,p.Square(1).translate([0.5,0,0])).translate([-4,0,0] if negative else [2,0,0])
    plain=solid(profile(False).rotate_extrude(angle=90,_fn=32))
    highlighted=solid(profile(True).rotate_extrude(angle=90,_fn=32))
    np.testing.assert_allclose(canonical_stl(highlighted),canonical_stl(plain),atol=1e-6)
    background=profile(True).add_modifier(p.BACKGROUND)
    ctx=render(background.rotate_extrude(angle=90,_fn=32))
    assert ctx.get_solid_manifold().is_empty()
    np.testing.assert_allclose(canonical_stl(ctx.get_shell_manifold()),canonical_stl(plain),atol=1e-6)


def test_n1_skipped_invalid_geometry_is_never_evaluated():
    invalid=p.Polyhedron(points=[[0,0,0],[1,0,0],[0,1,0]],faces=[[0,1,2]])
    ctx=render(p.Translate([1,2,3])(invalid).add_modifier(p.DISABLE))
    assert ctx.get_solid_manifold().is_empty()
