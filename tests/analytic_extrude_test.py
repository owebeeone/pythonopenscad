"""Constant analytic profiles through both extrusion entry points."""

import ast
import math
import shutil
import subprocess

import manifold3d as m3d
import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad.glb import write_glb
from pythonopenscad.m3dapi import M3dRenderer, RendererState
from pythonopenscad.modifier import DEBUG
from pythonopenscad.render_cache import RenderCache
from pythonopenscad.viewer.model import Model

from components_test import read_glb


path_api = pytest.importorskip("pythonopenscad.path")
pytest.importorskip("pythonopenscad_lofter")
if not hasattr(path_api, "Path"):
    pytest.skip("Requires the local analytic Path API", allow_module_level=True)

from pythonopenscad.path import Contour, EllipticalArc, Line, Path, SourceSegment


def _ring(name, points):
    return Contour(tuple(
        SourceSegment.from_curve(f"{name}-{i}", Line(a, b))
        for i, (a, b) in enumerate(zip(points, points[1:] + points[:1]))
    ))


def _circle(name, center, radius):
    return Contour(tuple(
        SourceSegment.from_curve(
            f"{name}-{i}", EllipticalArc(center, radius, radius * 1j, i * math.pi, math.pi)
        )
        for i in range(2)
    ))


def _curved_profile(center=0j):
    return Path((_circle("outer", center, 2), _circle("opening", center, .8)), tolerance=.02)


def _rectangle(x=1):
    return Path((_ring("outer", (x + 0j, x + 2 + 0j, x + 2 + 3j, x + 3j)),))


def _render(model):
    solid = model.renderObj(M3dRenderer()).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    mesh = solid.to_mesh64()
    assert (mesh.run_flags & 2).all()
    corners = mesh.vert_properties[mesh.tri_verts]
    np.testing.assert_allclose(np.linalg.norm(corners[..., 3:6], axis=-1), 1)
    return solid, corners


def _normals_at(corners, point, face_mask=slice(None)):
    corners = corners[face_mask]
    at_point = np.all(np.isclose(corners[..., :3], point, atol=1e-8), axis=-1)
    return np.unique(np.round(corners[..., 3:6][at_point], 8), axis=0)


def test_linear_offset_taper_twist_normals_and_caps():
    boundary = _curved_profile().offset(.2)
    model = p.Linear_Extrude(height=5, center=True, twist=60, slices=4, scale=(.6, 1.5), path=boundary)
    solid, corners = _render(model)
    assert solid.genus() == 1
    assert solid.bounding_box()[2::3] == (-2.5, 2.5)
    cap = np.ptp(corners[..., 2], axis=1) == 0
    assert cap.any()
    np.testing.assert_array_equal(corners[cap, :, 3:5], 0.)
    np.testing.assert_array_equal(corners[cap, :, 5], np.sign(corners[cap, :, 2]))

    def surface(angle, u, radius):
        rotated = radius * np.exp(1j * (angle - math.pi / 3 * u))
        return np.array([rotated.real * (1 - .4 * u), rotated.imag * (1 + .5 * u), 5 * u - 2.5])

    delta = 1e-5
    for radius, outward in [(2.2, 1), (.6, -1)]:
        point = surface(0, .5, radius)
        tangent = surface(delta, .5, radius) - surface(-delta, .5, radius)
        sweep = surface(0, .5 + delta, radius) - surface(0, .5 - delta, radius)
        unit = outward * np.cross(tangent, sweep)
        normal, = _normals_at(corners, point, ~cap)
        np.testing.assert_allclose(normal, unit / np.linalg.norm(unit), atol=2e-8)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("angle", [90, 360])
def test_rotational_curve_normals_signed_caps_and_seam(sign, angle):
    model = p.rotate_extrude(angle=sign * angle, _fn=12, path=_curved_profile(4 + 0j))
    solid, corners = _render(model)
    theta = np.radians(sign * 30)
    radial = np.array([np.cos(theta), np.sin(theta), 0.])
    np.testing.assert_allclose(_normals_at(corners, 6 * radial), [radial], atol=2e-8)
    np.testing.assert_allclose(_normals_at(corners, 4.8 * radial), [-radial], atol=2e-8)
    seam_normals = _normals_at(corners, [6., 0., 0.])
    if angle == 360:
        boundary = model.path.offset(0)
        profile_vertices = sum(len(piece) - 1 for ring in boundary.sample() for piece in ring)
        assert solid.num_tri() == 2 * 12 * profile_vertices  # Walls only.
        np.testing.assert_allclose(seam_normals, [[1., 0., 0.]])
    else:
        assert solid.genus() == 1  # The opening passes through both end caps.
        assert {tuple(normal) for normal in seam_normals} == {(1, 0, 0), (0, -sign, 0)}
        assert {tuple(normal) for normal in _normals_at(corners, [0., sign * 6., 0.])} == {
            (0, sign, 0), (-1, 0, 0)
        }


@pytest.mark.parametrize("angle", [90, -90, 360, -360])
@pytest.mark.parametrize("side", [-1, 1])
def test_axis_edge_welds_into_legacy_equivalent_solid(angle, side):
    x = 0 if side > 0 else -2
    model = p.Rotate_Extrude(angle=angle, _fn=12, path=_rectangle(x))
    solid, corners = _render(model)
    legacy = p.Rotate_Extrude(angle=angle, _fn=12)(p.Square([2, 3]).translate([x, 0]))
    native = legacy.renderObj(M3dRenderer()).get_solid_manifold()
    assert solid.genus() == 0
    assert solid.volume() == pytest.approx(native.volume())
    np.testing.assert_allclose(solid.bounding_box(), native.bounding_box(), atol=1e-12)
    for z, nz in [(0, -1), (3, 1)]:
        normals = _normals_at(corners, [0, 0, z])
        assert any(np.array_equal(n, [0, 0, nz]) for n in normals)


def test_creases_viewer_and_glb(tmp_path):
    model = p.Color([.2, .4, .8, .6])(p.Linear_Extrude(height=2, path=_rectangle()))
    solid, corners = _render(model)
    target = [1, 0, 0]
    expected = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]]
    np.testing.assert_array_equal(_normals_at(corners, target), expected)
    viewer_model = Model.from_manifold(solid)
    assert viewer_model.provided_normal_coverage() == (True, False)
    data = viewer_model.data.reshape(-1, viewer_model.stride)
    np.testing.assert_array_equal(_normals_at(data[:, [0, 1, 2, 7, 8, 9]], target), expected)

    curved = p.Rotate_Extrude(_fn=12, path=_curved_profile(4 + 0j))
    curved_solid, _ = _render(curved)
    viewer_model = Model.from_manifold(curved_solid)
    viewer_data = viewer_model.data.reshape(-1, viewer_model.stride)
    assert viewer_model.provided_normal_coverage() == (True, False)
    np.testing.assert_allclose(_normals_at(viewer_data[:, [0, 1, 2, 7, 8, 9]], [6., 0., 0.]),
                               [[1., 0., 0.]], atol=1e-7)
    face_data = viewer_model.with_face_normals().data.reshape(-1, viewer_model.stride)
    assert not np.allclose(viewer_data[:, 7:10], face_data[:, 7:10])

    path = tmp_path / "curved.glb"
    write_glb(curved, path)
    document, array = read_glb(path)
    primitive, = document["meshes"][0]["primitives"]
    attrs = primitive["attributes"]
    data = np.column_stack((array(attrs["POSITION"]), array(attrs["NORMAL"])))
    np.testing.assert_allclose(_normals_at(data, [6., 0., 0.]), [[1., 0., 0.]], atol=1e-7)


def _triangle_set(faces, digits):
    return {tuple(sorted(tuple(point) for point in face)) for face in np.round(faces, digits)}


@pytest.mark.parametrize("kind", ["linear", "rotate", "axis", "full"])
def test_scad_mesh_winding_and_direct_geometry(kind, tmp_path):
    if kind == "linear":
        model = p.Linear_Extrude(height=2, twist=30, slices=3, scale=(1.2, .7), path=_curved_profile())
    elif kind == "rotate":
        model = p.Rotate_Extrude(angle=-150, _fn=12, path=_curved_profile(4 + 0j))
    elif kind == "axis":
        model = p.Rotate_Extrude(angle=210, _fn=12, path=_rectangle(0))
    else:
        model = p.Rotate_Extrude(angle=360, _fn=12, path=_curved_profile(4 + 0j))
    direct, corners = _render(model)
    script = model.dumps()
    assert script.startswith("polyhedron(")
    params = {arg.arg: ast.literal_eval(arg.value) for arg in ast.parse(script).body[0].value.keywords}
    points = np.asarray(params["points"])
    faces = np.asarray(params["faces"])
    assert len(points) == direct.num_vert()
    assert _triangle_set(points[faces], 12) == _triangle_set(corners[..., :3], 12)
    a, b, c = points[faces].transpose(1, 0, 2)
    assert np.einsum("ij,ij->", a, np.cross(b, c)) / 6 == pytest.approx(-direct.volume())
    assert eval(repr(model), vars(p)).renderObj(M3dRenderer()).get_solid_manifold().volume() == (
        pytest.approx(direct.volume(), rel=2e-6)
    )

    if openscad := shutil.which("openscad"):
        scad, stl = tmp_path / "model.scad", tmp_path / "model.stl"
        model.write(scad)
        subprocess.run([openscad, "-o", str(stl), str(scad)], check=True, capture_output=True, timeout=30)
        readback = p.Import(str(stl)).renderObj(M3dRenderer()).get_solid_manifold()
        assert readback.status() == m3d.Error.NoError
        assert readback.volume() == pytest.approx(direct.volume(), rel=2e-5)


def test_tessellation_overrides_and_cache():
    profile = _rectangle()
    model = p.Rotate_Extrude(path=profile)
    cache = RenderCache(keep=True)
    renderer = M3dRenderer(state=RendererState(cache=cache))
    parent = p.Union()(model)
    previous = p.POSC_GLOBALS._fn
    try:
        p.POSC_GLOBALS._fn = 8
        base, _ = _render(model)
        assert base.num_tri() == 64
        script = ast.parse(model.dumps(_fn=12).splitlines()[-1])
        faces = next(arg.value for arg in script.body[0].value.keywords if arg.arg == "faces")
        assert len(ast.literal_eval(faces)) == 96
        assert p.POSC_GLOBALS._fn == 8
        first = parent.renderObj(renderer).get_solid_manifold()
        p.POSC_GLOBALS._fn = 12
        second = parent.renderObj(renderer).get_solid_manifold()
        assert first.num_tri() == 64
        assert second.num_tri() == 96
    finally:
        p.POSC_GLOBALS._fn = previous


@pytest.mark.parametrize("cls", [p.Linear_Extrude, p.Rotate_Extrude])
def test_path_and_children_are_mutually_exclusive(cls):
    model = cls(path=_rectangle())
    with pytest.raises(ValueError, match="path= or children"):
        model(p.Square(2))
    with pytest.raises(ValueError, match="path= or children"):
        model.extend(iter([p.Square(2)]))
    model.children().append(p.Square(2))
    with pytest.raises(ValueError, match="path= or children"):
        model.dumps()
    with pytest.raises(ValueError, match="path= or children"):
        model.renderObj(M3dRenderer())
    with pytest.raises(TypeError, match="Path or OffsetBoundary"):
        cls(path="profile.svg")
    legacy = cls()(p.Square(2).translate([2, 0]))
    assert legacy.renderObj(M3dRenderer()).get_solid_manifold().volume() > 0
    assert legacy.OSC_API_SPEC.openscad_name + "(" in legacy.dumps()
    assert cls(path=_rectangle()).add_modifier(DEBUG).dumps().startswith("#polyhedron(")


@pytest.mark.parametrize("options", [
    {"height": 0}, {"height": float("nan")}, {"scale": (0, 1)}, {"scale": -1},
    {"twist": float("inf")}, {"slices": 0}, {"slices": 1, "twist": 180},
])
def test_invalid_linear_options(options):
    with pytest.raises(ValueError):
        p.Linear_Extrude(path=_rectangle(), **options).dumps()


def test_invalid_rotational_profiles_and_options():
    for angle in (0, 361, float("inf")):
        with pytest.raises(ValueError, match=r"abs\(angle\)"):
            p.Rotate_Extrude(angle=angle, path=_rectangle()).dumps()
    with pytest.raises(ValueError, match="crosses"):
        p.Rotate_Extrude(path=_rectangle(-1)).dumps()
    tangent = Path((_circle("outer", 2 + 0j, 2),), tolerance=.02)
    with pytest.raises(ValueError, match="along edges"):
        p.Rotate_Extrude(path=tangent).dumps()

def test_nested_islands_and_inactive_contours():
    def box(name, low, high):
        return _ring(name, (complex(low, low), complex(high, low),
                            complex(high, high), complex(low, high)))

    rings = (box("outer", 0, 10), box("hole", 1, 9), box("island", 3, 7))
    even_odd, _ = _render(p.Linear_Extrude(height=2, path=Path(rings)))
    nonzero, _ = _render(p.Linear_Extrude(height=2, path=Path(rings, fill_rule="nonzero")))
    assert even_odd.volume() == pytest.approx(2 * (100 - 64 + 16))
    assert nonzero.volume() == pytest.approx(200)
    assert len(even_odd.decompose()) == 2


def test_tessellation_options():
    profile = _rectangle()
    coarse, _ = _render(p.Rotate_Extrude(path=profile, _fa=45, _fs=.01))
    fine, _ = _render(p.Rotate_Extrude(path=profile, _fa=30, _fs=.01))
    assert coarse.num_tri() == 8 * 8
    assert fine.num_tri() == 8 * 12

    def linear(**options):
        solid, _ = _render(p.Linear_Extrude(path=profile, height=4, twist=45, **options))
        return solid.num_tri()

    assert linear(_fn=4) == 8 * 4 + 4
    assert linear(_fn=12, slices=3) == 8 * 3 + 4
    assert linear(_fn=-1) == linear()


def test_rotational_tangent_between_profile_samples_is_rejected():
    pieces = tuple(
        SourceSegment.from_curve(
            str(i), EllipticalArc(2 + 0j, 2, 2j, i * math.pi + .123, math.pi)
        )
        for i in range(2)
    )
    profile = Path((Contour(pieces),), tolerance=.02)
    with pytest.raises(ValueError, match="along edges"):
        p.Rotate_Extrude(path=profile).dumps()
