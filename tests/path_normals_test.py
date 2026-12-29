"""Source-curve shading through public Import, Linear_Extrude, and GLB."""

import math

import ezdxf
import manifold3d as m3d
import numpy as np
import pytest

import pythonopenscad as p
from pythonopenscad.glb import write_glb
from pythonopenscad.m3dapi import M3dRenderer
from pythonopenscad.modifier import DEBUG, TRANSPARENT
from pythonopenscad.render_cache import share

from components_test import read_glb


RADIUS = 4.8
HEIGHT = 6.5
TWIST = 40.
SCALE = np.array([.7, 1.4])
SLICES = 11


def _svg_lens(path, angle, *, hole=False):
    q = RADIUS * math.cos(math.radians(angle / 2))
    outer = f"M0 {-q} A {RADIUS} {RADIUS} 0 0 1 0 {q} A {RADIUS} {RADIUS} 0 0 1 0 {-q} Z"
    cut = " M0 -2 A 2 2 0 0 1 0 2 A 2 2 0 0 1 0 -2 Z" if hole else ""
    path.write_text(f'<svg width="24mm" height="24mm" viewBox="-12 -12 24 24">'
                    f'<path fill-rule="evenodd" d="{outer}{cut}"/></svg>')
    return p.Import(str(path)).translate([-12, -12, 0]), q


def _sweep(point, height, *, twist=TWIST, scale=SCALE, centered=True):
    u = height / HEIGHT
    cos, sin = np.cos(np.radians(-twist * u)), np.sin(np.radians(-twist * u))
    rotated = np.array(((cos, -sin), (sin, cos))) @ point
    return np.r_[rotated * (1 + (np.asarray(scale) - 1) * u),
                 height - (HEIGHT / 2 if centered else 0.)]


def _normal_from_differences(center, point, height, *, radius=RADIUS, inner=False,
                             transform=np.eye(2)):
    angle = np.arctan2(*(np.linalg.solve(transform, point) - center)[::-1])
    step = 1e-5

    def surface(theta, z):
        radial = radius * np.array([np.cos(theta), np.sin(theta)])
        return _sweep(transform @ (center + radial), z)

    around = surface(angle + step, height) - surface(angle - step, height)
    rising = surface(angle, height + step) - surface(angle, height - step)
    vector = np.cross(around, rising) * (-1 if inner else np.sign(np.linalg.det(transform)))
    return vector / np.linalg.norm(vector)


def _corners(manifold):
    mesh = manifold.to_mesh64()
    return mesh.vert_properties[mesh.tri_verts]


def _side_normals(points, normals, target):
    side = np.ptp(points[:, :, 2], axis=1) > 1e-7
    at = np.linalg.norm(points - target, axis=2) < 2e-6
    return np.unique(np.round(normals[at & side[:, None]], 7), axis=0)


def _assert_same_triangles(a, b):
    def triangle_keys(manifold):
        return sorted(tuple(sorted(map(tuple, np.round(triangle, 10))))
                      for triangle in _corners(manifold)[:, :, :3])

    assert triangle_keys(a) == triangle_keys(b)
    assert a.num_vert() == b.num_vert()
    assert a.volume() == pytest.approx(b.volume(), rel=1e-10)
    assert a.bounding_box() == pytest.approx(b.bounding_box(), abs=1e-10)


@pytest.mark.parametrize("angle", [0., 30.])
def test_svg_tangential_join_and_real_glb(tmp_path, monkeypatch, angle):
    import pythonopenscad.m3dapi as api

    outline, q = _svg_lens(tmp_path / "lens.svg", angle, hole=True)
    extrude = p.Linear_Extrude(height=HEIGHT, twist=TWIST, scale=SCALE, slices=SLICES, center=True)
    model = p.Color(c=[.2, .5, .7, .65])(extrude(outline))
    assert "linear_extrude(" in str(model) and "import(" in str(model) and "polyhedron(" not in str(model)
    manifold = model.renderObj(M3dRenderer()).get_solid_manifold()
    assert manifold.status() == m3d.Error.NoError and manifold.genus() == 1
    mesh = manifold.to_mesh64()
    assert (mesh.run_flags & 2).all()

    z = HEIGHT * 4 / (SLICES + 1)
    seam = np.array([0., -q])
    point = _sweep(seam, z)
    offset = RADIUS * math.sin(math.radians(angle / 2))
    expected = np.array([_normal_from_differences(np.array([x, 0.]), seam, z)
                         for x in ((-offset, offset) if angle else (0.,))])
    corners = _corners(manifold)
    normals = _side_normals(corners[:, :, :3], corners[:, :, 3:6], point)
    assert normals.shape == (len(expected), 3)
    for unit in expected:
        assert np.max(normals @ unit) == pytest.approx(1., abs=1e-6)
    # The inner contour's normal points into the opening.
    hole = np.array([0., -2.])
    inner = _side_normals(corners[:, :, :3], corners[:, :, 3:6], _sweep(hole, z))
    assert inner.shape == (1, 3)
    np.testing.assert_allclose(inner[0], _normal_from_differences(np.zeros(2), hole, z,
                                                                radius=2., inner=True), atol=2e-6)

    cap = np.ptp(corners[:, :, 2], axis=1) == 0.
    assert np.count_nonzero(cap)
    np.testing.assert_array_equal(corners[cap, :, 3:5], 0.)
    np.testing.assert_allclose(corners[cap, :, 5], np.sign(corners[cap, :, 2]), atol=1e-10)
    np.testing.assert_allclose(corners[:, :, 6:10], np.broadcast_to([.2, .5, .7, .65], corners[:, :, 6:10].shape))

    path = tmp_path / "curved.glb"
    write_glb(model, path)
    doc, array = read_glb(path)
    primitive, = doc["meshes"][0]["primitives"]
    attr, faces = primitive["attributes"], array(primitive["indices"]).reshape(-1, 3)
    exported = _side_normals(array(attr["POSITION"])[faces], array(attr["NORMAL"])[faces], point)
    np.testing.assert_allclose(exported, normals, atol=2e-6)
    assert doc["materials"][0]["alphaMode"] == "BLEND"

    monkeypatch.setattr(api, "with_curve_normals", lambda *args: None)
    baseline = model.renderObj(M3dRenderer()).get_solid_manifold()
    _assert_same_triangles(baseline, manifold)
    if angle:
        naive = _corners(baseline)
        assert len(_side_normals(naive[:, :, :3], naive[:, :, 3:6], point)) == 1


def test_dxf_circle_normals_through_reflection_and_stl(tmp_path):
    from pythonopenscad.m3dapi import manifold_to_stl

    drawing = ezdxf.new()
    drawing.modelspace().add_circle((0, 0), RADIUS)
    path = tmp_path / "curve.dxf"
    drawing.saveas(path)
    outline = p.Import(str(path)).scale([-1.3, .8, 1.])
    extrude = p.Linear_Extrude(height=HEIGHT, twist=TWIST, scale=SCALE, slices=SLICES, center=True)
    solid = extrude(outline).renderObj(M3dRenderer()).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    # Circle sample at angle zero is exactly (-1.3 * radius, 0) after reflection.
    transform = np.diag([-1.3, .8])
    base = transform @ [RADIUS, 0.]
    z = HEIGHT * 7 / (SLICES + 1)
    corners = _corners(solid)
    unit, = _side_normals(corners[:, :, :3], corners[:, :, 3:6], _sweep(base, z))
    expected = _normal_from_differences(np.zeros(2), base, z, transform=transform)
    np.testing.assert_allclose(unit, expected, atol=2e-6)
    stl_path = str(tmp_path / "curve.stl")
    manifold_to_stl(solid, stl_path)
    recovered = p.Import(stl_path).renderObj(M3dRenderer()).get_solid_manifold()
    assert recovered.volume() == pytest.approx(solid.volume(), rel=1e-6)


def test_dxf_rational_spline_generates_analytic_normals(tmp_path):
    drawing = ezdxf.new()
    model = drawing.modelspace()
    r = RADIUS
    model.add_rational_spline([(r, 0), (r, r), (0, r)], [1, math.sqrt(.5), 1], degree=2)
    model.add_line((0, r), (0, 0))
    model.add_line((0, 0), (r, 0))
    path = tmp_path / "spline.dxf"
    drawing.saveas(path)
    outline = p.Import(str(path))
    extrude = p.Linear_Extrude(height=HEIGHT, twist=TWIST, scale=SCALE, slices=SLICES, center=True)
    profile_solid = extrude(outline)
    solid = profile_solid.renderObj(M3dRenderer()).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    xy = np.full(2, r * math.sqrt(.5))
    z = HEIGHT / 2
    corners = _corners(solid)
    unit, = _side_normals(corners[:, :, :3], corners[:, :, 3:6], _sweep(xy, z))
    np.testing.assert_allclose(unit, _normal_from_differences(np.zeros(2), xy, z), atol=2e-6)
    # Check that Manifold carries the authored data through a subsequent
    # nonuniform 3D transform as directions, using the inverse transpose.
    transform = np.array([1.1, 1.3, .9])
    transformed = p.Scale(transform)(profile_solid).renderObj(M3dRenderer()).get_solid_manifold()
    corners = _corners(transformed)
    moved, = _side_normals(corners[:, :, :3], corners[:, :, 3:6], transform * _sweep(xy, z))
    expected = unit / transform
    np.testing.assert_allclose(moved, expected / np.linalg.norm(expected), atol=2e-6)


@pytest.mark.parametrize("case", ["boolean", "apex", "overlap", "polygon"])
def test_path_normals_falls_back_without_a_verified_boundary(tmp_path, monkeypatch, case):
    import pythonopenscad.m3dapi as api

    path = tmp_path / "shape.svg"
    outline, _ = _svg_lens(path, 30.)
    if case == "boolean":
        outline = p.Difference()(outline, p.Circle(1))
    elif case == "overlap":
        text = path.read_text()
        path.write_text(text.replace("</svg>", '<path d="M 0 -1 H 8 V 2 H 0 Z"/></svg>'))
    elif case == "polygon":
        outline = p.Square(3)
    scale = (0., 0.) if case == "apex" else (1., 1.)
    operation = p.Linear_Extrude(height=HEIGHT, scale=scale)(outline)
    production = api.with_curve_normals
    attempts = []

    def traced(*args):
        result = production(*args)
        attempts.append(result)
        return result

    monkeypatch.setattr(api, "with_curve_normals", traced)
    rendered = operation.renderObj(M3dRenderer()).get_solid_manifold()
    assert rendered.status() == m3d.Error.NoError and rendered.volume() > 0
    assert attempts == ([None] if case == "apex" else [])
    monkeypatch.setattr(api, "with_curve_normals", lambda *args: None)
    legacy = operation.renderObj(M3dRenderer()).get_solid_manifold()
    _assert_same_triangles(rendered, legacy)
    np.testing.assert_array_equal(_corners(rendered), _corners(legacy))


@pytest.mark.parametrize("modifier", [DEBUG, TRANSPARENT])
def test_path_normals_with_preview_modifiers_and_shared_import(tmp_path, monkeypatch, modifier):
    import pythonopenscad.m3dapi as api
    outline, q = _svg_lens(tmp_path / "preview.svg", 30.)
    profile = share(outline.add_modifier(modifier))
    extruded = p.Linear_Extrude(height=HEIGHT, twist=TWIST, scale=SCALE, slices=SLICES, center=True)(profile)

    def render():
        result = extruded.renderObj(M3dRenderer())
        return result.get_shell_manifold() if modifier is TRANSPARENT else result.get_solid_manifold()

    solid = render()
    corners = _corners(solid)
    point = _sweep([0., -q], HEIGHT / 2)
    normals = _side_normals(corners[:, :, :3], corners[:, :, 3:6], point)
    assert normals.shape == (2, 3)
    assert np.any(corners[:, :, 9] == .5)
    if modifier is TRANSPARENT:
        np.testing.assert_allclose(corners[:, :, 9], .5)

    def alpha_by_position(manifold):
        data = _corners(manifold).reshape(-1, 10)
        return {(*position, alpha) for position, alpha in zip(np.round(data[:, :3], 10), data[:, 9])}

    monkeypatch.setattr(api, "with_curve_normals", lambda *args: None)
    assert alpha_by_position(render()) == alpha_by_position(solid)
