"""Heightmap geometry and optional reference comparisons with OpenSCAD."""
import shutil
import subprocess

import numpy as np
from PIL import Image
import pytest
from stl import mesh

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer


def solid(model):
    result = model.renderObj(M3dRenderer()).get_solid_manifold()
    assert not result.is_empty()
    assert result.genus() == 0
    return result


def test_text(tmp_path):
    data = tmp_path / "terrain.dat"
    data.write_text("# comment\n\n  2 3\n4\t9\n")
    result = solid(p.surface(str(data), center=True, invert=True))
    assert result.bounding_box() == (-.5, -.5, 0, .5, .5, 9)
    assert result.volume() == pytest.approx(4.5)
    assert [0, 0, 4.5] in result.to_mesh().vert_properties[:, :3].tolist()


def test_ragged_negative_grid(tmp_path):
    data = tmp_path / "terrain.dat"
    data.write_text("-2 0 2\n1 2\n")
    result = solid(p.Surface(str(data)))
    assert result.bounding_box() == (0, 0, -3, 2, 1, 2)
    assert result.volume() == pytest.approx(7.25)


@pytest.mark.parametrize("invert", [True, False])
def test_png(tmp_path, invert):
    data = tmp_path / "terrain.png"
    pixels = np.array([[[255, 0, 0, 0], [0, 255, 0, 255]],
                       [[0, 0, 255, 255], [255, 255, 255, 255]]], dtype=np.uint8)
    Image.fromarray(pixels).save(data)
    result = solid(p.Surface(str(data), invert=invert))
    points = result.to_mesh().vert_properties[:, :3]
    expected = np.array([[0, 0, 7.22], [1, 0, 100], [0, 1, 21.26], [1, 1, 71.52]])
    if invert:
        expected[:, 2] *= -1
    for point in expected:
        assert np.isclose(points, point).all(axis=1).any()
    assert result.bounding_box()[2] == pytest.approx(min(expected[:, 2]) - 1)


def test_gray16(tmp_path):
    data = tmp_path / "terrain.png"
    Image.fromarray(np.array([[0, 65535], [1, 1024]], dtype=np.uint16)).save(data)
    points = solid(p.Surface(str(data))).to_mesh().vert_properties[:, :3]
    assert np.isclose(points, [0, 0, 100/65535]).all(axis=1).any()


@pytest.mark.parametrize("text", ["", "# only", "0 1", "1\n2", "1 2\n3 NaN", "0 1\n2 bad"])
def test_invalid_grid(tmp_path, text):
    data = tmp_path / "terrain.dat"
    data.write_text(text)
    with pytest.raises(ValueError):
        p.Surface(str(data)).renderObj(M3dRenderer())


def top_faces(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    top = triangles[np.cross(b-a, c-a)[:, 2] > 0]
    return sorted(sorted(map(tuple, triangle)) for triangle in top)


@pytest.mark.parametrize("kind", ["text", "negative", "png", "inverted"])
def test_openscad_parity(tmp_path, kind):
    openscad = shutil.which("openscad")
    if not openscad:
        pytest.skip("OpenSCAD executable unavailable")
    data = tmp_path / "terrain.dat"
    if kind in ("png", "inverted"):
        data = data.with_suffix(".png")
        Image.fromarray(np.array([[30, 100, 200], [255, 45, 0]], dtype=np.uint8)).save(data)
    elif kind == "negative":
        data.write_text("# terrain\n-2 1 4\n3 0 5\n")
    else:
        data.write_text("2 7 4\n3 9 5\n")
    model = p.Surface(str(data), center=kind in ("text", "png"), invert=kind == "inverted")
    scad, stl = tmp_path / "test.scad", tmp_path / "test.stl"
    model.write(scad)
    subprocess.run([openscad, "--export-format", "binstl", "-o", str(stl), str(scad)],
                   check=True, capture_output=True, timeout=30)
    direct = solid(model)
    reference = solid(p.Import(str(stl)))
    # Before OpenSCAD's August 2026 inversion fix, black was 100/255
    # instead of zero. Correct only that known uniform shift in the reference.
    offset = 0
    if kind == "inverted" and reference.bounding_box()[5] == pytest.approx(100 / 255):
        offset = 100 / 255
    bounds = np.array(reference.bounding_box())
    bounds[[2, 5]] -= offset
    assert direct.bounding_box() == pytest.approx(bounds, abs=1e-5)
    assert direct.volume() == pytest.approx(reference.volume(), rel=1e-5)
    raw = direct.to_mesh()
    np.testing.assert_allclose(top_faces(raw.vert_properties[raw.tri_verts, :3]),
                               top_faces(mesh.Mesh.from_file(str(stl)).vectors - [0, 0, offset]), atol=1e-5)

def test_rgb16(tmp_path):
    import png

    data = tmp_path / "color.png"
    with data.open("wb") as stream:
        png.Writer(2, 2, greyscale=False, bitdepth=16).write(
            stream, [[0, 0, 0, 65535, 65535, 65535], [1, 2, 3, 300, 400, 500]])
    points = solid(p.Surface(str(data))).to_mesh().vert_properties[:, :3]
    value = (0.2126 + 2 * 0.7152 + 3 * 0.0722) * 100 / 65535
    assert np.isclose(points, [0, 0, value]).all(axis=1).any()
