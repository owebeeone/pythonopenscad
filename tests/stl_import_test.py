"""STL input through the public Import node."""
from zipfile import ZipFile

import manifold3d as m3d
import numpy as np
import pytest
from stl import Mode, mesh

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, manifold_to_stl
from pythonopenscad.threemf import write_3mf


def render(obj):
    return obj.renderObj(M3dRenderer()).get_solid_manifold()


@pytest.mark.parametrize('mode', [Mode.ASCII, Mode.BINARY])
def test_import_stl(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    path = 'cube sample.STL'
    manifold_to_stl(m3d.Manifold.cube((2, 3, 4)), path, mode=mode)
    model = p.Import(file=path, convexity=4).translate([5, -2, 1])
    solid = render(model)
    assert solid.status() == m3d.Error.NoError
    assert solid.volume() == pytest.approx(24)
    assert solid.bounding_box() == pytest.approx((5, -2, 1, 7, 1, 5))
    assert 'import(' in str(model)
    cut = p.Difference()(model, p.Cube(1).translate([5, -2, 1]))
    assert render(cut).volume() == pytest.approx(23)
    write_3mf(cut, tmp_path / 'out.3mf')
    with ZipFile(tmp_path / 'out.3mf') as archive:
        assert '3D/3dmodel.model' in archive.namelist()


def test_multi_solid_ascii(tmp_path):
    paths = [tmp_path / f'{i}.stl' for i in range(2)]
    for i, path in enumerate(paths):
        manifold_to_stl(m3d.Manifold.cube().translate((3*i, 0, 0)), str(path), mode=Mode.ASCII)
    combined = tmp_path / 'combined.stl'
    combined.write_bytes(b''.join(path.read_bytes() for path in paths))
    solid = render(p.Import(str(combined)))
    assert len(solid.decompose()) == 2
    assert solid.volume() == pytest.approx(2)


def test_disabled_import_does_not_open_file(tmp_path):
    obj = p.Import(str(tmp_path / 'missing.stl'))
    with pytest.raises(FileNotFoundError):
        render(obj)
    assert render(obj.add_modifier(p.DISABLE)).is_empty()


@pytest.mark.parametrize('ext', ['svg', 'dxf', 'off', 'unknown'])
def test_other_formats_still_allow_scad_output(ext):
    obj = p.Import('shape.' + ext)
    assert 'shape.' + ext in str(obj)
    with pytest.raises(NotImplementedError, match='STL'):
        obj.renderObj(M3dRenderer())


@pytest.mark.parametrize('kind', ['empty', 'garbage', 'open', 'nonfinite'])
def test_invalid_stl(tmp_path, kind):
    path = tmp_path / 'broken.stl'
    if kind in ('empty', 'garbage'):
        path.write_bytes(b'' if kind == 'empty' else b'invalid')
    else:
        triangle = mesh.Mesh(np.zeros(1, dtype=mesh.Mesh.dtype))
        triangle.vectors[0] = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        if kind == 'nonfinite':
            triangle.vectors[0, 0, 0] = np.nan
        triangle.save(str(path), mode=Mode.BINARY)
    with pytest.raises(ValueError, match='broken.stl'):
        render(p.Import(str(path)))
