"""Polygon input validation before SCAD or Manifold rendering."""
import numpy as np
import pytest

from pythonopenscad.base import Polygon, RequiredParameterNotProvided
from pythonopenscad.m3dapi import M3dRenderer


SQUARE = [(0, 0), (4, 0), (4, 4), (0, 4)]


@pytest.mark.parametrize('paths', [None, [], [[0, 1, 2]]])
def test_polygon_requires_points(paths):
    with pytest.raises(RequiredParameterNotProvided, match='points'):
        Polygon(paths=paths)


@pytest.mark.parametrize('count', [0, 1, 2])
def test_short_implicit_outline(count):
    with pytest.raises(TypeError, match='points'):
        Polygon(SQUARE[:count])


@pytest.mark.parametrize('path', [[], [0, 1], [0, 1, -1], [0, 1, 4],
                                  [0, 1, 2.5], [0, 1, '2'], [0, True, 2]])
def test_invalid_path_after_valid_outline(path):
    with pytest.raises(TypeError, match='paths'):
        Polygon(SQUARE, paths=[[0, 1, 2, 3], path])


@pytest.mark.parametrize('paths', [None, []])
def test_implicit_outline(paths):
    model = Polygon(SQUARE, paths=paths).linear_extrude(height=2)
    assert model.renderObj(M3dRenderer()).get_solid_manifold().volume() == pytest.approx(32)


def test_polygon_with_hole(tmp_path):
    paths = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    polygon = Polygon(SQUARE + [(1, 1), (1, 3), (3, 3), (3, 1)], paths=paths)
    assert polygon.paths == paths.tolist()
    model = polygon.linear_extrude(height=2)
    assert model.renderObj(M3dRenderer()).get_solid_manifold().volume() == pytest.approx(24)
    output = tmp_path / 'hole.scad'
    model.write(str(output))
    assert '[[0,1,2,3],[4,5,6,7]]' in ''.join(output.read_text().split())
