"""SVG profiles through the public Import node and headless renderer."""

import manifold3d as m3d
import pytest

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, RenderContextCrossSection


def test_import_svg_and_extrude_compound_profile(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = 'profile sample.SVG'
    (tmp_path / path).write_text('''
      <svg xmlns="http://www.w3.org/2000/svg" width="40mm" height="30mm" viewBox="0 0 40 30">
        <g fill-rule="evenodd" transform="translate(2 3)">
          <path d="M0 0H20V20H0Z M5 5H15V15H5Z"/>
          <path d="M25 0H30V5H25Z"/>
        </g>
      </svg>
    ''', encoding='utf-8')
    node = p.Import(file=path, convexity=4)
    renderer = M3dRenderer()
    profile = node.renderObj(renderer)
    assert isinstance(profile, RenderContextCrossSection)
    assert profile.get_bbox() == pytest.approx((2, 7, 32, 27))
    assert profile.get_solids()[0].area() == pytest.approx(325)

    model = p.Linear_Extrude(height=2)(node)
    solid = model.renderObj(renderer).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    assert solid.bounding_box() == pytest.approx((2, 7, 0, 32, 27, 2))
    assert sorted(part.volume() for part in solid.decompose()) == pytest.approx([50, 600])
    assert 'import(file="profile sample.SVG", convexity=4)' in str(model)


def test_import_svg_curve(tmp_path):
    path = tmp_path / 'curve.svg'
    path.write_text('''
        <svg width="20mm" height="20mm" viewBox="0 0 20 20">
          <path d="M0 10 A10 10 0 0 1 20 10 Q10 20 0 10Z"/>
        </svg>
    ''', encoding='utf-8')
    model = p.Linear_Extrude(height=1)(p.Import(str(path)))
    solid = model.renderObj(M3dRenderer()).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    assert solid.volume() == pytest.approx(223.746, abs=.35)
    assert solid.bounding_box() == pytest.approx((0, 5, 0, 20, 20, 1))


def test_import_svg_empty_and_disabled(tmp_path):
    path = tmp_path / 'empty.svg'
    path.write_text('<svg><path fill="none" d="M0 0H10V10Z"/></svg>', encoding='utf-8')
    renderer = M3dRenderer()
    assert not p.Import(str(path)).renderObj(renderer).get_solids()
    missing = p.Import(str(tmp_path / 'missing.svg'))
    assert 'missing.svg' in str(missing)
    with pytest.raises(FileNotFoundError):
        missing.renderObj(renderer)
    assert not missing.add_modifier(p.DISABLE).renderObj(renderer).get_solids()


def test_import_svg_rejects_unsupported_element(tmp_path):
    path = tmp_path / 'unsupported.svg'
    path.write_text('<svg><circle r="10"/></svg>', encoding='utf-8')
    node = p.Import(str(path))
    assert 'unsupported.svg' in str(node)
    with pytest.raises(ValueError, match=r'unsupported\.svg.*<circle>'):
        node.renderObj(M3dRenderer())
