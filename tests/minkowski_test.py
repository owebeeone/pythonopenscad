"""Planar and spatial Minkowski sums through the Manifold backend."""
import manifold3d as m3d
import pytest

import pythonopenscad as p
from pythonopenscad.m3dapi import M3dRenderer, RenderContextCrossSection


def render(*children):
    return p.Minkowski()(*children).renderObj(M3dRenderer())


def test_transformed_three_operand_sum():
    solid = render(
        p.Cube([1, 2, 3]).translate([5, 0, 0]),
        p.Cube(2).translate([-2, 1, 0]),
        p.Cube(1),
    ).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    assert solid.bounding_box() == pytest.approx((3, 1, 0, 7, 6, 6))
    assert solid.volume() == pytest.approx(120)


def test_union_is_one_operand():
    pair = p.Union()(p.Cube(1), p.Cube(1).translate([5, 0, 0]))
    solid = render(pair, p.Cube(1)).get_solid_manifold()
    assert len(solid.decompose()) == 2
    assert solid.volume() == pytest.approx(16)


def test_background_and_disabled_children_do_not_expand_solid():
    ctx = render(p.Cube(2), p.Cube(3).add_modifier(p.DISABLE),
                 p.Cube(4).translate([7, 0, 0]).add_modifier(p.TRANSPARENT))
    assert ctx.get_solid_manifold().volume() == pytest.approx(8)
    assert ctx.get_shell_manifold().bounding_box() == pytest.approx((7, 0, 0, 11, 4, 4))


def test_disabled_only():
    assert render(p.Cube(1).add_modifier(p.DISABLE)).get_solid_manifold().is_empty()


def profile(*children):
    ctx = render(*children)
    assert isinstance(ctx, RenderContextCrossSection)
    return ctx.get_solids()[0]


def test_planar_three_operands_with_transforms():
    result = profile(p.Square([2, 3]).translate([-7, 1, 0]),
                     p.Square(1).translate([3, 4, 0]), p.Square(2))
    assert result.bounds() == pytest.approx((-4, 5, 1, 11))
    assert result.area() == pytest.approx(30)


@pytest.mark.parametrize("size,area,contours", [(1, 96, 2), (7, 289, 1)])
def test_planar_hole_shrinks_or_closes(size, area, contours):
    frame = p.Difference()(p.Square(10), p.Square(6).translate([2, 2, 0]))
    result = profile(frame, p.Square(size))
    assert result.num_contour() == contours
    assert result.area() == pytest.approx(area)


def test_planar_disconnected_union():
    pair = p.Union()(p.Square(1), p.Square(1).translate([5, 0, 0]))
    result = profile(pair, p.Square(1))
    assert result.num_contour() == 2
    assert result.area() == pytest.approx(8)


def test_planar_concave_sum_can_be_extruded():
    def ell():
        return p.Union()(p.Square([6, 1]), p.Square([1, 6]))

    model = p.Minkowski()(ell(), ell()).linear_extrude(height=2)
    solid = model.renderObj(M3dRenderer()).get_solid_manifold()
    assert solid.status() == m3d.Error.NoError
    assert solid.volume() == pytest.approx(138)


def test_planar_rotation_and_thin_profiles():
    rotated = profile(p.Square([2, 4]).rotate([0, 0, 30]), p.Square(1))
    assert rotated.area() == pytest.approx(12 + 3 * 3**0.5)
    thin = profile(p.Square([10, 0.001]), p.Square([1, 0.002]))
    assert thin.area() == pytest.approx(0.033, abs=1e-7)


def test_planar_preview_and_skipped_children():
    ctx = render(p.Square(2), p.Square(9).add_modifier(p.DISABLE),
                 p.Square(4).translate([7, 0, 0]).add_modifier(p.TRANSPARENT))
    assert ctx.get_solids()[0].area() == pytest.approx(4)
    assert ctx.get_shells()[0].bounds() == pytest.approx((7, 0, 11, 4))
    skipped = p.Minkowski()(p.Square(1)).add_modifier(p.DISABLE).renderObj(M3dRenderer())
    assert isinstance(skipped, RenderContextCrossSection)
    assert not skipped.get_solids()


def test_mixed_dimensions_are_rejected():
    with pytest.raises(TypeError, match="planar and spatial"):
        render(p.Cube(1), p.Square(1))
