"""Signatures, help and errors for people and assistants writing models."""
import inspect
import pydoc
import re
import textwrap

import pytest

import pythonopenscad as p
from pythonopenscad import base

CLASSES = [c for c in vars(base).values()
           if inspect.isclass(c) and issubclass(c, base.PoscBase) and hasattr(c, "OSC_API_SPEC")]
A, B = p.Cube(1), p.Sphere(1)


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_signature_matches_the_declared_settings(cls):
    signature = inspect.signature(cls)
    parameters = {k: v for k, v in signature.parameters.items() if k != "provenance"}
    declared = [a for a in cls.OSC_API_SPEC.args if a.init]
    # Dataclasses move keyword-only settings to the end.
    declared.sort(key=lambda a: a.kw_only)
    assert list(parameters) == [a.name for a in declared]
    for arg, parameter in zip(declared, parameters.values()):
        assert parameter.default is (parameter.empty if arg.required else arg.default_value)
        assert parameter.kind is (parameter.KEYWORD_ONLY if arg.kw_only else parameter.POSITIONAL_OR_KEYWORD)
    init = inspect.signature(cls.__init__)
    assert list(init.parameters.values())[1:] == list(signature.parameters.values())
    assert " at 0x" not in str(signature)
    page = pydoc.plain(pydoc.render_doc(cls))
    assert all(f"{a.name}" in page for a in declared)


def test_lowercase_names_are_covered():
    assert {"Difference", "difference", "Linear_Extrude", "linear_extrude"} <= {c.__name__ for c in CLASSES}


@pytest.mark.parametrize("call, hint", [
    (lambda: p.Difference(A, B), "Difference()(shape1, shape2)"),
    (lambda: p.difference(A), "difference()(shape)"),
    (lambda: p.Union([A, B]), "Union()(*shapes)"),
    (lambda: p.Color("red", A), "Color('red')(shape)"),
    (lambda: p.Color(A, "red"), "Color('red')(shape)"),
    (lambda: p.Translate([1, 0, 0], A), "Translate([1, 0, 0])(shape)"),
    (lambda: p.Translate(A), "Translate(v=...)(shape)"),
    (lambda: p.Linear_Extrude(p.Square(1), height=3), "Linear_Extrude(height=3)(shape)"),
    (lambda: p.Linear_Extrude(path=p.Square(1)), "Linear_Extrude()(shape)"),
])
def test_shape_as_setting(call, hint):
    with pytest.raises(TypeError, match=re.escape(hint)) as caught:
        call()
    # Color(shape, ...) used to fail while converting the shape.
    assert isinstance(caught.value, p.ConversionException)


def test_shape_error_lists_settings():
    with pytest.raises(TypeError, match="height=100.0, center=None"):
        p.Linear_Extrude(p.Square(1))
    with pytest.raises(TypeError, match="It has no settings"):
        p.Union(A)
    with pytest.raises(TypeError, match="cannot contain other shapes. Its settings are: size, center=None"):
        p.Cube(B)


def test_other_argument_errors_are_unchanged():
    with pytest.raises(TypeError, match="unexpected keyword argument 'sze'"):
        p.Cube(sze=3)


def test_list_of_shapes():
    with pytest.raises(base.AttemptingToAddNonPoscBaseNode, match=re.escape("Union(...)(*shapes)")):
        p.Union()([A, B])
    assert p.Union()(*[A, B]) == p.Union()(A, B)


@pytest.mark.parametrize("name, hint", [
    ("part.stl", "stl='part.stl'"), ("part.3MF", "three_mf='part.3MF'"), ("part.glb", "glb="),
    ("part.png", "png="), ("part", "help(pythonopenscad.generate_resources)"), ("part.txt", ".scad")])
def test_write_requires_scad(tmp_path, name, hint):
    for path in (tmp_path / name, str(tmp_path / name)):
        with pytest.raises(ValueError, match=re.escape(hint)):
            A.write(path)
    with pytest.raises(ValueError):
        p.generate_resources(A, scad=tmp_path / name, stl=tmp_path / "b.stl")
    assert not list(tmp_path.iterdir())


def test_write_scad(tmp_path):
    for name in ("a.scad", "b.SCAD"):
        A.write(tmp_path / name)
        assert "cube" in (tmp_path / name).read_text()


@pytest.mark.parametrize("module, check", [
    (p, lambda names: names["plate"].measure().size == (40, 20, 4)),
    (p.path, lambda names: names["part"].measure().size == pytest.approx((24, 8, 2)))])
def test_help_examples_run(module, check, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"::\n\n((?:    .*\n|\n)+)", module.__doc__)
    names = {}
    exec(textwrap.dedent(blocks[0]).replace(', png="plate.png"', ''), names)
    assert check(names)
    assert module.__doc__.splitlines()[0] in pydoc.plain(pydoc.render_doc(module))
