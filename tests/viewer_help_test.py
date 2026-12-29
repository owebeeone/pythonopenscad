from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from pythonopenscad.viewer import viewer
from pythonopenscad.viewer._help_overlay import _help_panel, help_columns


def _viewer_without_gl(monkeypatch):
    monkeypatch.setattr(viewer.Viewer, "__post_init__", lambda self: None)
    return viewer.Viewer(models=[])


def test_literal_question_mark_toggles_without_console_output(monkeypatch, capsys):
    redisplay = Mock()
    monkeypatch.setattr(viewer.glut, "glutPostRedisplay", redisplay)
    monkeypatch.setattr(viewer.glut, "glutGetModifiers", lambda: 0)
    instance = _viewer_without_gl(monkeypatch)
    instance.material_names = ("Body",)
    instance.hidden_materials = set()
    instance.material_index = 0

    instance._keyboard_callback(b"/", 0, 0)
    assert not instance._show_help
    redisplay.assert_not_called()

    instance._keyboard_callback(b"?", 0, 0)
    assert instance._show_help
    instance._keyboard_up_callback(b"?", 0, 0)
    instance._keyboard_callback(b"?", 0, 0)
    assert not instance._show_help
    assert redisplay.call_count == 2
    assert instance.material_index == 0
    assert not instance.hidden_materials
    assert not capsys.readouterr().out


def test_shifted_slash_and_f1_handle_repeat_and_release(monkeypatch):
    redisplay = Mock()
    monkeypatch.setattr(viewer.glut, "glutPostRedisplay", redisplay)
    shift = viewer.glut.GLUT_ACTIVE_SHIFT
    ctrl = viewer.glut.GLUT_ACTIVE_CTRL
    modifiers = Mock(return_value=shift | ctrl)
    monkeypatch.setattr(viewer.glut, "glutGetModifiers", modifiers)

    instance = _viewer_without_gl(monkeypatch)
    instance.material_names = ()
    instance._keyboard_tracks_release = True
    instance._special_tracks_release = True

    instance._keyboard_callback(b"/", 0, 0)
    assert not instance._show_help

    modifiers.return_value = shift
    instance._keyboard_callback(b"/", 0, 0)
    assert instance._show_help
    instance._keyboard_callback(b"?", 0, 0)
    assert instance._show_help
    instance._keyboard_up_callback(b"/", 0, 0)
    instance._keyboard_callback(b"?", 0, 0)
    assert not instance._show_help
    instance._keyboard_up_callback(b"?", 0, 0)

    instance._special_callback(viewer.glut.GLUT_KEY_F2, 0, 0)
    assert not instance._show_help
    f1 = viewer.glut.GLUT_KEY_F1
    instance._special_callback(f1, 0, 0)
    instance._special_callback(f1, 0, 0)
    assert instance._show_help
    instance._special_up_callback(f1, 0, 0)
    instance._special_callback(f1, 0, 0)
    assert not instance._show_help
    assert redisplay.call_count == 4


def test_help_lists_available_controls():
    def controls(**options):
        return {key: label for column in help_columns(**options)
                for _, rows in column for key, label in rows}

    plain = controls(wheel=False, msaa=False, shaders=False, materials=0)
    assert {"e", "Wheel", "a", "h", "m / M"}.isdisjoint(plain)
    assert {"c", "Left drag", "Right drag", "Middle drag", "= / -", "* / &", "? / F1"} <= plain.keys()

    enabled = controls(wheel=True, msaa=True, shaders=True, materials=3)
    assert {"Wheel", "a", "h", "[ / ]", "m / M", "1-3", "0"} <= enabled.keys()
    assert "c" not in enabled


def test_help_panel_is_opaque_and_fits_the_window():
    columns = help_columns(wheel=True, msaa=True, shaders=True, materials=3)
    for width, height in ((800, 600), (480, 340)):
        panel_w, panel_h, pixels = _help_panel(columns, width, height)
        assert panel_w < width and panel_h < height
        image = Image.frombytes("RGBA", (panel_w, panel_h), pixels)
        assert image.getextrema()[3] == (255, 255)
        assert image.getpixel((1, 1)) == (0, 0, 0, 255)
        assert any(min(r, g, b) > 180 for r, g, b, _ in image.getdata())


def test_overlays_show_normal_state_without_affecting_offscreen(monkeypatch):
    instance = _viewer_without_gl(monkeypatch)
    instance._show_help = True
    instance.gl_ctx = SimpleNamespace(has_shader=False)
    instance.material_names = ()
    instance.hidden_materials = set()
    instance._provided_normal_materials = {None}
    instance._computed_normal_materials = {None}
    instance.use_shaders = False
    instance.show_axes = False
    for name in ("_print_status_once", "_setup_view", "_draw_bounding_box"):
        monkeypatch.setattr(instance, name, Mock())
    monkeypatch.setattr(instance, "_visible_models", lambda mode: [])
    monkeypatch.setattr(instance, "_is_core_profile", lambda: False)
    monkeypatch.setattr(viewer.gl, "glClearColor", Mock())
    monkeypatch.setattr(viewer.gl, "glClear", Mock())
    monkeypatch.setattr(viewer.gl, "glGetIntegerv", lambda param: np.array([0, 0, 800, 600]))
    displayed = []
    monkeypatch.setattr(viewer, "draw_help_overlay", lambda *args: displayed.append(("help", args[-1])))
    monkeypatch.setattr(viewer.glut, "glutSwapBuffers", lambda: displayed.append("swap"))
    monkeypatch.setattr(viewer.glut, "glutSetWindowTitle", Mock())
    monkeypatch.setattr(viewer.glut, "glutPostRedisplay", Mock())

    instance._display_callback(offscreen=True)
    assert displayed == []
    instance._display_callback()
    assert displayed == [("help", "Provided normals"), "swap"]

    instance._keyboard_callback(b"n", 0, 0)
    instance._display_callback()
    assert displayed[-2:] == [("help", "Computed normals"), "swap"]
    instance._show_help = False
    displayed.clear()
    instance._display_callback()
    instance._keyboard_callback(b"N", 0, 0)
    instance._display_callback()
    assert displayed == ["swap", "swap"]
    instance._show_help = True
    instance._display_callback()
    assert displayed[-2:] == [("help", "Face normals"), "swap"]
    instance._keyboard_callback(b"n", 0, 0)
    instance._display_callback()
    assert displayed[-2:] == [("help", "Provided normals"), "swap"]
    assert "n / N" in {key for col in help_columns(wheel=False, msaa=False, shaders=True, materials=0)
                       for _, rows in col for key, _ in rows}


def test_missing_normals_default_to_face_and_label_fallback(monkeypatch):
    instance = _viewer_without_gl(monkeypatch)
    instance.use_coalesced_models = False
    missing = viewer.Model(np.array([
        [0, 0, 0, .2, .4, .8, 1], [1, 0, 0, .2, .4, .8, 1], [0, 1, 0, .2, .4, .8, 1],
    ]).ravel(), stride=7, material_name="Missing")
    supplied = viewer.Model(np.array([
        [0, 0, 1, .2, .4, .8, 1, 0, 1, 0], [1, 0, 1, .2, .4, .8, 1, 0, 1, 0],
        [0, 1, 1, .2, .4, .8, 1, 0, 1, 0],
    ]).ravel(), material_name="Stored")
    instance._set_models([missing])
    assert instance.normal_mode is viewer.NormalMode.FACE
    assert instance._normal_mode_label() == "Face normals (fallback)"
    instance._keyboard_callback(b"n", 0, 0)
    assert instance.normal_mode is viewer.NormalMode.FACE

    instance._set_models([missing, supplied])
    assert instance.normal_mode is viewer.NormalMode.PROVIDED
    assert instance._normal_mode_label() == "Provided normals (face fallback)"
    instance.hidden_materials = {"Stored"}
    assert instance._normal_mode_label() == "Face normals (fallback)"
    instance.hidden_materials = {"Missing"}
    assert instance._normal_mode_label() == "Provided normals"


def test_face_is_initial_mode_when_mesh_has_no_provided_normals(monkeypatch):
    import manifold3d as m3d

    instance = _viewer_without_gl(monkeypatch)
    raw = m3d.Manifold.cube().set_properties(7, lambda p, old: [0, 0, 0, .2, .4, .8, 1])
    model = viewer.Model.from_manifold(raw)
    instance._set_models([model])
    assert instance.normal_mode is viewer.NormalMode.FACE
    assert instance._normal_mode_label() == "Face normals (fallback)"
    monkeypatch.setattr(viewer.glut, "glutSetWindowTitle", Mock())
    monkeypatch.setattr(viewer.glut, "glutPostRedisplay", Mock())
    instance._keyboard_callback(b"n", 0, 0)
    assert instance.normal_mode is viewer.NormalMode.COMPUTED
    assert instance._normal_mode_label() == "Computed normals"
    instance._keyboard_callback(b"n", 0, 0)
    assert instance.normal_mode is viewer.NormalMode.FACE
