"""Exercise window ownership without requiring a display or a real GL driver."""
import gc
from types import SimpleNamespace

import numpy as np
import pytest

viewer = pytest.importorskip("pythonopenscad.viewer.viewer")
Model, Viewer = viewer.Model, viewer.Viewer


def test_collecting_old_model_cannot_delete_new_windows_buffer(monkeypatch):
    from pythonopenscad.viewer import model
    deleted = []
    monkeypatch.setattr(model.gl, "glDeleteBuffers", lambda n, ids: deleted.extend(ids))
    stale = Model(np.zeros(30))
    stale.gl_ctx = SimpleNamespace(has_3_3=False, has_vbo=True)
    stale.vbo = 1
    stale.cycle = stale
    del stale
    # A later context may have assigned the same numeric name to a new buffer.
    gc.collect()
    assert deleted == []


def test_close_deletes_all_models_in_owner_before_destroy_and_restores(monkeypatch):
    events = []
    current = [9]
    monkeypatch.setattr(Viewer, "_initialized", True)
    monkeypatch.setattr(viewer.glut, "glutGetWindow", lambda: current[0])
    monkeypatch.setattr(viewer.glut, "glutSetWindow", lambda n: current.__setitem__(0, n))
    monkeypatch.setattr(viewer.glut, "glutDestroyWindow", lambda n: events.append(("destroy", n)))
    window = Viewer.__new__(Viewer)
    window.window_id = 3
    window.instance_id = -100
    window.models = [SimpleNamespace(delete=lambda: events.append(("base", current[0])))]
    variant = SimpleNamespace(delete=lambda: events.append(("variant", current[0])))
    window._normal_variants = {"face": [variant]}
    window.close()
    window.close()
    assert events == [("base", 3), ("variant", 3), ("destroy", 3)]
    assert current == [9]


def test_two_windows_can_share_vertices_without_sharing_buffer_names():
    model = Model(np.zeros(30))
    window = Viewer.__new__(Viewer)
    window.use_coalesced_models = False
    first, = window._prepare_models([model])
    first.vbo = 1
    second, = window._prepare_models([model])
    assert second.vbo is None and model.vbo is None
    assert np.shares_memory(first.data, second.data)


def test_model_update_uses_own_context_and_restores_previous(monkeypatch):
    current = [9]
    calls = []
    window = Viewer.__new__(Viewer)
    window.window_id = 3
    window._normal_variants = {}
    window.models = [SimpleNamespace(delete=lambda: calls.append(("delete", current[0])))]
    monkeypatch.setattr(viewer.glut, "glutGetWindow", lambda: current[0])
    monkeypatch.setattr(viewer.glut, "glutSetWindow", lambda n: current.__setitem__(0, n))
    monkeypatch.setattr(viewer.glut, "glutPostRedisplay", lambda: calls.append(("redraw", current[0])))
    monkeypatch.setattr(window, "_set_models", lambda models: setattr(window, "models", models))
    monkeypatch.setattr(window, "_compute_scene_bounds", lambda: None)
    monkeypatch.setattr(window, "_reset_view", lambda: None)
    window.update_models([SimpleNamespace(
        initialize_gl_resources=lambda: calls.append(("upload", current[0])))])
    assert calls == [("delete", 3), ("upload", 3), ("redraw", 3)]
    assert current == [9]
