"""The original comprehensive Manifold conversion model, without opening a window."""
import importlib.util
from pathlib import Path

import manifold3d as m3d
import numpy as np
import pytest
from stl import mesh


def test_original_primitive_gallery(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'examples/primitive_viewer_example.py'
    spec = importlib.util.spec_from_file_location('primitive_viewer_example', source)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    creator = example.PrimitiveCreator()
    models = creator.create_primitive_models()
    assert len(creator.contexts) == 17
    assert sum(model.num_triangles() for model in models) > 0
    for i, context in enumerate(creator.contexts):
        solid = context.get_solid_manifold()
        assert solid.status() == m3d.Error.NoError
        assert solid.volume() > 0
        assert np.isfinite(solid.to_mesh().vert_properties).all()
        path = tmp_path / f'part-{i}.stl'
        context.write_solid_stl(str(path))
        exported = mesh.Mesh.from_file(str(path))
        assert abs(exported.get_mass_properties()[0]) == pytest.approx(solid.volume(), rel=1e-4, abs=1e-5)
    # Historical gallery indices: cube, holed triangle extrusion, filled text.
    assert creator.contexts[4].get_solid_manifold().volume() == pytest.approx(2)
    assert creator.contexts[11].get_solid_manifold().volume() == pytest.approx(10.5)
    assert creator.contexts[15].get_solid_manifold().volume() > 0
