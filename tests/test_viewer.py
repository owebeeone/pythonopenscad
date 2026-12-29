import pytest
import numpy as np
import os

# Try to import the viewer module
try:
    from pythonopenscad.viewer.viewer import Model, Viewer, BoundingBox
    HAS_VIEWER = True
except ImportError:
    HAS_VIEWER = False

# Skip all tests if OpenGL is not available
pytestmark = pytest.mark.skipif(not HAS_VIEWER, reason="Viewer module not available")

def test_bounding_box():
    """Test BoundingBox functionality."""
    # Create a bounding box
    bbox = BoundingBox()
    
    # Test initial values
    assert np.all(bbox.min_point == np.array([float('inf'), float('inf'), float('inf')]))
    assert np.all(bbox.max_point == np.array([float('-inf'), float('-inf'), float('-inf')]))
    
    # Update min and max points
    bbox.min_point = np.array([-1.0, -2.0, -3.0])
    bbox.max_point = np.array([4.0, 5.0, 6.0])
    
    # Test size
    np.testing.assert_array_equal(bbox.size, np.array([5.0, 7.0, 9.0]))
    
    # Test center
    np.testing.assert_array_equal(bbox.center, np.array([1.5, 1.5, 1.5]))
    
    # Test diagonal
    assert abs(bbox.diagonal - np.sqrt(5**2 + 7**2 + 9**2)) < 1e-6
    
    # Test contains_point
    assert bbox.contains_point(np.array([0.0, 0.0, 0.0]))
    assert bbox.contains_point(np.array([4.0, 5.0, 6.0]))
    assert not bbox.contains_point(np.array([10.0, 0.0, 0.0]))
    
    # Test union
    other_bbox = BoundingBox(
        min_point=np.array([0.0, 0.0, 0.0]),
        max_point=np.array([10.0, 10.0, 10.0])
    )
    
    union_bbox = bbox.union(other_bbox)
    np.testing.assert_array_equal(union_bbox.min_point, np.array([-1.0, -2.0, -3.0]))
    np.testing.assert_array_equal(union_bbox.max_point, np.array([10.0, 10.0, 10.0]))

def test_model_creation():
    """Test Model creation with triangle data."""
    # Create a simple triangle
    vertex_data = np.array([
        # position (3)     # color (4)                # normal (3)
        -0.5, -0.5, 0.0,   1.0, 0.0, 0.0, 1.0,       0.0, 0.0, 1.0,
        0.5, -0.5, 0.0,    1.0, 0.0, 0.0, 1.0,       0.0, 0.0, 1.0,
        0.0, 0.5, 0.0,     1.0, 0.0, 0.0, 1.0,       0.0, 0.0, 1.0
    ], dtype=np.float32)
    
    # Create a model
    model = Model(vertex_data, num_points=3)
    
    # Test model properties
    assert model.num_points == 3
    assert model.position_offset == 0
    assert model.color_offset == 3
    assert model.normal_offset == 7
    assert model.stride == 10
    
    # Test bounding box
    np.testing.assert_array_almost_equal(
        model.bounding_box.min_point, 
        np.array([-0.5, -0.5, 0.0])
    )
    np.testing.assert_array_almost_equal(
        model.bounding_box.max_point, 
        np.array([0.5, 0.5, 0.0])
    )
    
    # Cleanup
    model.delete()

@pytest.mark.gui
def test_viewer_creation():
    """Test Viewer creation with a model."""
    # Skip if running in CI environment
    if os.environ.get('CI') == 'true':
        pytest.skip("Skipping in CI environment")
    
    # Create a simple model
    vertex_data = np.array([
        # position (3)     # color (4)                # normal (3)
        -0.5, -0.5, 0.0,   1.0, 0.0, 0.0, 1.0,       0.0, 0.0, 1.0,
        0.5, -0.5, 0.0,    1.0, 0.0, 0.0, 1.0,       0.0, 0.0, 1.0,
        0.0, 0.5, 0.0,     1.0, 0.0, 0.0, 1.0,       0.0, 0.0, 1.0
    ], dtype=np.float32)
    
    model = Model(vertex_data, num_points=3)
    
    try:
        # Create a viewer with non-visible window
        viewer = Viewer([model], width=1, height=1, title="Test Viewer")
        
        # Test camera setup
        assert viewer.camera_pos is not None
        assert viewer.camera_front is not None
        assert viewer.camera_up is not None
        
        # Test shader program
        assert viewer.shader_program is not None
        
        # Test model storage
        assert len(viewer.models) == 1
    except Exception as e:
        pytest.skip(f"Viewer creation failed: {e}")
    finally:
        # Clean up resources
        if 'viewer' in locals():
            viewer.close()
        model.delete()

if __name__ == "__main__":
    pytest.main(["-v", __file__])


@pytest.mark.parametrize("mirrored", [False, True])
def test_viewer_face_normals_match_manifold_flat_kernel(mirrored):
    import manifold3d as m3d

    outline = [(0, 0), (2, 0), (4, .8), (4, 3), (0, 3)]
    mesh = m3d.CrossSection([outline]).extrude(2, 2, 20).calculate_normals(min_sharp_angle=5)
    mesh = mesh.set_properties(7, lambda p, old: [*old[:3], .2, .4, .8, .5])
    if mirrored:
        mesh = mesh.mirror((1, 0, 0))
    model = Model.from_manifold(mesh)
    face_model = model.with_face_normals()

    supplied_data = model.data.reshape(-1, 10)
    face_data = face_model.data.reshape(-1, 10)
    np.testing.assert_array_equal(supplied_data[:, :7], face_data[:, :7])
    flat_kernel = Model.from_manifold(mesh.calculate_normals(0))
    np.testing.assert_allclose(face_data, flat_kernel.data.reshape(-1, 10), atol=1e-6)
    face_normals = face_data[:, 7:].reshape(-1, 3, 3)
    np.testing.assert_array_equal(face_normals[:, 0], face_normals[:, 1])
    np.testing.assert_array_equal(face_normals[:, 0], face_normals[:, 2])
    assert model.has_alpha_lt1 and face_model.has_alpha_lt1


def test_missing_supplied_normals_fall_back_without_changing_model_data():
    vertices = np.array([
        [0, 0, 0, .2, .4, .8, 1, 0, 0, 0],
        [1, 0, 0, .2, .4, .8, 1, 0, 0, 0],
        [0, 1, 0, .2, .4, .8, 1, 0, 0, 0],
    ], dtype=np.float32)
    model = Model(vertices.flatten())
    valid = model.with_face_normals(missing_only=True)
    np.testing.assert_array_equal(model.data.reshape(3, 10), vertices)
    np.testing.assert_array_equal(valid.data.reshape(3, 10)[:, :7], vertices[:, :7])
    np.testing.assert_array_equal(valid.data.reshape(3, 10)[:, 7:], [[0, 0, 1]] * 3)


def test_computed_normals_recalculate_across_provided_shallow_crease():
    import manifold3d as m3d

    outline = [(0, 0), (2, 0), (4, .8), (4, 3), (0, 3)]
    mesh = m3d.CrossSection([outline]).extrude(2).calculate_normals(min_sharp_angle=5)
    mesh = mesh.set_properties(7, lambda p, old: [*old[:3], .2, .4, .8, .5])
    model = Model.from_manifold(mesh)
    provided = model.data.reshape(-1, 10)
    computed = model.with_computed_normals().data.reshape(-1, 10)
    faces = model.with_face_normals().data.reshape(-1, 10)
    np.testing.assert_array_equal(provided[:, :7], computed[:, :7])
    np.testing.assert_array_equal(provided[:, :7], faces[:, :7])
    side = ((provided[:, 0] == 2) & (provided[:, 1] == 0)
            & (np.abs(provided[:, 9]) < .001))
    assert len(np.unique(np.round(provided[side, 7:], 5), axis=0)) == 2
    assert len(np.unique(np.round(computed[side, 7:], 5), axis=0)) == 1
    assert len(np.unique(np.round(faces[side, 7:], 5), axis=0)) == 2
