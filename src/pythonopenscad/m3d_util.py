from dataclasses import dataclass
import manifold3d as m3d
import numpy as np
import pythonopenscad as posc


@dataclass
class APModel:
    vertices: np.ndarray[tuple[int, int], np.dtype[np.float32]]
    colours: np.ndarray[tuple[int, int], np.dtype[np.float32]]
    normals: np.ndarray[tuple[int, int], np.dtype[np.float32]]
    triangles: np.ndarray[tuple[int, int], np.dtype[np.int32]]
    
    @staticmethod
    def from_manifold(
        manifold: m3d.Manifold, 
        pos_offset: int = 0, 
        color_offset: int = 3, 
        normal_offset: int = 7) -> "APModel":
        
                # Get the mesh from the manifold
        mesh: m3d.Mesh = manifold.to_mesh()

        # Extract vertex positions and triangle indices
        positions = mesh.vert_properties
        triangles = mesh.tri_verts # type: ignore
        
        model_data: np.ndarray[tuple[int, int], np.dtype[np.float32]] = \
            np.asarray(positions) # type: ignore
        triangles: np.ndarray[tuple[int, int], np.dtype[np.int32]] = \
            np.asarray(triangles) # type: ignore
            
        num_prop = max(pos_offset + 3, color_offset + 4, normal_offset + 3)

        if len(model_data) > 0 and len(model_data[0]) < num_prop:
            raise ValueError(
                f"Manifold/Mesh must have at least {num_prop} values in its property array: "
                f"{len(model_data[0])} values found"
            )
        
        
        vertices: np.ndarray[tuple[int, int], np.dtype[np.float32]] = \
            model_data[:, pos_offset:pos_offset + 3].astype(np.float32) # type: ignore
        colours: np.ndarray[tuple[int, int], np.dtype[np.float32]] = \
            model_data[:, color_offset:color_offset + 4].astype(np.float32) # type: ignore
        normals: np.ndarray[tuple[int, int], np.dtype[np.float32]] = \
            model_data[:, normal_offset:normal_offset + 3].astype(np.float32) # type: ignore
        
        return APModel(
            vertices=vertices, 
            colours=colours, 
            normals=normals, 
            triangles=triangles)
    


def m3d_mesh_to_polyhedron(mesh: m3d.Mesh) -> posc.PoscBase:
    """Convert a manifold3d Mesh to a pythonopenscad Polyhedron."""
    
    mesh_vertices = mesh.vertices
    
    
def m3d_manifold_to_posc(m3d_shape: m3d.Manifold) -> posc.PoscBase:
    """Convert a manifold3d Manifold shape to a pythonopenscad Polyhedron."""
    return m3d_mesh_to_polyhedron(m3d_shape.to_mesh())



