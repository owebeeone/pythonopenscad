"""Attach analytic normals to the existing Manifold primitive triangles."""

import numpy as np

from ._path_sweep import _split_properties


def with_sphere_normals(manifold):
    """Use the radial direction at each sampled sphere vertex."""
    if manifold.is_empty():
        return manifold
    mesh = manifold.to_mesh64()
    points = mesh.vert_properties[:, :3]
    lengths = np.hypot(np.hypot(points[:, 0], points[:, 1]), points[:, 2])
    normals = points / lengths[:, None]
    return _split_properties(mesh, normals[mesh.tri_verts])


def with_cylinder_normals(manifold, height, radius_low, radius_high):
    """Use radial or tapered wall normals, with independent cap and tip corners."""
    if manifold.is_empty():
        return manifold
    mesh = manifold.to_mesh64()
    corners = mesh.vert_properties[mesh.tri_verts, :3]
    z = corners[..., 2]
    cap = np.ptp(z, axis=1) == 0.
    normals = np.zeros_like(corners)
    normals[cap, :, 2] = np.where(z[cap, :1] == z.min(), -1., 1.)

    xy = corners[~cap, :, :2]
    radii = np.hypot(xy[..., 0], xy[..., 1])
    radial = np.divide(xy, radii[..., None], out=np.zeros_like(xy), where=radii[..., None] != 0.)
    faces, tips = np.nonzero(radii == 0.)
    if len(faces):
        # Each apex corner belongs to an angular wedge. Give it the wall's
        # limiting direction at the wedge midpoint, with no single tip average.
        midpoint = radial[faces].sum(axis=1)
        radial[faces, tips] = midpoint / np.hypot(midpoint[:, 0], midpoint[:, 1])[:, None]

    # A negative upper radius is Manifold's sentinel for an untapered cylinder.
    taper = radius_low - radius_high if radius_high >= 0. else 0.
    length = np.hypot(height, taper)
    normals[~cap, :, :2] = radial * (height / length)
    normals[~cap, :, 2] = taper / length
    return _split_properties(mesh, normals)
