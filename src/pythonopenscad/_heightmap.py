"""Build the closed terrain used by OpenSCAD's surface() primitive."""
from pathlib import Path

import numpy as np


def _samples(file, invert):
    with Path(file).open("rb") as stream:
        signature = stream.read(8)
        stream.seek(0)
        if signature == b"\x89PNG\r\n\x1a\n":
            # Pillow converts multichannel 16-bit PNGs to 8-bit RGB. Decode
            # rows at native precision, ignoring alpha as OpenSCAD does.
            import png

            width, height, rows, info = png.Reader(file=stream).asDirect()
            heights = np.empty((height, width))
            for y, row in enumerate(rows):
                pixels = np.asarray(row).reshape(width, info["planes"])
                heights[height - 1 - y] = (pixels[:, 0] if info["greyscale"] else
                                           pixels[:, :3] @ [0.2126, 0.7152, 0.0722])
            heights *= (-100 if invert else 100) / ((1 << info["bitdepth"]) - 1)
            return heights, heights.min() - 1

        rows = []
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith(b"#"):
                continue
            try:
                rows.append([float(value) for value in line.split()])
            except ValueError as error:
                raise ValueError(f"Invalid height in {file} on line {number}") from error
    if not rows:
        raise ValueError("Empty heightmap")
    # Text rows run from low to high Y. OpenSCAD computes the base before
    # padding short rows with zeros, and never raises it above z=0.
    base = min(1, min(map(min, rows))) - 1
    heights = np.zeros((len(rows), max(map(len, rows))))
    for y, row in enumerate(rows):
        heights[y, :len(row)] = row
    return heights, base


def heightmap_mesh(file, center=False, invert=False):
    """Return indexed vertices and outward triangles, in unit grid spacing."""
    z, base = _samples(file, invert)
    rows, cols = z.shape
    if min(rows, cols) < 2:
        raise ValueError("A heightmap needs at least two rows and two columns")
    if not np.isfinite(z).all() or np.max(np.abs(z)) > np.finfo(np.float32).max:
        raise ValueError("Expected finite heightmap samples within the mesh coordinate range")

    grid = np.arange(z.size, dtype=np.uint32).reshape(z.shape)
    # One shared rim, counterclockwise as seen from above, without duplicate corners.
    rim = np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))
    cells = (rows - 1) * (cols - 1)
    vertices = np.empty((z.size + cells + len(rim) + 1, 3), dtype=np.float32)
    top = vertices[:z.size].reshape(rows, cols, 3)
    top[:, :, 0] = np.arange(cols)
    top[:, :, 1] = np.arange(rows)[:, None]
    top[:, :, 2] = z

    # Four triangles per cell meet at the mean height. A diagonal split
    # would change the surface and enclosed volume for nonplanar cells.
    start = grid[:-1, :-1].ravel()
    middle = np.arange(z.size, z.size + cells, dtype=np.uint32)
    vertices[middle, :2] = vertices[start, :2] + .5
    vertices[middle, 2] = ((z[:-1, :-1] + z[:-1, 1:] + z[1:, :-1] + z[1:, 1:]) / 4).ravel()
    faces = np.empty((4 * cells + 3 * len(rim), 3), dtype=np.uint32)
    for i, (a, b) in enumerate(((0, 1), (1, cols+1), (cols+1, cols), (cols, 0))):
        face = faces[i*cells:(i+1)*cells]
        face[:, 0], face[:, 1], face[:, 2] = start + a, start + b, middle

    # Connect each rim edge to its copy on the floor. A downward fan keeps
    # every boundary vertex shared, including collinear points along the sides.
    floor = np.arange(z.size + cells, len(vertices) - 1, dtype=np.uint32)
    vertices[floor, :2] = vertices[rim, :2]
    vertices[floor, 2] = base
    vertices[-1] = ((cols - 1) / 2, (rows - 1) / 2, base)
    next_rim, next_floor = np.roll(rim, -1), np.roll(floor, -1)
    sides = faces[4*cells:]
    sides[0::3] = np.column_stack((rim, floor, next_floor))
    sides[1::3] = np.column_stack((rim, next_floor, next_rim))
    sides[2::3] = np.column_stack((next_floor, floor, np.full_like(floor, len(vertices) - 1)))
    if center:
        vertices[:, :2] -= vertices[-1, :2].copy()
    return vertices, faces
