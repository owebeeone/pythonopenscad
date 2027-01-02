"""Teardrop vase covered by a net, with more cells where it is wider.

Shows a ``PathFactory`` whose outline gains and loses points from layer to layer.
The net is drawn around seed points that are evenly spaced over the surface, so
its cells stay the same size, with about 10 around the neck and 29 around the
belly. Every layer has points only at the edges of the ribs and a few between.
``boundaries`` names the rib edges, which keeps them straight, and ``corners``
names the places where ribs meet, which begin and end between layers.

Prints::

    x -56.0048..56.0999  y -56.0451..55.9777  z 0..170  volume 106081 mm^3  pieces 1
"""
from collections import Counter
from functools import lru_cache
import math

import numpy as np

from pythonopenscad import Linear_Extrude, Polygon, generate_resources
from pythonopenscad.path import (
    Contour, Line, Path, PathFactory, PathFactoryLayer, SourceAddress, SourceSegment,
)

# Main sizes, mm.
HEIGHT = 170.0          # overall height
BELLY_RADIUS = 55.0     # widest radius of the smooth body (ribs add to this)
BASE_LEAN = 42.0        # wall angle from vertical where it leaves the bed, degrees
MOUTH_RADIUS = 20.0     # outer radius of the smooth body at the rim
WALL = 1.8              # thinnest wall (between ribs)
FLOOR = 3.0             # solid bottom

CELL = 12.0             # size of one net cell; same everywhere
RIB_HEIGHT = 1.1        # how far the net stands out
RIB_TOP = 0.9           # rib width at its flat top
RIB_BASE = 3.0          # rib width where it meets the wall
JITTER = 0.16           # irregularity of the net, as a fraction of CELL
SEED = 7                # change for another net

LAYER_STEP = 0.35       # height between factory layers; about 40 seconds to build
POINT_STEP = 2.5        # longest gap between points around a layer
PROBES = 1800           # angles tried when looking for the rib edges
CAVITY_FN = 180


# Smooth teardrop profile: radius against height.
def _profile():
    lean = math.radians(BASE_LEAN)
    centre = BELLY_RADIUS * math.sin(lean)
    a = np.linspace(-lean, math.radians(15), 300)
    arc = np.column_stack((BELLY_RADIUS * np.cos(a), centre + BELLY_RADIUS * np.sin(a)))
    p0 = arc[-1]
    p1 = p0 + 55 * np.array((-math.sin(math.radians(15)), math.cos(math.radians(15))))
    p3 = np.array((MOUTH_RADIUS, HEIGHT))
    p2 = p3 - np.array((7.0, 20.0))      # ends flaring out, as a lip
    t = np.linspace(0, 1, 600)[1:, None]
    curve = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
             + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
    points = np.vstack((arc, curve))
    points[0, 1] = 0.0
    assert np.all(np.diff(points[:, 1]) > 0), "profile must rise all the way"
    return points


PROFILE = _profile()


def radius(z):
    return np.interp(z, PROFILE[:, 1], PROFILE[:, 0])


def lean_deg(z):
    """Wall angle from vertical; positive where the wall leans outwards."""
    return np.degrees(np.arctan((radius(z + 0.5) - radius(z - 0.5)) / 1.0))


# Net: borders between the cells around scattered seed points.
def _seeds():
    rng = np.random.default_rng(SEED)
    steps = np.hypot(*np.diff(PROFILE, axis=0).T)
    along = np.concatenate(([0], np.cumsum(steps)))      # distance up the surface
    seeds = []
    row = 0
    s = -CELL
    while s <= along[-1] + CELL:
        z = np.interp(s, along, PROFILE[:, 1]) if 0 <= s <= along[-1] else (
            s if s < 0 else HEIGHT + s - along[-1])
        r = radius(np.clip(z, 0, HEIGHT))
        count = max(3, round(math.tau * r / CELL))        # wider means more cells
        for i in range(count):
            angle = math.tau * (i + 0.5 * (row % 2)) / count
            angle += rng.uniform(-1, 1) * JITTER * CELL / r
            dz = rng.uniform(-1, 1) * JITTER * CELL
            seeds.append((r * math.cos(angle), r * math.sin(angle), z + dz))
        s += CELL * math.sqrt(3) / 2
        row += 1
    return np.array(seeds)


SEEDS = _seeds()
PROBE_ANGLES = np.arange(PROBES) * math.tau / PROBES


def smooth_step(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def cells(z, angles):
    """The nearest cell at each angle, its neighbour, and the distance to their border."""
    r = float(radius(z))
    near = np.flatnonzero(np.abs(SEEDS[:, 2] - z) < 2.5 * CELL)
    points = np.column_stack((r * np.cos(angles), r * np.sin(angles), np.full(len(angles), z)))
    d2 = ((points[:, None, :] - SEEDS[near][None, :, :]) ** 2).sum(axis=2)
    rows = np.arange(len(angles))
    first = d2.argmin(axis=1)
    gap = np.linalg.norm(SEEDS[near][first][:, None] - SEEDS[near][None], axis=2)
    gap[rows, first] = np.inf
    border = (d2 - d2[rows, first][:, None]) / (2 * gap)
    border[rows, first] = np.inf
    other = border.argmin(axis=1)
    return near[first], near[other], border[rows, other]


def named_angles(z):
    """Where the outline turns: (angle, name) for the rib edges and the corners between ribs."""
    cell, other, border = cells(z, PROBE_ANGLES)
    next_cell, next_other, next_border = (np.roll(a, -1) for a in (cell, other, border))
    same = cell == next_cell
    found = []
    for kind, width in (("top", RIB_TOP / 2), ("foot", RIB_BASE / 2)):
        for k in np.flatnonzero(same & ((border < width) != (next_border < width))):
            part = (width - border[k]) / (next_border[k] - border[k])
            rib = other[k] if border[k] < width else next_other[k]
            found.append((PROBE_ANGLES[k] + part * math.tau / PROBES, f"{kind} {cell[k]} {rib}"))
    # Two ribs meet where the neighbour changes on the slope between top and foot.
    slope = (border > RIB_TOP / 2) & (border < RIB_BASE / 2)
    for k in np.flatnonzero(same & (other != next_other) & slope):
        low, high = sorted((other[k], next_other[k]))
        found.append((PROBE_ANGLES[k] + math.pi / PROBES, f"corner {cell[k]} {low} {high}"))
    return sorted(found)


@lru_cache(maxsize=None)
def outline(z):
    """Points of the skin at height z, and a different name for each."""
    r = float(radius(z))
    turns = named_angles(z)
    # Points between are at fixed angles, so that they line up from layer to layer.
    around = 48 * math.ceil(math.tau * r / POINT_STEP / 48)
    angles, names = [], []
    for (a, name), (b, _) in zip(turns, turns[1:] + [(turns[0][0] + math.tau, "")]):
        angles.append(a)
        names.append(name)
        clear = 0.8 / r
        for i in range(math.ceil((a + clear) * around / math.tau),
                       math.floor((b - clear) * around / math.tau) + 1):
            angles.append(i * math.tau / around)
            names.append(f"between {i % around} of {around}")
    angles = np.array(angles)
    keep = np.diff(np.append(angles, angles[0] + math.tau)) * r > 0.02
    angles = angles[keep]
    names = [n for n, k in zip(names, keep) if k]
    count = Counter(names)
    names = [n if count[n] == 1 else f"repeated {n} {i}" for i, n in enumerate(names)]

    _, _, border = cells(z, angles)
    shape = np.clip((RIB_BASE / 2 - border) / ((RIB_BASE - RIB_TOP) / 2), 0, 1)
    # lower ribs where the wall already leans out, so that they print
    height = RIB_HEIGHT * (1 - 0.5 * smooth_step((lean_deg(z) - 15) / 25))
    height *= smooth_step((z - 1.0) / 7.0)                # clean foot on the bed
    rim = RIB_HEIGHT * np.clip((z - (HEIGHT - 4.0)) / 1.5, 0, 1)
    points = (r + np.maximum(height * shape, rim)) * np.exp(1j * angles)
    return [complex(p) for p in points], names


# Factory extrusion of the outer skin.
class NetSkin(PathFactory):
    def samples(self):
        count = math.ceil(HEIGHT / LAYER_STEP)
        return [i / count for i in range(count + 1)]

    def sides(self, r):
        """Name each side by its ends, so that a name means the same side on every layer."""
        _, names = outline(HEIGHT * r)
        return [f"{a} > {b}" for a, b in zip(names, names[1:] + names[:1])]

    def layer(self, r):
        points, _ = outline(HEIGHT * r)
        edges = tuple(SourceSegment.from_curve(side, Line(a, b))
                      for side, a, b in zip(self.sides(r), points, points[1:] + points[:1]))
        # The layers are chosen here, so a wide tolerance stops the library adding more.
        return PathFactoryLayer(HEIGHT * r, Path((Contour(edges),), tolerance=5.0))

    def derivative(self, r, address):
        return None                      # flat shading

    def named(self, r, *kinds):
        _, names = outline(HEIGHT * r)
        return {name: SourceAddress(side, 0.0) for name, side in zip(names, self.sides(r))
                if name.startswith(kinds)}

    def boundaries(self, r):
        return self.named(r, "top", "foot")

    def corners(self, r):
        return self.named(r, "corner")


# Cavity: the smooth profile moved inwards by WALL.
def inner_profile():
    tangent = np.gradient(PROFILE, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    inward = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    inner = PROFILE + WALL * inward
    z = np.linspace(FLOOR, HEIGHT - 1.0, 240)
    r = np.interp(z, inner[:, 1], inner[:, 0])
    top = [(float(r[-1]), HEIGHT + 1.0)]
    return [(float(a), float(b)) for a, b in zip(r, z)] + top


def cavity():
    pts = [(0.0, FLOOR)] + inner_profile() + [(0.0, HEIGHT + 1.0)]
    return Polygon(pts).rotate_extrude(_fn=CAVITY_FN)


model = Linear_Extrude(path=NetSkin()) - cavity()
PYTHONOPENSCAD_MODELS = [model]


if __name__ == "__main__":
    generate_resources(model, stl="net_vase.stl", png="net_vase.png", axes=False)
    print(model.measure())
