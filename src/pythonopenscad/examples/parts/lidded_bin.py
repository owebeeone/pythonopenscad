"""Gridfinity bin with hinged lids: a stacking storage box with magnetic catches.

Any number of grid units, with a matrix of lids over its compartments. The lids
and their frame print flat, already assembled, on cone-shaped hinge pins. Glue
the frame to the bin, and a 5 x 2 mm magnet into each lid and the post below it.
Shows functions that build a part in any size, a print-in-place hinge, and a
check that the lids turn freely. Print a 1 x 1 bin first to test the hinge.

Prints::

    x 0..83.5  y 0..91  z 0..16.6  volume 40483.1 mm^3  pieces 4
    Lids at 0 degrees hit the frame: 0.000 mm^3
    Lids at 45 degrees hit the frame: 0.000 mm^3
    Lids at 90 degrees hit the frame: 0.000 mm^3
"""
from pythonopenscad import Cube, Cylinder, Hull, LazyUnion, RenderSession, Union
from pythonopenscad.materials import Material

# Grid units of 42 mm in x and y, columns and rows of lids, and height units of 7 mm.
SIZE = 2, 1, 2, 1, 3
MAGNET_D, MAGNET_H = 5.0, 2.0
MAGNET_FIT = 0.2          # added to the pocket diameter
MAGNET_EXTRA_DEPTH = 0.15 # room for glue
DECK_T = 4.4              # lid / deck thickness (included in the bin height)
GAP = 0.4                 # print-in-place gap around each lid
PIN_R = 1.4               # conical hinge pin radius (45 degree cone)
PIN_PLAY = 0.5            # radial play of pin in socket
KNUCKLE_W = 3.0           # width of each fixed hinge knuckle
EDGE, RAIL = 2.0, 1.6     # deck outer border and rail between lids
WALL = 1.2                # bin walls and dividers
HANDLE_W, HANDLE_H = 14.0, 4.0

# ---------------------------------------------------------------- Gridfinity
PITCH, CLEAR, CORNER = 42.0, 0.5, 3.75
FLOOR_Z = 7.0
FN = 48
R = DECK_T / 2                                  # hinge knuckle radius
SOCKET_R = PIN_R + PIN_PLAY - GAP
POCKET_D = MAGNET_D + MAGNET_FIT
POCKET_H = MAGNET_H + MAGNET_EXTRA_DEPTH
MAGNET_IN = 4.0           # magnet centre behind the front of a lid opening


def box(x0, x1, y0, y1, z0, z1):
    return Cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def rrect(x0, x1, y0, y1, z0, z1, r, r_top=None):
    """Rounded rectangle prism; r_top tapers it (the corner centres stay put)."""
    r_top = r if r_top is None else r_top
    c = Cylinder(h=z1 - z0, r1=r, r2=r_top, _fn=FN)
    return Hull()(*[c.translate([x, y, z0])
                    for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r)])


def layout(nx, ny, cols, rows):
    """Outer size and the (x0, x1, y0, y1) of every lid opening."""
    fx, fy = PITCH * nx - CLEAR, PITCH * ny - CLEAR
    ox = (fx - 2 * EDGE - (cols - 1) * RAIL) / cols
    oy = (fy - 2 * EDGE - (rows - 1) * RAIL) / rows
    cells = []
    for j in range(rows):
        for i in range(cols):
            x0, y0 = EDGE + i * (ox + RAIL), EDGE + j * (oy + RAIL)
            cells.append((x0, x0 + ox, y0, y0 + oy))
    return fx, fy, cells


def foot():
    """One standard Gridfinity foot, 0..4.75 high, corner at the origin."""
    w = PITCH - CLEAR
    parts = []
    # (z0, z1, inset0, inset1)
    for z0, z1, a, b in ((0, 0.8, 2.95, 2.15), (0.8, 2.6, 2.15, 2.15), (2.6, 4.75, 2.15, 0)):
        c = Cylinder(h=z1 - z0, r1=CORNER - a, r2=CORNER - b, _fn=FN)
        parts.append(Hull()(*[c.translate([x, y, z0])
                              for x in (CORNER, w - CORNER) for y in (CORNER, w - CORNER)]))
    return Union()(*parts)


def make_bin(nx, ny, cols, rows, hu):
    fx, fy, cells = layout(nx, ny, cols, rows)
    top = 7 * hu - DECK_T
    f = foot()
    body = Union()(*[f.translate([PITCH * i, PITCH * j, 0]) for i in range(nx) for j in range(ny)])
    body += rrect(0, fx, 0, fy, 4.75, top, CORNER)
    bosses, cavities, pockets = [], [], []
    for k, (x0, x1, y0, y1) in enumerate(cells):
        i, j = k % cols, k // cols
        # Compartment faces: the outer wall, or half a divider centred under a rail.
        cx0 = WALL if i == 0 else x0 - RAIL / 2 + WALL / 2
        cx1 = fx - WALL if i == cols - 1 else x1 + RAIL / 2 - WALL / 2
        cy0 = WALL if j == 0 else y0 - RAIL / 2 + WALL / 2
        cy1 = fy - WALL if j == rows - 1 else y1 + RAIL / 2 - WALL / 2
        cavity = rrect(cx0, cx1, cy0, cy1, FLOOR_Z, top + 1, CORNER - WALL)
        cavities.append(cavity)
        mx, my = (x0 + x1) / 2, y0 + MAGNET_IN
        half = POCKET_D / 2 + 1.2
        back = my + half
        low = top - POCKET_H - 1.2
        reach = back - cy0
        # 45 degree underside, so the boss prints without support.
        boss = Hull()(
            box(mx - half, mx + half, cy0 - 0.4, back, low, top),
            box(mx - half, mx + half, cy0 - 0.4, cy0, low - reach - 0.4, low),
        )
        bosses.append(boss * box(mx - half, mx + half, cy0 - 0.4, back, FLOOR_Z - 0.2, top))
        pockets.append(Cylinder(h=POCKET_H + 1, d=POCKET_D, _fn=FN)
                       .translate([mx, my, top - POCKET_H]))
    body -= Union()(*cavities)
    body += Union()(*bosses)
    body -= Union()(*pockets)
    return body


def along_x(r1, r2, x0, x1, y, z):
    """A cylinder or cone on an axis parallel to x, from x0 (r1) to x1 (r2)."""
    return Cylinder(h=x1 - x0, r1=r1, r2=r2, _fn=FN).rotate([0, 90, 0]).translate([x0, y, z])


def axis_y(cell):
    return cell[3] - R - GAP


def make_lid(cell):
    """One moving lid, closed, in deck coordinates (z = 0 is its underside)."""
    x0, x1, y0, y1 = cell
    ya = axis_y(cell)
    front, back = y0 + GAP, ya - R - GAP
    lid = box(x0 + GAP, x1 - GAP, front, back, 0, DECK_T)
    ka, kb = x0 + KNUCKLE_W + GAP, x1 - KNUCKLE_W - GAP
    lid += along_x(R, R, ka, kb, ya, R) + box(ka, kb, back - 0.5, ya, 0, DECK_T)
    # Conical sockets in both ends of the knuckle.
    e, rs = 0.2, SOCKET_R
    lid -= along_x(rs + e, 0, ka - e, ka + rs, ya, R)
    lid -= along_x(0, rs + e, kb - rs, kb + e, ya, R)
    # Handle: a small tab whose front flares forward at 45 degrees to hook a nail on.
    mx = (x0 + x1) / 2
    w = min(HANDLE_W, x1 - x0 - 6)
    lip = 1.8
    y_top, y_back = front + 0.2, front + 4.4
    y_base = y_top + lip
    handle = Hull()(
        box(mx - w / 2, mx + w / 2, y_base, y_back, DECK_T - 0.3, DECK_T + 0.1),
        box(mx - w / 2, mx + w / 2, y_top, y_back, DECK_T + lip, DECK_T + HANDLE_H),
    )
    lid += handle
    lid -= Cylinder(h=POCKET_H + 1, d=POCKET_D, _fn=FN).translate([mx, y0 + MAGNET_IN, -1])
    return lid


def make_frame(nx, ny, cols, rows):
    fx, fy, cells = layout(nx, ny, cols, rows)
    frame = rrect(0, fx, 0, fy, 0, DECK_T, CORNER)
    frame -= Union()(*[box(x0, x1, y0, y1, -1, DECK_T + 1) for x0, x1, y0, y1 in cells])
    knuckles = []
    for cell in cells:
        x0, x1, y0, y1 = cell
        ya = axis_y(cell)
        for a, b, face, d in ((x0 - 0.3, x0 + KNUCKLE_W, x0 + KNUCKLE_W, 1),
                              (x1 - KNUCKLE_W, x1 + 0.3, x1 - KNUCKLE_W, -1)):
            k = along_x(R, R, a, b, ya, R) + box(a, b, ya, y1 + 0.3, 0, DECK_T)
            # 45 degree conical pin pointing into the lid.
            if d > 0:
                k += along_x(PIN_R, PIN_R, face - 0.3, face, ya, R)
                k += along_x(PIN_R, 0, face, face + PIN_R, ya, R)
            else:
                k += along_x(PIN_R, PIN_R, face, face + 0.3, ya, R)
                k += along_x(0, PIN_R, face - PIN_R, face, ya, R)
            knuckles.append(k)
    return frame + Union()(*knuckles)


def opened(lid, cell, angle):
    """The lid swung up by `angle` degrees about its hinge."""
    ya = axis_y(cell)
    return lid.translate([0, -ya, -R]).rotate([-angle, 0, 0]).translate([0, ya, R])


bin_ = make_bin(*SIZE)
frame = make_frame(*SIZE[:4])
_, depth, cells = layout(*SIZE[:4])
lids = [make_lid(cell) for cell in cells]

model = LazyUnion()(
    bin_.color("steelblue").setDescriptor(Material("Bin", part="Bin")),
    Union()(frame, *lids).translate([0, depth + 8, 0]).color("orange").setDescriptor(Material("Lids", part="Lids")),
)
PYTHONOPENSCAD_MODELS = [model]


if __name__ == "__main__":
    with RenderSession() as session:
        session.generate_resources(model, three_mf="lidded_bin.3mf", png="lidded_bin.png", axes=False)
        print(session.measure(model))
        for angle in (0, 45, 90):
            overlap = session.measure(frame * Union()(*[opened(*pair, angle) for pair in zip(lids, cells)]))
            print(f"Lids at {angle} degrees hit the frame: {abs(overlap.volume):.3f} mm^3")
