"""Alarm clock case for an ESP32 board, an amplifier and a 40 mm speaker.

Shows a speaker grille made from a grid of holes, snap hooks and trays that hold
circuit boards, screw posts, and a lid that is modelled closed and then turned
over for printing. The board and speaker sizes are settings at the top. They are
typical values, so measure your own parts first.

Prints::

    x -42.4..135.2  y -50.4..36.4  z 0..52.4  volume 79024.8 mm^3  pieces 4
    Collision: 0.000 mm^3
"""
import math

from pythonopenscad import Cube, Cylinder, Hull, LazyUnion, Polygon, RenderSession, Union
from pythonopenscad.materials import Material

# Sizes of common parts. Measure your own and change these.
# Speaker: round, 40 mm, rim (mounting flange) about 5 thick, up to 22 deep.
SPEAKER_D, SPEAKER_RIM, SPEAKER_DEPTH = 40.0, 5.0, 22.0
# ESP32 DevKit V1 (30 pin). Pins point away from the lid.
PCB_L, PCB_W, PCB_T = 51.5, 28.3, 1.6
STANDOFF = 6.0            # Lid face to the board (room for USB socket and module).
# MAX98357A I2S amplifier breakout.
AMP_L, AMP_W = 19.4, 17.8
BUTTON_D = 12.2           # Hole for a 12 mm panel push button (stop / snooze).
USB_W, USB_H = 13.0, 9.0  # Notch for the micro-USB plug body.

# ---- Case ----
INNER_W, INNER_H, INNER_D = 80.0, 68.0, 50.0
WALL, FRONT, LID_T = 2.4, 2.4, 3.0
CORNER_IN = 3.0
FIT = 0.3                 # Gap between lid lip and body.
BOSS_R, BOSS_INSET = 3.75, 3.5
PILOT_D, CLEAR_D, HEAD_D, HEAD_DEPTH = 2.5, 3.4, 6.4, 1.6   # M3 self-tapping
GRILLE_HOLE, GRILLE_PITCH, GRILLE_R = 3.0, 4.6, 16.0
TAB_T, TAB_W, TAB_X = 2.0, 8.0, 25.0

OUT_W, OUT_H = INNER_W + 2 * WALL, INNER_H + 2 * WALL
D = FRONT + INNER_D       # Rear rim of the body; the lid sits on it.

# ESP32 position: long axis along x, USB end 0.5 from the -x wall.
X0 = -INNER_W / 2 + 0.5
X1 = X0 + PCB_L
Z_BOARD = D - STANDOFF              # Board face toward the lid.
Z_PINSIDE = Z_BOARD - PCB_T         # Board face toward the speaker.
Z_USB = Z_BOARD + 1.4               # Centre of the micro-USB socket.
AMP_X, AMP_Y = 27.0, 0.0
BUTTON_X, BUTTON_Z = 22.0, 36.0


def box(x0, x1, y0, y1, z0, z1):
    return Cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl(d, z0, z1, x=0.0, y=0.0, fn=64):
    return Cylinder(h=z1 - z0, r=d / 2, _fn=fn).translate([x, y, z0])


def rounded(w, h, r, z0, z1):
    posts = [cyl(2 * r, z0, z1, sx * (w / 2 - r), sy * (h / 2 - r))
             for sx in (-1, 1) for sy in (-1, 1)]
    return Hull()(*posts)


def boss_points():
    x, y = INNER_W / 2 - BOSS_INSET, INNER_H / 2 - BOSS_INSET
    return [(sx * x, sy * y) for sx in (-1, 1) for sy in (-1, 1)]


def make_body():
    body = rounded(OUT_W, OUT_H, CORNER_IN + WALL, 0, D)
    body -= rounded(INNER_W, INNER_H, CORNER_IN, FRONT, D + 1)
    for x, y in boss_points():
        body += cyl(2 * BOSS_R, FRONT - 0.5, D, x, y)
    for x, y in boss_points():
        body -= cyl(PILOT_D, D - 10, D + 1, x, y, 32)

    # Speaker locating ring, open at the bottom for the wires.
    ring = cyl(SPEAKER_D + 0.6 + 3.2, FRONT - 0.5, FRONT + 3, fn=128)
    ring -= cyl(SPEAKER_D + 0.6, FRONT - 1, FRONT + 4, fn=128)
    ring -= box(-6, 6, -SPEAKER_D, 0, FRONT, FRONT + 4)
    body += ring
    # Bosses for the two speaker clamps, 0.2 lower than the rim so the clamps press.
    for sx in (-1, 1):
        body += cyl(7.0, FRONT - 0.5, FRONT + SPEAKER_RIM - 0.2, sx * TAB_X, 0)
    for sx in (-1, 1):
        body -= cyl(PILOT_D, 1.0, FRONT + SPEAKER_RIM + 1, sx * TAB_X, 0, 32)

    # Grille: hexagonal pattern of round holes.
    holes = []
    row_h = GRILLE_PITCH * math.sqrt(3) / 2
    for j in range(-6, 7):
        for i in range(-7, 8):
            x, y = (i + (j % 2) / 2) * GRILLE_PITCH, j * row_h
            if math.hypot(x, y) <= GRILLE_R:
                holes.append(cyl(GRILLE_HOLE, -1, FRONT + 1, x, y, 32))
    body -= Union()(*holes)

    # Button hole in the top wall.
    body -= (Cylinder(h=WALL + 2, r=BUTTON_D / 2, _fn=64).rotate([-90, 0, 0])
             .translate([BUTTON_X, INNER_H / 2 - 1, BUTTON_Z]))
    # USB notch in the -x wall, open to the rear rim so it prints without a bridge.
    body -= box(-OUT_W / 2 - 1, -INNER_W / 2 + 0.01, -USB_W / 2, USB_W / 2,
                Z_USB - USB_H / 2, D + 1)
    return body


def make_lid():
    """Lid with everything it carries, in the assembled (closed) position."""
    lid = rounded(OUT_W, OUT_H, CORNER_IN + WALL, D, D + LID_T)

    # Locating lip, cut away at the screw bosses and around the USB end of the board.
    lip = rounded(INNER_W - 2 * FIT, INNER_H - 2 * FIT, CORNER_IN - FIT, D - 3, D + 0.5)
    lip -= rounded(INNER_W - 2 * FIT - 3, INNER_H - 2 * FIT - 3, 1.5, D - 4, D + 1)
    for x, y in boss_points():
        lip -= cyl(2 * (BOSS_R + FIT), D - 4, D, x, y)
    lip -= box(-INNER_W / 2 - 1, -INNER_W / 2 + 4, -18, 18, D - 4, D)
    lid += lip

    # Ledges under the four board corners (clear of pins, USB socket and module).
    for x0, x1 in ((X0, X0 + 4), (X1 - 4, X1)):
        for sy in (-1, 1):
            y0, y1 = sorted((sy * 10.0, sy * 13.6))
            lid += box(x0, x1, y0, y1, Z_BOARD, D + 0.5)

    # Four snap hooks over the long edges of the board.
    z_lip = Z_PINSIDE - 0.15
    inner, outer, tip = PCB_W / 2 + 0.25, PCB_W / 2 + 0.25 + 1.2, PCB_W / 2 - 0.6
    profile = [(outer, D + 0.5), (inner, D + 0.5), (inner, z_lip), (tip, z_lip),
               (tip, z_lip - 0.3), (inner, z_lip - 1.15), (outer, z_lip - 1.15)]
    hook = Polygon(profile).linear_extrude(height=5).rotate([90, 0, 90])
    for x in (X0 + 0.5, X1 - 5):
        lid += hook.translate([x, 0, 0])
        lid += hook.translate([x, 0, 0]).mirror([0, 1, 0])
    # End stop: takes the push when the USB plug goes in.
    lid += box(X1 + 0.3, X1 + 2.3, -8, 8, Z_PINSIDE, D + 0.5)

    # Amplifier tray: rim with wire gaps, board rests on corner pads 2 mm high.
    hl, hw = AMP_L / 2 + 0.2, AMP_W / 2 + 0.2
    tray = box(AMP_X - hl - 1.2, AMP_X + hl + 1.2, AMP_Y - hw - 1.2, AMP_Y + hw + 1.2,
               D - 4.5, D + 0.5)
    tray -= box(AMP_X - hl, AMP_X + hl, AMP_Y - hw, AMP_Y + hw, D - 6, D)
    tray -= box(AMP_X - 6, AMP_X + 6, AMP_Y - hw - 3, AMP_Y + hw + 3, D - 6, D)
    tray -= box(AMP_X - hl - 3, AMP_X + hl + 3, AMP_Y - 5, AMP_Y + 5, D - 6, D)
    lid += tray
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = AMP_X + sx * (hl - 1.25), AMP_Y + sy * (hw - 1.25)
            lid += box(cx - 1.5, cx + 1.5, cy - 1.5, cy + 1.5, D - 2, D + 0.5)

    for x, y in boss_points():
        lid -= cyl(CLEAR_D, D - 4, D + LID_T + 1, x, y, 32)
        lid -= cyl(HEAD_D, D + LID_T - HEAD_DEPTH, D + LID_T + 1, x, y, 48)
    return lid


def make_tab(sx):
    """One speaker clamp in its assembled position (sx = -1 or 1)."""
    z0 = FRONT + SPEAKER_RIM - 0.2
    # Reaches 2 mm over the speaker rim.
    x_in, x_out = SPEAKER_D / 2 - 2, TAB_X
    tab = Hull()(cyl(TAB_W, z0, z0 + TAB_T, x_in + TAB_W / 2),
                 cyl(TAB_W, z0, z0 + TAB_T, x_out))
    # Flat inner end.
    tab += box(x_in, x_in + TAB_W / 2, -TAB_W / 2, TAB_W / 2, z0, z0 + TAB_T)
    tab -= cyl(CLEAR_D, z0 - 1, z0 + TAB_T + 1, TAB_X, 0, 32)
    return tab if sx > 0 else tab.mirror([1, 0, 0])


def lid_for_printing(lid):
    return lid.translate([0, 0, -(D + LID_T)]).rotate([180, 0, 0])


def tab_for_printing():
    return make_tab(1).translate([-TAB_X, 0, -(FRONT + SPEAKER_RIM - 0.2)])


def make_plate(body, lid):
    tab = tab_for_printing()
    parts = [
        ("Body", body),
        ("Lid", lid_for_printing(lid).translate([OUT_W + 8, 0, 0])),
        ("Clamp A", tab.translate([OUT_W / 2 + 4, -OUT_H / 2 - 10, 0])),
        ("Clamp B", tab.translate([OUT_W / 2 + 22, -OUT_H / 2 - 10, 0])),
    ]
    return LazyUnion()(*[p.color("steelblue").setDescriptor(Material("Shell", part=n))
                         for n, p in parts])


body, lid = make_body(), make_lid()
model = make_plate(body, lid)
PYTHONOPENSCAD_MODELS = [model]


if __name__ == "__main__":
    with RenderSession() as session:
        session.generate_resources(model, three_mf="alarm_case.3mf", png="alarm_case.png", axes=False)
        session.generate_resources(body, stl="alarm_case_body.stl")
        session.generate_resources(lid_for_printing(lid), stl="alarm_case_lid.stl")
        print(session.measure(model))
        print(f"Collision: {abs(session.measure(body * lid).volume):.3f} mm^3")
