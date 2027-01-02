"""Wireless doorbell case for an ESP32-CAM board, with a large lit button.

Shows many parts that fit together, positions and heights worked out from a few
main sizes, a cap that moves but can't fall out, and a hook that holds the case
to its back plate. The button glows if you print its cap in translucent plastic
over four LEDs. The component sizes are settings at the top. They are typical
values, so measure your own parts first.

Prints::

    x -26..178  y 0..130  z 0..28  volume 60250.8 mm^3  pieces 8
    Collision when assembled: 0.000 mm^3
    The button is held in: True
"""
from itertools import combinations

from pythonopenscad import Cube, Cylinder, Hull, LazyUnion, Polygon, RenderSession, Union
from pythonopenscad.materials import Material

# Case.
WIDTH, HEIGHT, DEPTH = 52.0, 130.0, 28.0
WALL, FACE, CORNER = 2.0, 2.5, 6.0
PLATE = 2.5              # Back (wall) plate thickness.
FIT = 0.25               # Clearance per side between printed parts.
HOOK = 1.5               # Depth of the top hook that holds the shell on the plate.

# Screws (M2 x 6 self-tapping inside, M2 x 8 for the bottom screw).
PILOT_D, CLEAR_D, BOSS_D = 1.7, 2.4, 6.0
WALL_SCREW_D, WALL_HEAD_D = 3.8, 7.5

# ESP32-CAM (AI-Thinker). Measure your board.
CAM_W, CAM_L, CAM_T = 27.0, 40.5, 1.6
CAM_FRONT = 8.0          # PCB front face to the front of the lens.
CAM_BACK = 12.0          # PCB back face to the header pin tips.
LENS_OFFSET = 3.0        # Lens above the middle of the board (a guess).
LENS_HOLE_D = 10.0
CAM_Y = 102.25           # Middle of the board.

# Speaker and amplifier (MAX98357A breakout).
SPK_D, SPK_H = 28.0, 5.0
SPK_Y = 64.5
GRILLE_R, GRILLE_HOLE_D, GRILLE_PITCH = 11.0, 2.2, 3.4
AMP_W, AMP_L, AMP_H = 19.3, 17.8, 3.0

# Button.
BUTTON_D = 36.0          # Visible cap.
BUTTON_PROUD = 2.0       # How far it stands out of the face.
BUTTON_Y = 26.0
FLANGE_D = 40.0          # Keeps the cap in the case.
BUTTON_GAP = 0.3         # Radial gap round the cap.
CAP_SKIN = 1.2           # Lit top surface.
CAP_WALL = 2.0
SWITCH_H = 5.0           # 6 x 6 mm tactile switch, base to top of its button.
LED_R = 12.0             # Four 3 mm LEDs on this radius.

# Derived levels (z).
ZI = DEPTH - FACE                    # Inside of the front face.
PCB_F = ZI - CAM_FRONT
PCB_B = PCB_F - CAM_T
CAM_BAR_TOP = PCB_B - 4.0            # The bar clears the ESP32 module.
SPK_BACK = ZI - SPK_H
CSINK_Z = DEPTH - 1.0                # Countersink inside the button hole starts.
CONE_Z = CSINK_Z + BUTTON_GAP
CONE_H = (FLANGE_D - BUTTON_D) / 2
FLANGE_Z = CONE_Z - CONE_H - 1.0     # Underside of the cap flange.
CAR_TOP = DEPTH - 13.0
CAR_T = 2.5
SWITCH_TOP = CAR_TOP - 1.0 + SWITCH_H
CAP_TOP = DEPTH + BUTTON_PROUD

CAM_BOSS_X, CAM_BOSS_DY = 17.0, 17.75
SPK_BOSS_X = 19.0
CAR_BOSS = 18.0
FN = 64


def box(x0, x1, y0, y1, z0, z1):
    return Cube([x1 - x0, y1 - y0, z1 - z0]).translate([x0, y0, z0])


def cyl(d, z0, z1, x=0.0, y=0.0, d2=None, fn=FN):
    return Cylinder(h=z1 - z0, d1=d, d2=d if d2 is None else d2, _fn=fn).translate([x, y, z0])


def rounded(x0, x1, y0, y1, z0, z1, r):
    return Hull()(*[cyl(2 * r, z0, z1, x, y)
                    for x in (x0 + r, x1 - r) for y in (y0 + r, y1 - r)])


def union(shapes):
    return Union()(*shapes)


def cam_screws():
    return [(sx * CAM_BOSS_X, CAM_Y + sy * CAM_BOSS_DY) for sx in (-1, 1) for sy in (-1, 1)]


def spk_screws():
    return [(sx * SPK_BOSS_X, SPK_Y) for sx in (-1, 1)]


def car_screws():
    return [(sx * CAR_BOSS, BUTTON_Y + sy * CAR_BOSS) for sx in (-1, 1) for sy in (-1, 1)]


def yz_prism(points, width):
    """An outline drawn as (y, z), extruded along x and centred."""
    return (Polygon(points).linear_extrude(height=width).rotate([90, 0, 90])
            .translate([-width / 2, 0, 0]))


# Front shell.
def front_shell():
    half = WIDTH / 2
    inner = half - WALL
    shell = rounded(-half, half, 0, HEIGHT, 0, DEPTH, CORNER)
    shell -= rounded(-inner, inner, WALL, HEIGHT - WALL, -1, ZI, CORNER - WALL)

    add, cut = [], []

    # Camera board: a post under each corner with a fence round the outside.
    for sx in (-1, 1):
        for sy in (-1, 1):
            ex, ey = sx * CAM_W / 2, CAM_Y + sy * CAM_L / 2
            outer = box(*sorted([ex - sx * 2.0, ex + sx * (FIT + 1.2)]),
                        *sorted([ey - sy * 2.0, ey + sy * (FIT + 1.2)]), PCB_F - 1.2, ZI + 0.5)
            board = box(-CAM_W / 2 - FIT, CAM_W / 2 + FIT,
                        CAM_Y - CAM_L / 2 - FIT, CAM_Y + CAM_L / 2 + FIT, PCB_F - 3, PCB_F)
            add.append(outer - board)
    for x, y in cam_screws():
        add.append(cyl(BOSS_D, CAM_BAR_TOP, ZI + 0.5, x, y))
        cut.append(cyl(PILOT_D, CAM_BAR_TOP - 1, CAM_BAR_TOP + 6, x, y, fn=24))
    cut.append(cyl(LENS_HOLE_D, ZI - 1, DEPTH + 1, 0, CAM_Y + LENS_OFFSET))

    # Speaker: locating ring, two bosses and the grille.
    add.append(cyl(SPK_D + 2 * FIT + 2.4, ZI - 3, ZI + 0.5, 0, SPK_Y)
               - cyl(SPK_D + 2 * FIT, ZI - 4, ZI + 1, 0, SPK_Y))
    for x, y in spk_screws():
        add.append(cyl(BOSS_D, SPK_BACK, ZI + 0.5, x, y))
        cut.append(cyl(PILOT_D, SPK_BACK - 1, SPK_BACK + 4.5, x, y, fn=24))
    row_h = GRILLE_PITCH * 0.866
    for j in range(-4, 5):
        for i in range(-4, 5):
            x, y = (i + 0.5 * (j % 2)) * GRILLE_PITCH, j * row_h
            if x * x + y * y <= GRILLE_R ** 2:
                cut.append(cyl(GRILLE_HOLE_D, ZI - 1, DEPTH + 1, x, SPK_Y + y, fn=20))

    # Button: hole with a countersink that the cap seats in, and carrier bosses.
    hole_d = BUTTON_D + 2 * BUTTON_GAP
    cut.append(cyl(hole_d, ZI - 1, DEPTH + 1, 0, BUTTON_Y))
    cut.append(cyl(hole_d + 2 * (CSINK_Z - ZI + 0.2), ZI - 0.2, CSINK_Z, 0, BUTTON_Y, d2=hole_d))
    for x, y in car_screws():
        add.append(cyl(BOSS_D, CAR_TOP, ZI + 0.5, x, y))
        cut.append(cyl(PILOT_D, CAR_TOP - 1, CAR_TOP + 6, x, y, fn=24))

    # Top hook: a 45 degree wedge that slides under the lip of the back plate.
    top = HEIGHT - WALL
    add.append(yz_prism([(top - HOOK, 0), (top + 0.5, 0), (top + 0.5, HOOK + 0.5),
                         (top, HOOK)], 30))

    # Bottom screw into the back plate, and a drain hole.
    cut.append(cyl(CLEAR_D, 0, WALL + 2, fn=24).translate([0, 0, -1])
               .rotate([-90, 0, 0]).translate([0, 0, 5.5]))
    cut.append(cyl(3.0, -1, WALL + 1, fn=24).rotate([-90, 0, 0]).translate([14, 0, 9]))

    return shell + union(add) - union(cut)


# Back plate.
def back_plate():
    inner = WIDTH / 2 - WALL - FIT
    plate = rounded(-inner, inner, WALL + FIT, HEIGHT - WALL - FIT, 0, PLATE, CORNER - WALL - FIT)
    edge = HEIGHT - WALL - HOOK - FIT     # Undercut that the shell's wedge goes under.
    plate -= yz_prism([(edge - 0.1, -0.1), (HEIGHT, -0.1), (HEIGHT, HOOK), (edge + HOOK, HOOK)], 31)
    plate += box(-5, 5, WALL + FIT, 8, 0, 8)
    plate -= cyl(PILOT_D, 0, 7, fn=24).rotate([-90, 0, 0]).translate([0, WALL, 5.5])
    for y in (40.0, 110.0):      # Wall screws, countersunk on the inside.
        plate -= cyl(WALL_SCREW_D, -1, PLATE + 1, 0, y)
        plate -= cyl(WALL_SCREW_D, PLATE - 1.85, PLATE + 0.05, 0, y, d2=WALL_HEAD_D)
    plate -= Hull()(cyl(10, -1, PLATE + 1, -6, SPK_Y), cyl(10, -1, PLATE + 1, 6, SPK_Y))
    return plate


# Button cap.
def button_cap():
    y = BUTTON_Y
    cap = cyl(BUTTON_D, CONE_Z - 0.01, CAP_TOP - 0.8, 0, y)
    cap += cyl(BUTTON_D, CAP_TOP - 0.81, CAP_TOP, 0, y, d2=BUTTON_D - 1.6)   # Soft edge.
    cap += cyl(FLANGE_D, CONE_Z - CONE_H, CONE_Z, 0, y, d2=BUTTON_D)
    cap += cyl(FLANGE_D, FLANGE_Z, CONE_Z - CONE_H + 0.01, 0, y)
    cap -= cyl(BUTTON_D - 2 * CAP_WALL, FLANGE_Z - 1, CAP_TOP - CAP_SKIN, 0, y)
    cap += cyl(7, SWITCH_TOP + 0.1, CAP_TOP - CAP_SKIN + 0.5, 0, y)          # Plunger.
    return cap


# Switch and LED carrier.
def carrier():
    y = BUTTON_Y
    half = CAR_BOSS + 3
    part = rounded(-half, half, y - half, y + half, CAR_TOP - CAR_T, CAR_TOP, 3)
    for dx, dy in ((18.5, 0), (-18.5, 0), (0, 18.5), (0, -18.5)):    # Over-travel stops.
        part += cyl(3.0, CAR_TOP - 0.5, FLANGE_Z - 0.5, dx, y + dy, fn=32)
    part -= box(-3.15, 3.15, y - 3.15, y + 3.15, CAR_TOP - 1, CAR_TOP + 1)
    for sx in (-1, 1):
        for sy in (-1, 1):
            part -= cyl(1.4, CAR_TOP - 4, CAR_TOP, sx * 3.25, y + sy * 2.25, fn=16)
            # One LED in each diagonal: a shallow seat and two lead holes.
            lx, ly = sx * LED_R * 0.7071, y + sy * LED_R * 0.7071
            part -= cyl(4.2, CAR_TOP - 0.6, CAR_TOP + 1, lx, ly, fn=32)
            for leg in (-1.27, 1.27):
                part -= cyl(1.2, CAR_TOP - 4, CAR_TOP, lx + leg, ly, fn=16)
    for x, sy in car_screws():
        part -= cyl(CLEAR_D, CAR_TOP - 4, CAR_TOP + 1, x, sy, fn=24)
    return part


# Clamp bars.
def camera_bar(end):
    """end is -1 for the bar at the bottom of the board, +1 for the top."""
    y = CAM_Y + end * CAM_BOSS_DY
    bar = rounded(-20, 20, y - 3, y + 3, CAM_BAR_TOP - 2.5, CAM_BAR_TOP, 2)
    for sx in (-1, 1):       # Pads that reach past the module to the bare PCB.
        bar += box(*sorted([sx * 10.4, sx * 13.3]), y - 3, y + 2 if end > 0 else y + 3,
                   CAM_BAR_TOP - 0.1, PCB_B)
        bar -= cyl(CLEAR_D, CAM_BAR_TOP - 3, CAM_BAR_TOP + 1, sx * CAM_BOSS_X, y, fn=24)
    return bar


def speaker_clamp():
    y = SPK_Y
    back = SPK_BACK - 2.5
    part = rounded(-22, 22, y - 4, y + 4, back, SPK_BACK, 3)
    hw, hl = AMP_W / 2 + 0.3, AMP_L / 2 + 0.3
    part += box(-hw - 1.2, hw + 1.2, y - hl - 1.2, y + hl + 1.2, back, SPK_BACK)
    rim = box(-hw - 1.2, hw + 1.2, y - hl - 1.2, y + hl + 1.2, back - 1.5, back + 0.01)
    rim -= box(-hw, hw, y - hl, y + hl, back - 3, back + 1)
    rim -= box(-6, 6, y - hl - 3, y + hl + 3, back - 3, back + 1)   # Wire gaps.
    part += rim
    for x, sy in spk_screws():
        part -= cyl(CLEAR_D, back - 2, SPK_BACK + 1, x, sy, fn=24)
    return part


def camera_blank():
    """Plugs the lens hole when a board without a camera is used."""
    y = CAM_Y + LENS_OFFSET
    return cyl(13, ZI - 1.2, ZI, 0, y) + cyl(LENS_HOLE_D - 0.15, ZI - 0.01, DEPTH, 0, y)


def printed_parts():
    return {
        "front_shell": front_shell(),
        "back_plate": back_plate(),
        "button_cap": button_cap(),
        "carrier": carrier(),
        "camera_bar_lower": camera_bar(-1),
        "camera_bar_upper": camera_bar(1),
        "speaker_clamp": speaker_clamp(),
        "camera_blank": camera_blank(),
    }


def print_layout(p):
    """Each part as it lies on the bed: flat side at z = 0."""
    def flip(part, top, dx, dy):     # Turn over about the x axis.
        return part.translate([0, 0, -top]).rotate([180, 0, 0]).translate([dx, dy, 0])

    return {
        "front_shell": flip(p["front_shell"], DEPTH, 0, HEIGHT),
        "back_plate": p["back_plate"].translate([58, 0, 0]),
        "button_cap": flip(p["button_cap"], CAP_TOP, 108, BUTTON_Y + 22),
        "carrier": p["carrier"].translate([156, -4, -(CAR_TOP - CAR_T)]),
        "camera_bar_lower": p["camera_bar_lower"].translate(
            [108, 70 - (CAM_Y - CAM_BOSS_DY), -(CAM_BAR_TOP - 2.5)]),
        "camera_bar_upper": p["camera_bar_upper"].translate(
            [108, 82 - (CAM_Y + CAM_BOSS_DY), -(CAM_BAR_TOP - 2.5)]),
        "speaker_clamp": flip(p["speaker_clamp"], SPK_BACK, 156, SPK_Y + 70),
        "camera_blank": p["camera_blank"].translate(
            [108, 100 - (CAM_Y + LENS_OFFSET), -(ZI - 1.2)]),
    }


parts = printed_parts()
colours = {"button_cap": "white", "carrier": "orange", "back_plate": "gray"}
model = LazyUnion()(*[
    part.color(colours.get(name, "steelblue"))
    .setDescriptor(Material("Translucent" if name == "button_cap" else "Body", part=name))
    for name, part in print_layout(parts).items()
])
PYTHONOPENSCAD_MODELS = [model]


if __name__ == "__main__":
    with RenderSession() as session:
        session.generate_resources(model, three_mf="doorbell_case.3mf", png="doorbell_case.png", axes=False)
        print(session.measure(model))
        overlap = sum(abs(session.measure(a * b).volume) for a, b in combinations(parts.values(), 2))
        print(f"Collision when assembled: {overlap:.3f} mm^3")
        pulled = session.measure(parts["button_cap"].translate([0, 0, 0.3]) * parts["front_shell"])
        print("The button is held in:", pulled.volume > 1)
