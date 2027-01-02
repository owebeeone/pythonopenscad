"""LED strip with repeated, grouped components.

Shows generated component ids, and an ``Ontology`` that says what kind of thing
each one is and which circuit it belongs to, so that they can be found by group.

Prints::

    x 0..96  y 0..10  z 0..3.9  volume 703.538 mm^3  pieces 1
"""
from pythonopenscad import Component, Cube, Cylinder, LazyUnion, Ontology, Sphere, generate_resources
from pythonopenscad.materials import Material

LEDS, PITCH, WIDTH, TAPE = 6, 16, 10, 0.4
WATTS = 0.2

# Build each shape once, then place copies.
dome = Cylinder(h=1, r=2.5, _fn=48) + Sphere(r=2.5, _fn=48).translate([0, 0, 1])
dome *= Cube(10, center=True).translate([0, 0, 5])     # Keep only what is above the tape.
resistor = Cube([3, 1.6, 0.8]).translate([-1.5, -0.8, 0])

regions = [Cube([LEDS * PITCH, WIDTH, TAPE]).color("ivory").setDescriptor(
    Material("Tape", component=Component("tape", "Tape")))]
links = []
for i in range(LEDS):
    x = (i + 0.5) * PITCH
    group = f"group/{i // 3 + 1}"      # Three LEDs are wired in series.
    led = Component(f"led/{i + 1}", f"LED{i + 1}", {"watts": WATTS})
    regions.append(dome.translate([x - 3, WIDTH / 2, TAPE]).color("gold").setDescriptor(
        Material("Lens", component=led)))
    links += [(led.id, "LED"), (led.id, group)]
    if i % 3 == 1:
        limit = Component(f"resistor/{i // 3 + 1}", f"R{i // 3 + 1}", {"ohms": 150})
        regions.append(resistor.translate([x + 4, WIDTH / 2, TAPE]).color([0.15, 0.15, 0.15]).setDescriptor(
            Material("Resistor", component=limit)))
        links += [(limit.id, "resistor"), (limit.id, group)]

# Each link leads from a name to a broader one. A name can have several.
groups = {f"group/{n + 1}": {"volts": 12} for n in range((LEDS + 2) // 3)}
model = LazyUnion()(*regions).setDescriptor(Ontology(tuple(links), groups)).setMetadataName("LED strip")
PYTHONOPENSCAD_MODELS = [model]

if __name__ == "__main__":
    generate_resources(model, glb="led_strip.glb", png="led_strip.png", axes=False)
    print(model.measure())
