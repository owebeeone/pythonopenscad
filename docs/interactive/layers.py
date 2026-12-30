"""Stage the two deterministic sweep examples and check them against the solid."""
from dataclasses import dataclass
from html import escape
import json
import math
import runpy
import shutil

import numpy as np

from pythonopenscad import generate_resources
from pythonopenscad._analytic_extrude import scad_mesh
from pythonopenscad._extrusion_profile import _sample_profile
from pythonopenscad._factory_sampling import sweep_samples

from diagram import diagram


@dataclass
class Layer:
    boundary: object
    position: float
    value: float
    driver: object
    points: np.ndarray


def perimeter(boundary, sampling):
    ring, = boundary.sample(**sampling)
    return np.array([[sample.frame.position.real, sample.frame.position.imag]
                     for piece in ring for sample in piece[:-1]])


def profile_layers(model):
    # This straight, untwisted example has no angular refinement. Walk each
    # named strip in authoring order so both sides of the ledge are retained.
    profile = model.profile
    strips = _sample_profile(profile, model.profile_fn, None, math.inf)
    segments = profile.segments
    for distance, height in [s.start for s in strips] + [strips[-1].end]:
        boundary = model.path.offset(distance)
        xy = perimeter(boundary, model._outline_sampling())
        driver = next(s for s in segments if height < s.spans[-1].curve.end.imag or
                      complex(distance, height) == s.spans[-1].curve.end)
        yield Layer(boundary, height, distance, driver, np.column_stack((xy, np.full(len(xy), height))))


def factory_layers(model):
    # Use the same adaptive sampler as the renderer. Its evaluation probes
    # are not themselves layers. The example is pure and has no apex or seam.
    factory = model.path
    def evaluate(r):
        layer = factory.layer(r)
        return layer, layer.outline.offset(0)

    parameters, probes = sweep_samples(
        factory, evaluate, model.angle, rotational=True, center=False, twist=0.,
        scale=np.ones(2), slices=None, path_sampling=model._outline_sampling(),
        **model.get_fn_fa_fs_args())
    for r, probe in zip(parameters, probes):
        xy = perimeter(probe.boundary, model._outline_sampling())
        yield Layer(probe.boundary, probe.position, r, probe.layer, probe.place(xy))


def checked_layers(model, kind):
    layers = list(profile_layers(model) if kind == "profile" else factory_layers(model))
    vertices, _ = scad_mesh(model._build_path({}))
    def coordinates(points):
        return {tuple(point) for point in np.round(points, 7)}
    if coordinates(vertices) != coordinates(np.concatenate([layer.points for layer in layers])):
        raise ValueError(f"{kind} diagram layers differ from the rendered mesh")
    return layers


INTRO = {
    "profile": """# Profile layers

An offset profile expands or shrinks one outline as it travels. This plinth
starts with a rectangular path. A positive offset rounds the corners.
Compare layers **11 and 12** at height 3 mm. The offset drops from 0.6 to
0.2 mm without gaining height, forming a flat ledge.""",
    "factory": """# Factory layers

A factory draws a fresh section at each parameter **r**. Here the inner wall
stays at radius 4 mm while the roof rises and the outer wall leans out.
The sweep rotates through 150°. Five requested sections become 33 rendered
layers as the sampler refines the turns.""",
}


def chart(layers, profile):
    """Plot physical position horizontally, keeping equal-height ledge points."""
    title = "Offset by height" if profile else "Outer radius by angle"
    values = [layer.value if profile else layer.boundary.bounds()[1][0] for layer in layers]
    high = max(values)
    low = min(values)
    dots, points = [], []
    for index, (layer, value) in enumerate(zip(layers, values)):
        x = 54 + 512 * layer.position / layers[-1].position
        y = 84 - 70 * (value-low) / (high-low)
        points.append(f"{x:g},{y:g}")
        dots.append(f'<circle data-index="{index}" cx="{x:g}" cy="{y:g}" r="4">'
                    f'<title>Layer {index+1} · {value:g} mm</title></circle>')
    return f"""<section class="chart"><strong>03 · {title}</strong>
<svg viewBox="0 0 590 118" aria-label="{title} at each sampled layer">
<path d="M54 14H566 M54 84H566" stroke="#c0d9d6"/>
<text x="0" y="18">{high:g} mm</text><text x="0" y="88">{low:g} mm</text>
<text x="54" y="108">0</text><text x="566" y="108" text-anchor="end">
{layers[-1].position:g}{" mm" if profile else "°"}</text>
<polyline points="{" ".join(points)}" fill="none" stroke="#087f83" stroke-width="2"/>
{"".join(dots)}</svg></section>"""


def stage_layers(file, out, base):
    kind = file.stem
    profile = kind == "profile"
    model = runpy.run_path(str(file))["model"]
    layers = checked_layers(model, kind)
    shutil.copy(file, out)
    generate_resources(model, glb=out/f"{kind}.glb", scad=out/f"{kind}.scad",
                       png=out/f"{kind}.png", axes=False, width=640, height=480)
    source = file.read_text()
    edges = {s.id: s.provenance.lineno for c in layers[0].boundary.path.contours for s in c.segments}
    links = {name: f"{base}#L{line}" for name, line in edges.items()}
    choices = " ".join(f'<a class="choice" data-edges="{name}" href="{href}">{name}</a>'
                       for name, href in links.items())
    bounds = np.array([layer.boundary.bounds() for layer in layers])
    box = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
    sections = []
    positions = []
    for index, layer in enumerate(layers):
        line = layer.driver.provenance.lineno
        links[None] = f"{base}#L{line}"
        svg = diagram(layer.boundary, links, bounds=box)
        name = layer.driver.id if profile else "layer"
        label = (f"Height {layer.position:.3g} mm · Offset {layer.value:.3g} mm" if profile else
                 f"Angle {layer.position:.7g}° · r = {layer.value:g}")
        sections.append(f'<div data-section="{index}" data-line="{line}" data-label="{label}"'
                        f'{" hidden" if index else ""}>{svg}'
                        f'<a href="{base}#L{line}">{name} · L{line}</a></div>')
        # The GLB root converts model millimetres to glTF metres, Y up.
        points = layer.points[:, [0, 2, 1]] * [.001, .001, -.001]
        positions.append(points.round(10).tolist())

    listing = []
    for i, text in enumerate(source.splitlines(), 1):
        edge = next((key for key, line in edges.items() if i == line), "")
        listing.append(f'<span id="L{i}" data-edge="{edge}">{i:2}  {escape(text)}</span>')
    use = model.provenance.lineno
    slots = "".join(f'<span slot="hotspot-{i}" data-position="0 0 0"></span>'
                    for i in range(max(map(len, positions))))
    description = """Move the slider or use the arrow keys. The dashed outline shows the
first section at the same scale. Select an edge to follow its definition as
you move. The orange loop shows the input layer through the solid, including
the hidden side. Drag the model to orbit."""
    page = f'''{INTRO[kind]}

{description}

<div class="inspector sweep" data-first="{next(iter(edges))}">
<div class="scrub" hidden>
<div><label for="layer">Layer <output id="counter" for="layer"></output></label>
<output id="summary" for="layer" aria-live="polite"></output></div>
<div><button type="button" aria-label="Previous layer">−</button>
<input id="layer" type="range" min="0" max="{len(layers)-1}" value="0" step="1">
<button type="button" aria-label="Next layer">+</button></div>
</div>
<section><strong>01 · {"XY outline" if profile else "Radius × height"}</strong>
<div class="sections">{"".join(sections)}</div>
<div>{choices}</div><div data-details></div></section>
<section><strong>02 · {"Linear extrusion" if profile else "Rotational extrusion"}</strong>
<div class="stage"><model-viewer src="../{kind}.glb" poster="../{kind}.png" alt="{kind} sweep"
camera-controls touch-action="pan-y" camera-orbit="35deg 58deg auto" interaction-prompt="none">
<img slot="poster" src="../{kind}.png" alt="{kind} sweep">{slots}</model-viewer>
<svg class="loop" aria-hidden="true"><polygon fill="none" stroke="#ec541c" stroke-width="3"/></svg></div>
<a href="{base}#L{use}">Used here · L{use}</a> ·
<a href="../{kind}.glb" download>GLB</a> · <a href="../{kind}.scad" download>SCAD</a></section>
{chart(layers, profile)}
<script type="application/json" class="positions">{json.dumps(positions, separators=(",", ":"))}</script>
</div>

## Run the example

[Download the Python script]({file.name}) and run it with Python OpenSCAD,
Path and Lofter installed. See [caller provenance](provenance.md) for how the
highlighted edges map to Python.

<pre id="listing">{"".join(listing)}</pre>
'''
    (out/f"{kind}.md").write_text(page)
    return INTRO[kind] + "\n\n```python\n" + source + "```\n\n"
