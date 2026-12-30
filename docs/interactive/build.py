"""Stage the interactive reference example for MkDocs."""
from hashlib import sha256
from html import escape
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile

from pythonopenscad import generate_resources
from diagram import diagram
from layers import stage_layers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build/reference"
SOURCE = ROOT / "examples/gists_paths/shared_outline.py"


def stage_viewer(archive):
    if sha256(archive.read_bytes()).hexdigest() != "f00f50081aaa5ea094c405f5ec29df38e175a4665e1b63242d174fb1e2358e13":
        raise ValueError("Expected npm package @google/model-viewer 4.0.0")
    with tarfile.open(archive) as package:
        for src, dst in (("dist/model-viewer.min.js", "model-viewer.min.js"),
                         ("LICENSE", "model-viewer-LICENSE.txt")):
            (OUT / dst).write_bytes(package.extractfile("package/" + src).read())


def github_source(source):
    """Use only a matching blob at the fetched upstream revision."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout
    try:
        revision = git("rev-parse", "origin/master").decode().strip()
        name = source.relative_to(ROOT).as_posix()
        if git("show", f"{revision}:{name}") == source.read_bytes():
            return f"https://github.com/owebeeone/pythonopenscad/blob/{revision}/{name}"
    except (OSError, subprocess.CalledProcessError):
        pass
    return ""


def build(archive):
    OUT.mkdir(parents=True, exist_ok=True)
    stage_viewer(archive)
    for file in ("path-viewer.js", "inspect.css", "provenance.md"):
        shutil.copy(HERE / file, OUT)
    shutil.copy(SOURCE, OUT)
    example = runpy.run_path(str(SOURCE))
    outline, expanded = example["outline"], example["expanded"]
    source = SOURCE.read_text()
    base = github_source(SOURCE)
    lines = {}
    links = {}
    choices = []
    panels = []
    uses = []

    def register(obj, role, key):
        loc = obj.provenance
        assert Path(loc.filename) == SOURCE and 1 <= loc.lineno <= len(source.splitlines())
        lines[loc.lineno] = f'data-{role}="{key}"'
        return f"{base}#L{loc.lineno}"

    for contour in outline.contours:
        for edge in contour.segments:
            links[edge.id] = register(edge, "edge", edge.id)
            choices.append(f'<a class="choice" data-edges="{edge.id}" href="{links[edge.id]}">{edge.id}</a>')
    links[None] = register(expanded, "operation", "offset")
    assembly = register(outline, "operation", "assembly")
    svg = diagram(expanded, links)
    standalone = svg.replace('href="#L', 'href="index.html#L')
    (OUT / "outline.svg").write_text(standalone)
    for key, title in (("linear", "Linear · 35° twist"), ("sector", "Rotate · 115°")):
        model = example[key]
        assert model.path is expanded
        href = register(model, "use", key)
        generate_resources(model, glb=OUT/f"{key}.glb", scad=OUT/f"{key}.scad",
                           png=OUT/f"{key}.png", axes=False, width=640, height=480)
        uses.append(f'<a class="choice" data-model="{key}" href="{href}">{title}</a>')
        panels.append(f'''<div data-panel="{key}"><model-viewer src="{key}.glb" alt="{title}"
            poster="{key}.png" camera-orbit="35deg 58deg auto" camera-controls touch-action="pan-y" interaction-prompt="none">
            <img slot="poster" src="{key}.png" alt="{title}"></model-viewer>
            <a href="{href}">Used here · L{model.provenance.lineno}</a> ·
            <a href="{key}.glb" download>GLB</a> · <a href="{key}.scad" download>SCAD</a></div>''')
    listing = "".join(f'<span id="L{i}" {lines.get(i, "")}>{i:2}  {escape(line)}</span>'
                      for i, line in enumerate(source.splitlines(), 1))
    intro = """# One outline, two sweeps

Select a curve to trace it to Python. Switch the sweep to see how the same
offset outline becomes a twisted solid or a circular sector. Drag to orbit.

The outline expands by 0.25 units. Its bore shrinks. At the upper left the
arch and quadratic curve are trimmed where their offsets meet. Each colored
stroke follows one source, even where the SVG uses several cubic pieces.
"""
    content = f'''{intro}
<div class="inspector">
<section><strong>01 · Offset outline</strong>{svg}
<div>{" ".join(choices)}</div>
<div data-details aria-live="polite"></div>
<a href="{assembly}">Path assembly</a> · <a href="{links[None]}">Offset</a></section>
<section><strong>02 · Used by</strong><div>{" ".join(uses)}</div>{"".join(panels)}</section>
</div>

Explore variable sections with the [profile layer selector](profile.md) or
the [factory layer selector](factory.md).

## Run the example

Download the [Python file](shared_outline.py) or [SVG](outline.svg).
Run the script with the development versions of Python OpenSCAD, Path and
Lofter. It writes GLB and SCAD files into the working directory.
See [how caller locations work](provenance.md).

Download the [reference index](llms.txt) or [complete text of this preview](llms-full.txt).

<pre id="listing">{listing}</pre>
'''
    (OUT / "index.md").write_text(content)
    chapters = []
    for kind in ("profile", "factory"):
        file = SOURCE.with_name(kind + ".py")
        chapters.append(stage_layers(file, OUT, github_source(file)))
    (OUT / "llms.txt").write_text("# Python OpenSCAD development preview\n\n"
        "- [One outline, two sweeps](./)\n- [Caller provenance](./provenance/)\n"
        "- [Profile layers](./profile/)\n- [Factory layers](./factory/)\n"
        "- [Runnable example](./shared_outline.py)\n- [Full text](./llms-full.txt)\n")
    (OUT / "llms-full.txt").write_text(intro + "\n```python\n" + source + "```\n\n"
        + "".join(chapters) + (HERE / "provenance.md").read_text().replace("(index.md)", "(./)"))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
