"""Stage the website's pages for MkDocs in build/site-src.

Guides are written by hand in docs/site. This adds a page for every example part,
the reference, which comes from the code itself, and the files for AI assistants::

    python docs/build_site.py
    uv tool run --from mkdocs==1.6.1 --with mkdocs-material==9.7.7 mkdocs build --strict
"""
import contextlib
import inspect
import io
import os
from pathlib import Path
import pkgutil
import re
import runpy
import shutil
import tempfile
from unittest.mock import patch

import pythonopenscad as p
from pythonopenscad import base, materials, path
from pythonopenscad.examples import parts

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "build/site-src"
TEXT = ROOT / "build/site-text"     # Published beside the pages by site_hook.py.
URL = "https://owebeeone.github.io/pythonopenscad/"
GITHUB = "https://github.com/owebeeone/pythonopenscad/blob/master/"

SUMMARY = """\
Python library that builds solid models and writes STL, 3MF, GLB, PNG and OpenSCAD files.
Install it with `pip install pythonopenscad`. OpenSCAD is not needed. Lengths are in
millimetres and z is up."""

# Reference pages: file, title, introduction and classes.
SHAPES = (
    ("shapes-2d", "2D shapes", "Flat shapes in the x-y plane. Extrude one to make a solid.",
     (p.Square, p.Circle, p.Polygon, p.Text)),
    ("shapes-3d", "3D shapes", "Solids to combine.", (p.Cube, p.Cylinder, p.Sphere, p.Polyhedron)),
    ("extrude", "Extrusions", "Solids made from 2D shapes, and the reverse.",
     (p.Linear_Extrude, p.Rotate_Extrude, p.Projection)),
    ("combine", "Combining shapes", "Pass shapes in the second call, as in `Hull()(a, b)`.",
     (p.Union, p.Difference, p.Intersection, p.Hull, p.Minkowski, p.Fill, p.LazyUnion)),
    ("transforms", "Moving and changing shapes",
     "Each is also a method that returns a new shape, as in `part.translate([1, 2, 3])`.",
     (p.Translate, p.Rotate, p.Scale, p.Resize, p.Mirror, p.Multmatrix, p.Offset, p.Color)),
    ("import", "Importing files", "Drawings, meshes and height maps. See [Importing files](../guides/importing.md).",
     (p.Import, p.Surface)),
    ("openscad", "For OpenSCAD source", "These only affect the generated `.scad` source.", (p.Module, p.Render)),
)
OPERATORS = {p.Union: "a + b", p.Difference: "a - b", p.Intersection: "a * b"}
GISTS = {p.Union: "gists_csg/union_operator", p.Difference: "gists_csg/difference_operator",
         p.Intersection: "gists_csg/intersection_operator"}


def write(name, text):
    file = OUT / name
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(re.sub(r"\n{3,}", "\n\n", text).strip() + "\n", encoding="utf-8", newline="\n")


def signature(function):
    """A signature that is short enough to read, with types but no module names."""
    result = inspect.signature(function)
    parameters = [v for k, v in result.parameters.items() if k not in ("self", "provenance")]
    text = str(result.replace(parameters=parameters, return_annotation=inspect.Signature.empty))
    text = re.sub(r"\b(?:[a-z_]\w*\.)+(?=[A-Z])", "", text)
    return re.sub(r"Optional\[(Literal\[[^\]]*\])\]", r"\1 | None", text)


def code_signature(name, function):
    text = f"{name}{signature(function)}"
    if len(text) > 90:
        # One setting to a line. Commas inside brackets belong to a type or value.
        start, body = text.split("(", 1)
        pieces = re.split(r", (?![^\[(]*[\])])", body[:-1])
        text = start + "(\n    " + ",\n    ".join(pieces) + ",\n)"
    return f"```text\n{text}\n```\n"


def prose(text):
    """Convert a docstring's literal blocks and markup to Markdown."""
    lines, code = [], False
    for line in inspect.cleandoc(text or "").splitlines():
        if code and line and not line.startswith("    "):
            while lines[-1] == "":
                lines.pop()
            lines += ["```", ""]
            code = False
        if not code and line.endswith("::"):
            lines += [line[:-1], "", "```python"]
            code = "opening"
            continue
        if code == "opening" and not line:
            continue
        code = bool(code)
        lines.append(line[4:] if code else line)
    if code:
        lines.append("```")
    lines = list(sections(lines))
    return re.sub(r"(?<!`)``([^`]+)``(?!`)", r"`\1`", "\n".join(lines))


def sections(lines):
    """Turn indented sections such as "Args:" into lists."""
    inside = code = False
    for line in lines:
        code ^= line.startswith("```")
        if not code and re.fullmatch(r"(Args|Raises|Returns|Yields|Attributes):", line):
            inside = True
            yield from ("", line, "")
        elif inside and re.match(r"    \S", line):
            name, colon, about = line.strip().partition(": ")
            yield f"- `{name}`: {about}" if colon and " " not in name else f"- {line.strip()}"
        elif inside and line.startswith("     "):
            yield "  " + line.strip()
        else:
            if inside and line:
                inside = False
                yield ""
            yield line


def find_gist(cls):
    name = GISTS.get(cls)
    if name is None:
        found = sorted((ROOT / "examples").glob(f"gists_*/{cls.OSC_API_SPEC.openscad_name}_example.py"))
        if not found:
            return ""
        name = found[0].relative_to(ROOT / "examples").with_suffix("").as_posix()
    source = (ROOT / f"examples/{name}.py").read_text(encoding="utf-8")
    model = source.split("# 2. Create an instance of the model.\n")[1].split("# 3.")[0]
    model = model.replace("PYTHONOPENSCAD_MODELS = [MODEL]", "").strip()
    imports = next(line for line in source.splitlines() if line.startswith("from pythonopenscad import"))
    result = f"```python\n{imports}\n\n{model}\n```\n"
    picture = ROOT / f"examples/{name}.png"
    if picture.exists():
        (OUT / "images/reference").mkdir(parents=True, exist_ok=True)
        shutil.copy(picture, OUT / "images/reference")
        result += f"\n![The {cls.__name__} example](../images/reference/{picture.name}){{ width=320 }}\n"
    return result


def cell(text):
    return " ".join(str(text).split()).replace("|", "\\|")


def shape_entry(cls):
    spec = cls.OSC_API_SPEC
    # The class documentation ends with a generated link to OpenSCAD's manual.
    about = cls.__doc__.split("\nConverts to an OpenScad")[0]
    lines = [f"## {cls.__name__}", "", prose(about), "", code_signature(cls.__name__, cls)]
    if cls in OPERATORS:
        lines += [f"Usually written as `{OPERATORS[cls]}`.", ""]
    args = [a for a in spec.args if a.init]
    if args:
        lines += ["| Setting | Default | Meaning |", "| --- | --- | --- |"]
        for arg in args:
            default = "Required" if arg.required else "" if arg.default_value is None else f"`{arg.default_value!r}`"
            lines.append(f"| `{arg.name}` | {default} | {cell(arg.docstring)} |")
        lines.append("")
    lines.append(find_gist(cls))
    if spec.url_base:
        anchor = spec.openscad_name if spec.alt_url_anchor is None else spec.alt_url_anchor
        url = base.OPEN_SCAD_BASE_URL + spec.url_base + "#" + anchor
        lines.append(f"OpenSCAD: [`{spec.openscad_name}`]({url.replace('http:', 'https:')})")
    return "\n".join(lines) + "\n"


def api_entry(name, item, methods=()):
    lines = [f"## {name}", "", prose(item.__doc__), "", code_signature(name, item)]
    for method in methods:
        member = inspect.getattr_static(item, method)
        if isinstance(member, property):
            lines += [f"**`{method}`**", "", prose(member.fget.__doc__), ""]
        else:
            lines += [f"**`{method}{signature(getattr(item, method))}`**", "", prose(getattr(item, method).__doc__), ""]
    return "\n".join(lines) + "\n"


def build_reference():
    rows = []
    for name, title, intro, classes in SHAPES:
        write(f"reference/{name}.md", f"# {title}\n\n{intro}\n\n" + "\n".join(map(shape_entry, classes)))
        for cls in classes:
            lower = cls.OSC_API_SPEC.openscad_name
            method = OPERATORS.get(cls) or (f"shape.{lower}(...)" if hasattr(base.PoscBase, lower) else "")
            about = prose(cls.__doc__).split("\n\n")[0].replace("\n", " ").split(". ")[0].rstrip(".")
            rows.append(f"| [`{cls.__name__}`]({name}.md#{cls.__name__.lower()}) | {f'`{method}`' if method else ''} "
                        f"| `{lower}` | {cell(about)} |")
    write("reference/output.md", "# Files and measuring\n\n"
          + api_entry("generate_resources", p.generate_resources)
          + api_entry("PoscBase.measure", base.PoscBase.measure)
          + api_entry("Measurement", p.Measurement, ("size", "center", "to_dict", "write_json"))
          + api_entry("PoscBase.write", base.PoscBase.write)
          + api_entry("RenderSession", p.RenderSession, ("render", "measure", "generate_resources")))
    write("reference/labels.md", "# Materials, parts and components\n\n"
          "See [the guide](../guides/materials.md) for how to use these.\n\n"
          "```python\nfrom pythonopenscad import Component, Ontology\nfrom pythonopenscad.materials import Material\n```\n\n"
          + api_entry("Material", materials.Material) + api_entry("Component", p.Component)
          + api_entry("Ontology", p.Ontology))
    curves = ("Line", "EllipticalArc", "Arc", "QuadraticBezier", "CubicBezier", "SourceSegment", "Contour", "Path",
              "PathFactory", "PathFactoryLayer", "PathFactoryApex", "SourceAddress")
    methods = {"SourceSegment": ("from_curve",), "Path": ("offset", "rotated", "frame"),
               "PathFactory": ("samples", "layer", "derivative", "boundaries", "corners")}
    methods = {k: tuple(m for m in v if hasattr(getattr(path, k), m)) for k, v in methods.items()}
    write("reference/paths.md", "# Exact paths\n\n" + prose(path.__doc__) + "\n\n"
          + "".join(api_entry(n, getattr(path, n), methods.get(n, ())) for n in curves)
          + api_entry("ExtrusionProfile", p.ExtrusionProfile)
          + api_entry("Linear_Extrude.factory_deviations", p.Linear_Extrude.factory_deviations)
          + "".join(api_entry(c.__name__, c) for c in (p.DeviationReport, p.Deviation, p.MeshCorner, p.SweepSampling)))
    write("reference/index.md", "# Reference\n\nEvery shape and operation. The names in the third column are "
          "OpenSCAD's, and also work in Python.\n\n| Class | Short form | OpenSCAD | |\n| --- | --- | --- | --- |\n"
          + "\n".join(rows) + "\n\nAlso see [files and measuring](output.md), "
          "[materials, parts and components](labels.md) and [exact paths](paths.md).\n")


def examples():
    """Yield each part's name, its group, and its title, description, output and code."""
    index = parts.__doc__.split("::\n", 1)[1]
    order = [n for n in re.findall(r"``(\w+)``", index)]
    assert set(order) == {m.name for m in pkgutil.iter_modules(parts.__path__)}
    for name in order:
        source = (Path(parts.__file__).parent / f"{name}.py").read_text(encoding="utf-8")
        _, doc, code = source.split('"""', 2)
        about, output = doc.split("Prints::\n\n")
        title, about = about.split("\n", 1)
        yield name, title.rstrip("."), prose(about), inspect.cleandoc("\n" + output), code.strip()


def build_examples():
    rows = []
    for name, title, about, output, code in examples():
        (OUT / "images/parts").mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f"assets/parts/{name}.png", OUT / "images/parts")
        short, _, rest = title.partition(":")
        rows.append(f"| [![{short}](../images/parts/{name}.png){{ width=150 }}]({name}.md) "
                    f"| **[{short}]({name}.md)**<br>{cell(rest.strip().capitalize() or about.split('. ')[0])} |")
        write(f"examples/{name}.md", f"# {title}\n\n![{short}](../images/parts/{name}.png)"
              f'{{ width=560 data-model="models/{name}.glb" }}\n\n{about}\n\n'
              f"```python\n{code}\n```\n\nIt prints:\n\n```text\n{output}\n```\n\n"
              f"This example is installed with the package. Run it with "
              f"`python -m pythonopenscad.examples.parts.{name}`.\n")
    write("examples/index.md", "# Examples\n\nComplete parts that you can copy and change. Each one records its "
          "measurements, so you can check a copy, and is tested with every release.\n\n| | |\n| --- | --- |\n"
          + "\n".join(rows) + "\n\nFor models with nested parts, joints and overlapping materials, see the "
          "[AnchorSCAD showcase](https://github.com/owebeeone/anchorscad/blob/main/docs/showcase.md) and the "
          "[AnchorSCAD Browser](https://owebeeone.github.io/anchorscad-browser/).\n")


def build_models():
    """Write the models that view3d.js shows, from the same code as the pages."""
    folder = OUT / "models"
    folder.mkdir()
    before = os.getcwd()
    with tempfile.TemporaryDirectory() as scratch:
        os.chdir(scratch)       # Some examples write the files that they import.
        try:
            for name, *_ in examples():
                model = runpy.run_module(f"{parts.__name__}.{name}")["model"]
                p.generate_resources(model, glb=folder / f"{name}.glb")
            for page, name in (("index", "mount"), ("start", "tag")):
                code = re.search(r"^```python\n(.*?)^```", (OUT / f"{page}.md").read_text(encoding="utf-8"), re.M | re.S)[1]
                names = {"__name__": page}
                with patch.object(p, "generate_resources"), contextlib.redirect_stdout(io.StringIO()):
                    exec(compile(code, f"{page}.md", "exec"), names)
                p.generate_resources(names[name], glb=folder / f"{name}.glb")
        finally:
            os.chdir(before)


PAGES = (
    ("Guides", ("start", "guides/modelling", "guides/measuring", "guides/files", "guides/materials",
                "guides/importing", "guides/curves", "guides/viewer", "guides/openscad")),
    ("Reference", ("reference/index", *(f"reference/{s[0]}" for s in SHAPES), "reference/output",
                   "reference/labels", "reference/paths")),
)


# What each page is for, so that an assistant can pick the right one from llms.txt.
CONTENTS = {
    "start": "first part, the two calls, joining and cutting",
    "guides/modelling": "brackets, hollow parts, turned parts, rounding, twisting, and outlines that change with "
                        "height (path factory, factory extrusion)",
    "guides/measuring": "check size, volume, pieces and collisions in code",
    "guides/files": "STL, 3MF, GLB, PNG and JSON, faster batches, pictures of other sides",
    "guides/materials": "several materials, parts or labelled components in one file",
    "guides/importing": "SVG, DXF, STL, 3MF, GLB and height maps",
    "guides/curves": "exact arcs and splines, offsets, profiled sweeps, and every detail of path factories, "
                     "including checking the surface with factory_deviations()",
    "guides/viewer": "interactive window, command line, and the PYTHONOPENSCAD_MODELS list that every script defines",
    "guides/openscad": "`.scad` output, OpenSCAD equivalents, `$fn`",
    "reference/index": "every class with its short form",
    "reference/shapes-2d": "Square, Circle, Polygon, Text",
    "reference/shapes-3d": "Cube, Cylinder, Sphere, Polyhedron",
    "reference/extrude": "Linear_Extrude, Rotate_Extrude, Projection",
    "reference/combine": "Union, Difference, Intersection, Hull, Minkowski, Fill, LazyUnion",
    "reference/transforms": "Translate, Rotate, Scale, Resize, Mirror, Multmatrix, Offset, Color",
    "reference/import": "Import, Surface",
    "reference/openscad": "Module, Render",
    "reference/output": "generate_resources, measure, write, RenderSession",
    "reference/labels": "Material, Component, Ontology",
    "reference/paths": "Path, PathFactory, EllipticalArc, Bezier curves, ExtrusionProfile",
}


def plain(name):
    """A page for reading as text: without pictures or layout, and with links that work anywhere."""
    text = (OUT / f"{name}.md").read_text(encoding="utf-8")
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)      # Page settings.
    text = re.sub(r"^\[?!\[[^\n]*\n|^</?div[^\n]*\n|^<!--[^\n]*\n", "", text, flags=re.M)
    folder = name.rpartition("/")[0]

    def absolute(match):
        target = Path(folder, match[1]).as_posix()
        while "/../" in f"/{target}":
            target = re.sub(r"(^|/)[^/]+/\.\./", r"\1", target, count=1)
        return f"]({URL}{target}"

    text = re.sub(r"\]\((?!https?:|#)([^)#]+)", absolute, text)
    return re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"


def title(name):
    return plain(name).split("\n", 1)[0].lstrip("# ")


def build_text():
    """llms.txt is an index. llms-full.txt holds the guides, rules and every example."""
    index = [f"# PythonOpenSCAD\n\n> {' '.join(SUMMARY.split())}\n",
             "Rules that prevent most mistakes:\n",
             "- Settings go in the first call and shapes in the second: `Color(\"red\")(part)`, `Union()(*shapes)`.",
             "- `a + b` joins, `a - b` cuts, `a * b` keeps the overlap. Cut past the surface, and overlap what should fuse.",
             "- `generate_resources(model, stl=\"part.stl\")` writes files. `model.write()` writes only OpenSCAD source.",
             "- `print(model.measure())` shows the bounds, volume and number of separate pieces. Check them before finishing.",
             "- Put `PYTHONOPENSCAD_MODELS = [model]` in every script, so that viewers can find its models.",
             f"\nEverything in one file: [llms-full.txt]({URL}llms-full.txt)\n"]
    for heading, names in PAGES:
        index += [f"## {heading}\n", *(f"- [{title(n)}]({URL}{n}.md): {CONTENTS[n]}" for n in names), ""]
    index += ["## Examples\n", *(f"- [{t}]({URL}examples/{n}.md)" for n, t, *_ in examples())]
    (OUT / "llms.txt").write_text("\n".join(index) + "\n", encoding="utf-8", newline="\n")
    names = [n for _, group in PAGES for n in group] + [f"examples/{n}" for n, *_ in examples()]
    full = f"# PythonOpenSCAD {p_version()}\n\n{SUMMARY}\n\n" + "\n---\n\n".join(plain(n) for n in names)
    (OUT / "llms-full.txt").write_text(full, encoding="utf-8", newline="\n")


def p_version():
    return re.search(r'^version = "(.*)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M)[1]


def build():
    for folder in (OUT, TEXT):
        shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(HERE / "site", OUT)
    build_examples()
    build_reference()
    build_models()
    build_text()
    for page in OUT.rglob("*.md"):
        name = page.relative_to(OUT).with_suffix("").as_posix()
        target = TEXT / f"{name}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(plain(name), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
