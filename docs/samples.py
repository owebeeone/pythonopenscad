"""Run the code samples in the site's pages, and check what they print.

A page's samples share their names, like one long script. A ``text`` block right
after a sample is its output. Run this file to record the output again.
"""
import contextlib
import io
import os
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs/site").rglob("*.md"))]
FENCE = re.compile(r"(<!-- not tested[^\n]*\n)?^```python\n(.*?)^```\n(?:\n(?:</?div[^\n]*\n\n|!\[[^\n]*\n\n)*```text\n(.*?)^```\n)?", re.M | re.S)


def run(page):
    """Yield each tested sample's match and what it printed. Files go in the current folder."""
    from pythonopenscad import POSC_GLOBALS

    for profile in (ROOT / "assets/profiles").glob("*.*"):
        shutil.copy(profile, ".")
    names = {"__name__": "__main__"}
    try:
        for match in FENCE.finditer(page.read_text(encoding="utf-8")):
            if match[1]:
                continue
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(match[2], page.name, "exec"), names)
            yield match, output.getvalue()
    finally:
        POSC_GLOBALS.clear()


@contextlib.contextmanager
def without_display():
    """Skip pictures and windows, which need a graphics context."""
    from unittest.mock import patch

    with patch("pythonopenscad.resources._write_png"), patch("pythonopenscad.posc_main.posc_main"):
        yield


def main():
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as folder, without_display():
            os.chdir(folder)
            try:
                results = list(run(page))
            finally:
                os.chdir(ROOT)
            for match, printed in results:
                if match[3] is not None:
                    text = text.replace(match[0], match[0][:match.start(3) - match.start()] + printed + "```\n", 1)
        page.write_text(text, encoding="utf-8", newline="\n")
        print(page.relative_to(ROOT))


if __name__ == "__main__":
    main()
