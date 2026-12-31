"""Run the website's samples, and check the pages that are generated for it."""
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))
import build_site  # noqa: E402
import samples  # noqa: E402

NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")


def same(printed, documented):
    """Compare the words exactly, and allow for rounding in the numbers."""
    assert NUMBER.sub("#", printed) == NUMBER.sub("#", documented)
    assert [float(n) for n in NUMBER.findall(printed)] == pytest.approx(
        [float(n) for n in NUMBER.findall(documented)], rel=1e-3, abs=1e-3)


@pytest.mark.parametrize("page", samples.PAGES, ids=lambda p: p.stem)
def test_samples(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    count = 0
    with samples.without_display():
        for match, printed in samples.run(page):
            count += 1
            if match[3] is not None:
                same(printed, match[3])
    assert count


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("site")
    here = set(Path.cwd().iterdir())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(build_site, "OUT", folder / "pages")
        patch.setattr(build_site, "TEXT", folder / "text")
        build_site.build()
    assert set(Path.cwd().iterdir()) == here      # It leaves nothing behind.
    return folder


def test_every_page_is_in_the_menu(site):
    menu = set(re.findall(r"[\w/-]+\.md", (ROOT / "mkdocs.yml").read_text(encoding="utf-8")))
    pages = {p.relative_to(site / "pages").as_posix() for p in (site / "pages").rglob("*.md")}
    assert menu == pages


def test_pictures_have_their_models(site):
    pages = site / "pages"
    named = {m for f in pages.rglob("*.md") for m in re.findall(r'data-model="([^"]+)"', f.read_text(encoding="utf-8"))}
    assert named == {f"models/{f.name}" for f in (pages / "models").iterdir()}
    assert len(named) == 19
    script = (pages / "view3d.js").read_text(encoding="utf-8")
    assert all((pages / name).exists() for name in re.findall(r"local\('([^']+)'\)", script))


def test_reference_covers_every_shape():
    import pythonopenscad as p

    documented = {cls for group in build_site.SHAPES for cls in group[3]}
    shapes = {c for c in vars(p).values() if isinstance(c, type) and issubclass(c, p.PoscBase)
              and getattr(c, "OSC_API_SPEC", None) and c.__name__[0].isupper()}
    assert shapes == documented


def test_text_for_assistants(site):
    index = (site / "text/index.md").parent
    links = re.findall(re.escape(build_site.URL) + r"([\w/-]+\.md)", (site / "pages/llms.txt").read_text(encoding="utf-8"))
    assert len(links) > 30
    assert all((index / link).exists() for link in links)
    full = (site / "pages/llms-full.txt").read_text(encoding="utf-8")
    assert "![" not in full and "<div" not in full
    assert full.count("```") % 2 == 0
    # Links must work outside the site.
    assert not re.search(r"\]\((?!https?:|#)", re.sub(r"```.*?```", "", full, flags=re.S))
