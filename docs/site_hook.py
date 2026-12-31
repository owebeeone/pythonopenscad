"""MkDocs hook: publish every page's Markdown beside its HTML. See build_site.py."""
from pathlib import Path
import shutil


def on_post_build(config, **_):
    text = Path(config["docs_dir"]).with_name("site-text")
    shutil.copytree(text, config["site_dir"], dirs_exist_ok=True)
