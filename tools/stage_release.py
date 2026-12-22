"""Make a clean local review snapshot without committing the live experiments.

Only the isolated snapshot receives a preparation commit. No release tag or push.
"""
import argparse
from pathlib import Path
import shutil
import subprocess

NEW_FILES = (
    'src/pythonopenscad/resources.py', 'src/pythonopenscad/viewer/_bitmap.py',
    'tests/resources_test.py', 'tests/minkowski_test.py', 'tests/stl_import_test.py',
    'AGENTS.md', 'RELEASE.md', 'CHANGELOG.md', 'MANIFOLD4.md', 'gearu.toml',
    'tools/stage_release.py', 'tools/check_release.py',
    'tests/conftest.py', 'tests/manifold_v4_test.py', 'tests/primitive_gallery_test.py',
    'tests/renderer_remediation_test.py', 'tests/polygon_test.py',
    'tests/renderer_final_round_test.py', 'tests/material_export_test.py',
    'src/pythonopenscad/materials.py', 'src/pythonopenscad/threemf.py',
)


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    target = args.output.resolve()
    if target.exists():
        raise SystemExit(f'Refusing to overwrite existing snapshot: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', '--no-hardlinks', str(source), str(target)], check=True)
    git(target, 'config', 'core.autocrlf', 'false')
    git(target, 'config', 'core.eol', 'lf')
    paths = git(source, 'ls-files', '-z').decode().split('\0')
    for name in [*paths, *NEW_FILES]:
        if not name:
            continue
        origin = source / name
        if not origin.is_file():
            raise SystemExit(f'Missing release source: {origin}')
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)
    # This standalone build snapshot is not a GWZ workspace/member. The live
    # member and root indexes/HEADs are never staged or committed here.
    git(target, 'add', '--all')
    git(target, '-c', 'commit.gpgsign=false', 'commit', '-m', 'Prepare isolated Python OpenSCAD 2.3.0 review snapshot')
    # Read-only remote preflight uses HTTPS, avoiding local-source or SSH coupling.
    git(target, 'remote', 'set-url', 'origin', 'https://github.com/owebeeone/pythonopenscad.git')
    (target.parent / 'release.patch').write_bytes(git(target, 'diff', '--binary', 'HEAD^', 'HEAD'))
    print(f'Review snapshot: {target}\nCommit: {git(target, "rev-parse", "HEAD").decode().strip()}')


if __name__ == '__main__':
    main()
