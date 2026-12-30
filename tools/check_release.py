"""Audit distributions and test the wheel in a fresh, non-editable environment."""
from email.parser import BytesParser
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile


def run(*command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def main():
    root = Path(__file__).resolve().parents[1]
    dist = Path(sys.argv[1]).resolve()
    wheel, = dist.glob('pythonopenscad-*.whl')
    sdist, = dist.glob('pythonopenscad-*.tar.gz')
    all_names = {}
    for artifact in (wheel, sdist):
        if artifact.suffix == '.whl':
            with zipfile.ZipFile(artifact) as archive:
                files = {n: archive.read(n) for n in archive.namelist() if not n.endswith('/')}
        else:
            with tarfile.open(artifact) as archive:
                files = {m.name: archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
        all_names[artifact.name] = sorted(files)
        prefix = "" if artifact == wheel else sdist.name.removesuffix(".tar.gz") + "/src/"
        for bundle in ("_path_import", "_lofter"):
            directory = root / "src/pythonopenscad" / bundle
            for source in [directory / "LICENSE", *directory.glob("*.py")]:
                key = f"{prefix}pythonopenscad/{bundle}/{source.name}"
                assert files[key] == source.read_bytes(), key
        for name, data in files.items():
            assert not any(part in name.split('/') for part in ('.venv', '.git', '__pycache__', 'artifacts'))
            assert not name.endswith(('m3d_util.py', 'my_model.scad', 'migration-source-sha256.json', '.pyc'))
            assert b'D:\\projects\\' not in data and b'C:\\Users\\gianni' not in data, name
    with zipfile.ZipFile(wheel) as archive:
        name, = [n for n in archive.namelist() if n.endswith('.dist-info/METADATA')]
        metadata = BytesParser().parsebytes(archive.read(name))
    expected_version = re.search(r'^version\s*=\s*"([^"]+)"',
                                 (root / 'pyproject.toml').read_text(), re.MULTILINE).group(1)
    assert metadata['Version'] == expected_version
    assert metadata['Requires-Python'] == '>=3.10'
    assert any('manifold3d<5,>=4.0.0' in s for s in metadata.get_all('Requires-Dist'))
    assert 'threemf' not in metadata.get_all('Provides-Extra', [])
    assert any(req.startswith('anchorscad-3mf>=') and ';' not in req
               for req in metadata.get_all('Requires-Dist'))
    env_vars = os.environ.copy()
    env_vars.pop('PYTHONPATH', None)
    env_vars.pop('PYTHONHOME', None)
    with tempfile.TemporaryDirectory(prefix='pythonopenscad-wheel-') as temporary:
        temp = Path(temporary)
        environment = temp / 'venv'
        run('uv', 'venv', '--python', sys.executable, str(environment), env=env_vars)
        python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        run('uv', 'pip', 'install', '--python', str(python), '--link-mode', 'copy',
            str(wheel), env=env_vars)
        probe = (
            'import json,sys; from pathlib import Path; from importlib.metadata import version; '
            'import runpy, importlib.util; '
            'assert importlib.util.find_spec("pythonopenscad_path") is None; '
            'assert importlib.util.find_spec("pythonopenscad_lofter") is None; '
            f'factory = runpy.run_path({str(root / "examples/gists_paths/factory.py")!r}); '
            'assert factory["model"]._build_path({}).volume() > 0; '
            'import pythonopenscad as p; import anchorscad_lib.threemf as threemf; '
            'assert Path(threemf.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()); '
            'assert Path(p.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()); '
            'from pythonopenscad.threemf import write_3mf; '
            'write_3mf(p.Cube(2), "smoke.3mf"); '
            'assert threemf.read_model("smoke.3mf").resources.objects[0].mesh is not None; '
            'assert version("manifold3d").startswith("4."); '
            f'assert version("pythonopenscad")=={expected_version!r}; '
            'print(json.dumps({"python":sys.version,"package":p.__file__,"manifold3d":version("manifold3d")}))'
        )
        run(str(python), '-I', '-c', probe, cwd=temp, env=env_vars)
        run('uv', 'pip', 'install', '--python', str(python), 'pytest', 'anchorscad-test-tools', env=env_vars)
        run(str(python), '-I', '-m', 'pytest', str(root / 'tests'), '-c', str(root / 'pytest.ini'),
            '-q', '--tb=short', f'--junitxml={dist / "wheel-tests.xml"}', cwd=temp, env=env_vars)
        run('uv', 'pip', 'check', '--python', str(python), env=env_vars)
    (dist / 'artifact-contents.json').write_text(json.dumps(all_names, indent=2) + '\n')
    print('Artifact audit and fresh wheel installation passed:', wheel.name, sdist.name)


if __name__ == '__main__':
    main()
