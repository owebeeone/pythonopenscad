"""Sync pinned GitHub geometry releases, or verify the offline build inputs."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "src/pythonopenscad"
# Digest the selected files in Git path order, independent of gzip metadata.
PINS = {
    "path": ("_path_import", "v0.1.1", "778be87ae36ee284d79177c8124282438a772d2a",
             "9baa4f5c84093ce6b367b2a965619ae19cde99715ec55f806bb245b77407509c"),
    "lofter": ("_lofter", "v0.1.1", "47a75b27a3c0335e49522c105925b05a95113d64",
               "703914ae7e2ab3f9f00ebaaf82ce89919a89668ed7ab85f32c78acce67814e6d"),
}


def release_files(name, tag, revision, expected):
    url = f"https://codeload.github.com/owebeeone/pythonopenscad-{name}/tar.gz/refs/tags/{tag}"
    with urlopen(url, timeout=60) as response:
        data = response.read()
    files = {}
    with tarfile.open(fileobj=BytesIO(data), mode="r:gz") as archive:
        if archive.pax_headers.get("comment") != revision:
            raise SystemExit(f"{name} {tag} does not match pinned commit {revision}")
        for entry in archive:
            if not entry.isfile():
                continue
            path = PurePosixPath(*PurePosixPath(entry.name).parts[1:])
            if str(path) == "LICENSE" or (
                path.parent == PurePosixPath("src", f"pythonopenscad_{name}") and path.suffix == ".py"
            ):
                files[str(path)] = archive.extractfile(entry).read()
    digest = sha256()
    for path, content in sorted(files.items()):
        digest.update(path.encode() + b"\0" + sha256(content).digest())
    if digest.hexdigest() != expected:
        raise SystemExit(f"{name} {tag} source or license mismatch: {digest.hexdigest()}")
    return {PurePosixPath(path).name: content for path, content in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report differences without writing")
    args = parser.parse_args()
    for name, (directory, tag, revision, digest) in PINS.items():
        target = ROOT / directory
        files = release_files(name, tag, revision, digest)
        extra = {p.name for p in target.glob("*.py")} - files.keys()
        if extra:
            raise SystemExit(f"Review obsolete files in {target}: {sorted(extra)}")
        for leaf, content in files.items():
            output = target / leaf
            if args.check:
                if not output.is_file() or output.read_bytes() != content:
                    raise SystemExit(f"Out of sync: {output}")
            else:
                target.mkdir(exist_ok=True)
                output.write_bytes(content)
        print(f"Verified {name} {tag} ({len(files)} files)")


if __name__ == "__main__":
    main()
