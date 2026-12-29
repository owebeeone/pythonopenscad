"""Copy or check the private converter against a pythonopenscad-path checkout."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="path to the canonical pythonopenscad-path checkout")
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()

    source = args.checkout / "src" / "pythonopenscad_path"
    vendor = Path(__file__).resolve().parents[1] / "src" / "pythonopenscad" / "_path_import"
    if not (source / "__init__.py").is_file():
        parser.error(f"converter package not found in {source}")

    files = {file.name: file.read_bytes() for file in sorted(source.glob("*.py"))}
    stale = sorted(file.name for file in vendor.glob("*.py") if file.name not in files)
    if stale:
        parser.error(f"stale files in {vendor}: {', '.join(stale)}")
    if args.check:
        different = [name for name, data in files.items()
                     if not (vendor / name).is_file() or (vendor / name).read_bytes() != data]
        if different:
            parser.error(f"vendor copy needs synchronization: {', '.join(different)}")
    else:
        vendor.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (vendor / name).write_bytes(data)


if __name__ == "__main__":
    main()
