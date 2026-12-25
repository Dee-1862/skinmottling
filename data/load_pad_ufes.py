"""Inspect a locally obtained PAD-UFES-20 archive without redistributing it."""
from __future__ import annotations
import argparse
from pathlib import Path
import zipfile


def inspect_archive(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Place the legally obtained archive at {path}")
    if not zipfile.is_zipfile(path):
        raise ValueError("Expected a ZIP archive")
    with zipfile.ZipFile(path) as archive:
        return [name for name in archive.namelist() if not name.endswith("/")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    files = inspect_archive(args.archive)
    print(f"archive_files={len(files)}")
    print("Metadata parsing requires a separately audited mapping; archive listing is not a benchmark manifest.")


if __name__ == "__main__":
    main()
