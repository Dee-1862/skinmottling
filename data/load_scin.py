"""SCIN manifest loader. No downloader is assumed until source/terms are verified."""
from __future__ import annotations
import argparse
from pathlib import Path
from data.common import read_manifest, grouped_split


def load(manifest: Path, *, case_key: str = "case_id"):
    frame = read_manifest(manifest, required=("image_path",))
    if case_key not in frame:
        raise ValueError(f"SCIN manifest lacks {case_key!r}; patient-disjoint analysis is unavailable")
    train, test = grouped_split(frame, case_key)
    return frame, train, test


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--case-key", default="case_id")
    args = p.parse_args()
    frame, train, test = load(args.manifest, case_key=args.case_key)
    print(f"eligible_rows={len(frame)} train_rows={len(train)} test_rows={len(test)}")


if __name__ == "__main__":
    main()
