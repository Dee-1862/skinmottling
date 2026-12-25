"""Audit reachable image URLs from a user-supplied SkinCon-style CSV."""
from __future__ import annotations
import argparse
from pathlib import Path
from urllib.request import Request, urlopen
import pandas as pd


def audit_urls(csv_path: Path, url_column: str, *, timeout: float = 10.0) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    if url_column not in frame:
        raise ValueError(f"CSV lacks URL column {url_column!r}")
    statuses = []
    for url in frame[url_column].fillna("").astype(str):
        if not url.startswith(("https://", "http://")):
            statuses.append((None, "invalid_or_missing_url"))
            continue
        try:
            req = Request(url, method="HEAD", headers={"User-Agent": "skin-optics-benchmark/0.1"})
            with urlopen(req, timeout=timeout) as response:
                statuses.append((response.status, "reachable"))
        except Exception as exc:  # URL availability is an audit outcome, not fatal.
            statuses.append((None, type(exc).__name__))
    frame["http_status"] = [s[0] for s in statuses]
    frame["retrieval_status"] = [s[1] for s in statuses]
    return frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--url-column", required=True)
    p.add_argument("--output", type=Path, default=Path("data/cache/skincon_url_audit.csv"))
    args = p.parse_args()
    out = audit_urls(args.csv, args.url_column)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(out["retrieval_status"].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
