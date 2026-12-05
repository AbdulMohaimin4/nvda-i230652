"""Extract the NVDA rows of the supplied multi-ticker CSV into the spec's six-column format.

Usage: python scripts/extract_nvda.py <all_stocks_5yr.csv> <out.csv> [--until YYYY-MM-DD]

Values are copied verbatim (no re-adjustment, no rounding). Stdlib only, so it is reproducible
anywhere. --until produces the initial (v1) training snapshot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib

COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--until", default=None)
    args = ap.parse_args()

    with open(args.src, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("Name") == "NVDA"]
    rows.sort(key=lambda r: r["date"])
    if args.until:
        rows = [r for r in rows if r["date"] <= args.until]
    with open(args.dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r[c] for c in COLUMNS])
    digest = hashlib.sha256(open(args.dst, "rb").read()).hexdigest()
    print(f"wrote {len(rows)} rows {rows[0]['date']}..{rows[-1]['date']} -> {args.dst} sha256={digest}")


if __name__ == "__main__":
    main()
