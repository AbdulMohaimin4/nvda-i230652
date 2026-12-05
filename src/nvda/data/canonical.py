"""Canonical hashing exactly as the integration contract specifies."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def canonical_bars_bytes(bars: list) -> bytes:
    """JSON array of received bars sorted by date (stable for duplicates), sorted keys, compact."""
    ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def data_sha256(bars: list) -> str | None:
    """Lowercase SHA-256 hex of canonical input, or None when serialisation fails (e.g. NaN)."""
    try:
        return hashlib.sha256(canonical_bars_bytes(bars)).hexdigest()
    except (ValueError, TypeError):
        return None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
