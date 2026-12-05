"""Strict validation of daily OHLCV bars (spec section 4 + contract v1).

Invalid observations are quarantined with reasons; they are never repaired or fabricated.
"""
from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int

    def as_dict(self) -> dict:
        return {"date": self.date, "open": self.open, "high": self.high, "low": self.low,
                "close": self.close, "volume": self.volume}


def _number(value, name: str, reasons: list[str]) -> float | None:
    if isinstance(value, bool) or value is None:
        reasons.append(f"{name}_missing_or_non_numeric")
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            reasons.append(f"{name}_non_numeric")
            return None
    if not isinstance(value, (int, float)):
        reasons.append(f"{name}_non_numeric")
        return None
    value = float(value)
    if not math.isfinite(value):
        reasons.append(f"{name}_not_finite")
        return None
    return value


def _volume(value, reasons: list[str]) -> int | None:
    number = _number(value, "volume", reasons)
    if number is None:
        return None
    if not float(number).is_integer():
        reasons.append("volume_fractional")
        return None
    if number < 0:
        reasons.append("volume_negative")
        return None
    return int(number)


def _date(value, reasons: list[str]) -> str | None:
    if not isinstance(value, str) or not _DATE_RE.match(value.strip()):
        reasons.append("date_invalid_format")
        return None
    try:
        date.fromisoformat(value.strip())
    except ValueError:
        reasons.append("date_invalid_calendar")
        return None
    return value.strip()


def validate_bar(raw) -> tuple[Bar | None, list[str]]:
    """Validate one bar. Returns (bar, []) or (None, reasons)."""
    reasons: list[str] = []
    if not isinstance(raw, dict):
        return None, ["row_not_object"]
    missing = [c for c in REQUIRED_COLUMNS if c not in raw]
    if missing:
        return None, [f"missing_{c}" for c in missing]
    d = _date(raw["date"], reasons)
    o = _number(raw["open"], "open", reasons)
    h = _number(raw["high"], "high", reasons)
    lo = _number(raw["low"], "low", reasons)
    c = _number(raw["close"], "close", reasons)
    v = _volume(raw["volume"], reasons)
    if None not in (o, h, lo, c):
        if min(o, h, lo, c) <= 0:
            reasons.append("price_not_positive")
        if lo > h:
            reasons.append("low_above_high")
        if not (lo <= o <= h):
            reasons.append("open_outside_low_high")
        if not (lo <= c <= h):
            reasons.append("close_outside_low_high")
    if reasons or d is None or v is None:
        return None, reasons or ["invalid"]
    return Bar(d, o, h, lo, c, v), []


@dataclass
class SnapshotReport:
    valid: dict[str, Bar] = field(default_factory=dict)          # date -> bar
    invalid: list[dict] = field(default_factory=list)            # {"index", "date", "reasons"}
    duplicate_dates: list[str] = field(default_factory=list)
    out_of_order: bool = False
    total_rows: int = 0

    @property
    def n_invalid(self) -> int:
        return len(self.invalid)

    def summary(self) -> dict:
        return {
            "total_rows": self.total_rows,
            "valid_rows": len(self.valid),
            "invalid_rows": self.n_invalid,
            "duplicate_dates": self.duplicate_dates[:20],
            "out_of_order": self.out_of_order,
            "invalid_samples": self.invalid[:10],
        }


def validate_snapshot(rows: list) -> SnapshotReport:
    """Validate a list of raw bars.

    Duplicate dates: identical copies collapse to one (flagged); conflicting copies make the
    date invalid (we cannot know which observation is real).
    """
    report = SnapshotReport(total_rows=len(rows) if isinstance(rows, list) else 0)
    if not isinstance(rows, list):
        report.invalid.append({"index": None, "date": None, "reasons": ["bars_not_list"]})
        return report
    seen: dict[str, Bar] = {}
    conflicting: set[str] = set()
    prev_date = None
    for idx, raw in enumerate(rows):
        bar, reasons = validate_bar(raw)
        raw_date = raw.get("date") if isinstance(raw, dict) else None
        if bar is None:
            report.invalid.append({"index": idx, "date": raw_date, "reasons": reasons})
            continue
        if prev_date is not None and bar.date < prev_date:
            report.out_of_order = True
        prev_date = bar.date if prev_date is None else max(prev_date, bar.date)
        if bar.date in seen:
            report.duplicate_dates.append(bar.date)
            if seen[bar.date] != bar:
                conflicting.add(bar.date)
            continue
        seen[bar.date] = bar
    for d in sorted(conflicting):
        del seen[d]
        report.invalid.append({"index": None, "date": d, "reasons": ["duplicate_date_conflicting"]})
    # A raw row whose date duplicates a valid row but which is itself malformed also makes the
    # date ambiguous; keep the valid copy only if no malformed copy claims the same date.
    malformed_dates = {r["date"] for r in report.invalid if isinstance(r.get("date"), str)}
    for d in list(seen):
        if d in malformed_dates:
            report.duplicate_dates.append(d)
            del seen[d]
            report.invalid.append({"index": None, "date": d, "reasons": ["duplicate_date_with_malformed_copy"]})
    report.valid = dict(sorted(seen.items()))
    return report


def read_csv_rows(path: Path) -> list[dict]:
    """Read the development CSV as raw string rows (validation happens separately)."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = tuple(reader.fieldnames or ())
        if len(header) != len(REQUIRED_COLUMNS) or set(header) != set(REQUIRED_COLUMNS):
            raise ValueError(f"CSV must have exactly columns {REQUIRED_COLUMNS}, got {header}")
        return [dict(row) for row in reader]
