"""Persistent store of validated daily bars and immutable raw-snapshot archive.

Merge rules (spec: "do not blindly append the whole window"):
* A valid bar in the current snapshot is authoritative for its date: it is added, or it replaces
  the stored bar (a correction/repair).
* A malformed bar never replaces a stored valid bar and is never stored itself; the date keeps its
  previously validated observation, or stays absent if none exists.
* Dates outside the snapshot window are left untouched (older history is kept separately).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from nvda.data.validate import Bar, SnapshotReport


class HistoryStore:
    def __init__(self, db_path: Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS bars (date TEXT PRIMARY KEY, bar TEXT NOT NULL, source TEXT NOT NULL)")

    def close(self) -> None:
        self._db.close()

    def apply_snapshot(self, report: SnapshotReport, source: str) -> dict:
        """Merge a validated snapshot. Returns what changed, for the agent trace."""
        added, corrected = [], []
        with self._lock:
            # IMMEDIATE takes the write lock up front: a deferred transaction that reads first cannot wait
            # for another writer (SQLite returns "database is locked" at once instead of retrying).
            self._db.execute("BEGIN IMMEDIATE")
            try:
                for d, bar in report.valid.items():
                    row = self._db.execute("SELECT bar FROM bars WHERE date=?", (d,)).fetchone()
                    payload = json.dumps(bar.as_dict(), sort_keys=True)
                    if row is None:
                        added.append(d)
                    elif row[0] != payload:
                        corrected.append(d)
                    else:
                        continue
                    self._db.execute("INSERT OR REPLACE INTO bars(date, bar, source) VALUES (?,?,?)",
                                     (d, payload, source))
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        invalid_dates = sorted({r["date"] for r in report.invalid if isinstance(r.get("date"), str)})
        kept = [d for d in invalid_dates if self.get(d) is not None]
        return {"added": len(added), "corrected": corrected, "invalid_dates": invalid_dates,
                "kept_previous_valid": kept}

    def get(self, d: str) -> Bar | None:
        with self._lock:
            row = self._db.execute("SELECT bar FROM bars WHERE date=?", (d,)).fetchone()
        return None if row is None else Bar(**json.loads(row[0]))

    def bars(self, until: str | None = None) -> list[Bar]:
        q, args = "SELECT bar FROM bars", ()
        if until is not None:
            q, args = q + " WHERE date <= ?", (until,)
        with self._lock:
            rows = self._db.execute(q + " ORDER BY date", args).fetchall()
        return [Bar(**json.loads(r[0])) for r in rows]

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM bars").fetchone()[0]


def archive_snapshot(root: Path, session_id: str, event_id: str | None, raw: bytes) -> Path:
    """Store the exact received response bytes; never overwrite an earlier archive."""
    d = Path(root) / "snapshots" / (session_id or "offline")
    d.mkdir(parents=True, exist_ok=True)
    stem = event_id or "warmup"
    path, n = d / f"{stem}.json", 1
    while path.exists():
        if path.read_bytes() == raw:
            return path
        n += 1
        path = d / f"{stem}.{n}.json"
    path.write_bytes(raw)
    return path
