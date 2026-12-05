"""Durable agent state (SQLite): what was decided, what was sent, what the server answered.

The tables make every decision survive a restart:
* ``submissions`` - one row per (session, event). The exact envelope is stored *before* it is sent; the
  receipt is attached after acceptance. A restart re-sends the stored bytes, never a new forecast.
* ``outbox``      - central evidence envelopes waiting for (or holding) a receipt.
* ``labels``      - per prediction: model/served/baseline probabilities, settled to 0/1 once the target
  bar is visible and valid (delayed labels; performance statistics use settled rows only).
* ``counters``    - monotonically increasing counts restored into the metrics after a restart.
* ``kv``          - small agent status values (last event, last receipt, warm-up done ...).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from nvda.evidence import utcnow

_SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    session_id TEXT NOT NULL, event_id TEXT NOT NULL, envelope TEXT NOT NULL, deadline_utc TEXT,
    created_at TEXT NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
    http_status INTEGER, receipt TEXT, last_error TEXT, latency_seconds REAL,
    PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS outbox (
    evidence_id TEXT PRIMARY KEY, session_id TEXT, envelope TEXT NOT NULL, created_at TEXT NOT NULL,
    status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, http_status INTEGER, receipt TEXT,
    last_error TEXT);
CREATE TABLE IF NOT EXISTS labels (
    session_id TEXT NOT NULL, event_id TEXT NOT NULL, as_of TEXT NOT NULL, target_date TEXT,
    model_version TEXT, p_model REAL, p_served REAL, p_baseline REAL, served_version TEXT,
    y INTEGER, settled_at TEXT, PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS counters (name TEXT PRIMARY KEY, value REAL NOT NULL);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""

# submission statuses
PENDING, ACCEPTED, FAILED = "PENDING", "ACCEPTED", "FAILED"
# outbox statuses (FAILED = rejected by the server, EXPIRED = evidence cutoff passed)
EXPIRED = "EXPIRED"


class AgentState:
    def __init__(self, db_path: Path):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False, isolation_level=None, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    def _one(self, sql: str, args=()) -> tuple | None:
        with self._lock:
            return self._db.execute(sql, args).fetchone()

    def _all(self, sql: str, args=()) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def _exec(self, sql: str, args=()) -> int:
        with self._lock:
            return self._db.execute(sql, args).rowcount

    # ------------------------------------------------------------------ submissions

    def get_submission(self, session_id: str, event_id: str) -> dict | None:
        row = self._one("SELECT envelope, deadline_utc, status, attempts, http_status, receipt, last_error, "
                        "latency_seconds, created_at FROM submissions WHERE session_id=? AND event_id=?",
                        (session_id, event_id))
        if row is None:
            return None
        return {"envelope": json.loads(row[0]), "deadline_utc": row[1], "status": row[2], "attempts": row[3],
                "http_status": row[4], "receipt": json.loads(row[5]) if row[5] else None,
                "last_error": row[6], "latency_seconds": row[7], "created_at": row[8]}

    def save_submission(self, session_id: str, event_id: str, envelope: dict, deadline_utc: str | None) -> bool:
        """Persist the decision before sending. Returns False if this event already has one (kept)."""
        return self._exec("INSERT OR IGNORE INTO submissions(session_id, event_id, envelope, deadline_utc, "
                          "created_at, status) VALUES (?,?,?,?,?,?)",
                          (session_id, event_id, json.dumps(envelope), deadline_utc, utcnow(), PENDING)) == 1

    def next_attempt_no(self, session_id: str, event_id: str) -> int:
        with self._lock:
            self._db.execute("UPDATE submissions SET attempts = attempts + 1 WHERE session_id=? AND event_id=?",
                             (session_id, event_id))
            return self._db.execute("SELECT attempts FROM submissions WHERE session_id=? AND event_id=?",
                                    (session_id, event_id)).fetchone()[0]

    def finish_submission(self, session_id: str, event_id: str, status: str, http_status: int | None,
                          receipt: dict | None, error: str | None, latency: float | None = None) -> None:
        self._exec("UPDATE submissions SET status=?, http_status=?, receipt=COALESCE(?, receipt), last_error=?, "
                   "latency_seconds=COALESCE(latency_seconds, ?) WHERE session_id=? AND event_id=?",
                   (status, http_status, json.dumps(receipt) if receipt else None, error, latency,
                    session_id, event_id))

    def pending_submissions(self, session_id: str) -> list[dict]:
        rows = self._all("SELECT event_id FROM submissions WHERE session_id=? AND status=? ORDER BY created_at",
                         (session_id, PENDING))
        return [{"event_id": r[0], **self.get_submission(session_id, r[0])} for r in rows]

    def latest_submission(self) -> dict | None:
        row = self._one("SELECT session_id, event_id FROM submissions ORDER BY created_at DESC, rowid DESC LIMIT 1")
        return None if row is None else {"session_id": row[0], "event_id": row[1], **self.get_submission(*row)}

    def latencies(self) -> list[float]:
        """Event processing durations (fetch -> receipt) of every decided event, for the latency histogram."""
        return [r[0] for r in self._all("SELECT latency_seconds FROM submissions WHERE latency_seconds IS NOT NULL")]

    def accepted_counts(self) -> dict[str, int]:
        """Accepted records by envelope status (PREDICTED / ABSTAINED)."""
        out = {"PREDICTED": 0, "ABSTAINED": 0}
        for (env,) in self._all("SELECT envelope FROM submissions WHERE status=?", (ACCEPTED,)):
            status = json.loads(env).get("status")
            out[status] = out.get(status, 0) + 1
        return out

    # ------------------------------------------------------------------ outbox

    def enqueue_evidence(self, envelope: dict) -> bool:
        return self._exec("INSERT OR IGNORE INTO outbox(evidence_id, session_id, envelope, created_at, status) "
                          "VALUES (?,?,?,?,?)", (envelope["evidence_id"], envelope.get("session_id"),
                                                 json.dumps(envelope), utcnow(), PENDING)) == 1

    def pending_evidence(self, limit: int = 50) -> list[dict]:
        rows = self._all("SELECT evidence_id, envelope, attempts FROM outbox WHERE status=? "
                         "ORDER BY created_at, rowid LIMIT ?", (PENDING, limit))
        return [{"evidence_id": r[0], "envelope": json.loads(r[1]), "attempts": r[2]} for r in rows]

    def evidence_attempted(self, evidence_id: str, status: str, http_status: int | None,
                           receipt: dict | None, error: str | None) -> None:
        self._exec("UPDATE outbox SET status=?, attempts=attempts+1, http_status=?, receipt=?, last_error=? "
                   "WHERE evidence_id=?", (status, http_status, json.dumps(receipt) if receipt else None,
                                           error, evidence_id))

    def expire_evidence(self) -> int:
        return self._exec("UPDATE outbox SET status=? WHERE status=?", (EXPIRED, PENDING))

    def outbox_counts(self) -> dict[str, int]:
        return {s: n for s, n in self._all("SELECT status, COUNT(*) FROM outbox GROUP BY status")}

    # ------------------------------------------------------------------ labels

    def record_label(self, session_id: str, event_id: str, as_of: str, target_date: str | None,
                     model_version: str | None, p_model: float | None, p_served: float | None,
                     p_baseline: float | None, served_version: str | None) -> None:
        self._exec("INSERT OR IGNORE INTO labels(session_id, event_id, as_of, target_date, model_version, "
                   "p_model, p_served, p_baseline, served_version) VALUES (?,?,?,?,?,?,?,?,?)",
                   (session_id, event_id, as_of, target_date, model_version, p_model, p_served, p_baseline,
                    served_version))

    def unsettled_labels(self) -> list[dict]:
        rows = self._all("SELECT session_id, event_id, as_of, target_date FROM labels "
                         "WHERE y IS NULL AND target_date IS NOT NULL ORDER BY as_of")
        return [{"session_id": r[0], "event_id": r[1], "as_of": r[2], "target_date": r[3]} for r in rows]

    def settle_label(self, session_id: str, event_id: str, y: int) -> None:
        self._exec("UPDATE labels SET y=?, settled_at=? WHERE session_id=? AND event_id=? AND y IS NULL",
                   (int(y), utcnow(), session_id, event_id))

    def matured(self, model_version: str | None = None) -> list[dict]:
        """Settled predictions oldest -> newest as {p, b, y} (optionally for one model version)."""
        sql = ("SELECT p_model, p_baseline, y, model_version, p_served FROM labels WHERE y IS NOT NULL "
               "AND p_model IS NOT NULL AND p_baseline IS NOT NULL")
        args: tuple = ()
        if model_version is not None:
            sql, args = sql + " AND model_version=?", (model_version,)
        return [{"p": r[0], "b": r[1], "y": r[2], "model_version": r[3], "p_served": r[4]}
                for r in self._all(sql + " ORDER BY as_of", args)]

    # ------------------------------------------------------------------ counters / kv

    def incr(self, name: str, by: float = 1) -> None:
        self._exec("INSERT INTO counters(name, value) VALUES (?, ?) "
                   "ON CONFLICT(name) DO UPDATE SET value = value + excluded.value", (name, by))

    def counter(self, name: str) -> float:
        row = self._one("SELECT value FROM counters WHERE name=?", (name,))
        return 0 if row is None else row[0]

    def counters(self) -> dict[str, float]:
        return {n: v for n, v in self._all("SELECT name, value FROM counters")}

    def set(self, key: str, value) -> None:
        self._exec("INSERT OR REPLACE INTO kv(key, value) VALUES (?, ?)", (key, json.dumps(value)))

    def get(self, key: str, default=None):
        row = self._one("SELECT value FROM kv WHERE key=?", (key,))
        return default if row is None else json.loads(row[0])
