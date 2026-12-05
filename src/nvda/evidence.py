"""Evidence logging: UTF-8 JSON Lines, append-only, never containing secrets."""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
           "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}

_SECRET_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]+|https://hooks\.slack\.com/services/[A-Za-z0-9/]+")


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact(text: str) -> str:
    return _SECRET_RE.sub(lambda m: (m.group(1) or "") + "[REDACTED]", text)


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = redact(json.dumps(record, ensure_ascii=False, sort_keys=False, default=str))
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()


class EvidenceLog:
    """Local agent trace plus an optional hook that queues central evidence (replay only)."""

    def __init__(self, root: Path, roll_no: str, session_id: str | None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.roll_no = roll_no
        self.session_id = session_id
        self.agent_events = JsonlWriter(self.root / "agent_events.jsonl")
        self.predictions = JsonlWriter(self.root / "predictions.jsonl")
        self.agent_receipts = JsonlWriter(self.root / "agent_receipts.jsonl")
        self.central_hook: Callable[[dict], None] | None = None
        self.listeners: list[Callable[[dict], None]] = []

    def event(self, action: str, outcome: str, details: dict, event_id: str | None = None,
              model_version: str | None = None, central: bool = True) -> str:
        assert action in ACTIONS, action
        evidence_id = f"{(event_id or 'session')[:40]}-{action.lower()}-{uuid.uuid4().hex[:12]}"
        ts = utcnow()
        record = {"timestamp_utc": ts, "roll_no": self.roll_no, "session_id": self.session_id,
                  "event_id": event_id, "action": action, "outcome": outcome,
                  "model_version": model_version, "details": details, "evidence_id": evidence_id}
        self.agent_events.write(record)
        for fn in self.listeners:
            fn(record)
        if central and self.central_hook is not None:
            self.central_hook({"schema_version": "1.0", "roll_no": self.roll_no,
                               "session_id": self.session_id, "event_id": event_id,
                               "evidence_id": evidence_id, "timestamp_utc": ts, "action": action,
                               "outcome": outcome, "model_version": model_version, "details": details})
        return evidence_id
