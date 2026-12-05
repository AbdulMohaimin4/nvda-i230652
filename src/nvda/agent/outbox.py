"""Central evidence delivery (POST /v1/agent-events), decoupled from predictions.

Every local agent event is queued here as the exact central envelope, persisted first, then sent by a
background thread. A slow or failing evidence endpoint therefore never delays an on-time prediction.
Transient failures stay queued and are retried with backoff until the server's evidence cutoff
(``evidence_deadline_utc``); after the cutoff the remainder is marked EXPIRED. Every attempt is written
to ``agent_receipts.jsonl`` (payload, http_status, receipt, timestamp_utc, error).
"""
from __future__ import annotations

import json
import logging
import math
import threading
from datetime import datetime
from typing import Any

from nvda.agent.client import MAX_EVIDENCE_BYTES, MarketClient, serialize
from nvda.agent.state import ACCEPTED, FAILED, PENDING, AgentState
from nvda.evidence import EvidenceLog, utcnow

log = logging.getLogger(__name__)

BATCH = 50
IDLE_SECONDS = 1.0
MAX_BACKOFF = 10.0


def json_safe(obj: Any) -> Any:
    """Plain JSON types only: numpy scalars -> Python, non-finite floats -> None, unknown -> str."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return float(obj) if math.isfinite(obj) else None
    if hasattr(obj, "item"):  # numpy scalar
        return json_safe(obj.item())
    return str(obj)


def fit_size(envelope: dict) -> dict:
    """Keep the envelope under 64 KiB: oversize details are replaced by a reference to the local log."""
    env = json_safe(envelope)
    size = len(serialize(env))
    if size <= MAX_EVIDENCE_BYTES:
        return env
    details = env.get("details") or {}
    small = {k: v for k, v in details.items() if len(json.dumps(v)) <= 512}
    env["details"] = {**small, "truncated": True, "original_bytes": size,
                      "omitted_keys": sorted(set(details) - set(small)),
                      "artifact_ref": f"agent_events.jsonl#evidence_id={env.get('evidence_id')}"}
    if len(serialize(env)) > MAX_EVIDENCE_BYTES:  # still too big: keep only the reference
        env["details"] = {"truncated": True, "original_bytes": size,
                          "artifact_ref": f"agent_events.jsonl#evidence_id={env.get('evidence_id')}"}
    return env


class EvidenceOutbox:
    def __init__(self, state: AgentState, client: MarketClient, evidence: EvidenceLog):
        self.state = state
        self.client = client
        self.evidence = evidence
        self.deadline: datetime | None = None   # server evidence cutoff, once announced
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._backoff = 0.0

    # ------------------------------------------------------------------ producer side

    def enqueue(self, envelope: dict) -> None:
        """EvidenceLog.central_hook: persist now, send in the background."""
        self.state.enqueue_evidence(fit_size(envelope))
        self._wake.set()

    def set_deadline(self, deadline: datetime | None) -> None:
        if deadline is not None:
            self.deadline = deadline

    # ------------------------------------------------------------------ sender

    def past_deadline(self) -> bool:
        return self.deadline is not None and self.client.server_now() >= self.deadline

    def send_pending(self) -> dict:
        """One delivery pass. Returns counts; stops the pass at the first transient failure."""
        sent = failed = 0
        if self.past_deadline():
            expired = self.state.expire_evidence()
            return {"sent": 0, "failed": 0, "expired": expired, "transient": False}
        for item in self.state.pending_evidence(BATCH):
            env = item["envelope"]
            out = self.client.post_agent_event(env, deadline=None)
            attempt = out.attempts[-1] if out.attempts else None
            http_status = attempt.http_status if attempt else out.http_status
            error = None if out.accepted else (out.error.describe() if out.error else "not accepted")
            self.evidence.agent_receipts.write({
                "timestamp_utc": attempt.timestamp_utc if attempt else utcnow(), "payload": env,
                "http_status": http_status, "receipt": out.receipt, "error": error})
            if out.accepted:
                self.state.evidence_attempted(item["evidence_id"], ACCEPTED, http_status, out.receipt, None)
                self.state.incr("evidence_accepted_total")
                sent += 1
            elif out.error is not None and out.error.retryable:
                self.state.evidence_attempted(item["evidence_id"], PENDING, http_status, None, error)
                self.state.incr("evidence_failures_total")
                return {"sent": sent, "failed": failed, "expired": 0, "transient": True}
            else:  # 401/403/409/413/422: the server will not accept this envelope; never resend blindly
                self.state.evidence_attempted(item["evidence_id"], FAILED, http_status, None, error)
                self.state.incr("evidence_failures_total")
                failed += 1
        return {"sent": sent, "failed": failed, "expired": 0, "transient": False}

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                result = self.send_pending()
            except Exception:  # noqa: BLE001 - never let the sender die
                log.exception("evidence delivery pass crashed")
                result = {"transient": True}
            if result.get("transient"):
                # back off only while nothing gets through; a pass that delivered something resets it
                self._backoff = 1.0 if result.get("sent") else min(max(self._backoff * 2, 1.0), MAX_BACKOFF)
                self._stop.wait(self._backoff)
                continue
            self._backoff = 0.0
            if self.past_deadline() and not self.state.pending_evidence(1):
                log.info("evidence cutoff passed; outbox finished")
                return
            self._wake.wait(IDLE_SECONDS)
            self._wake.clear()

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="evidence-outbox", daemon=True)
            self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
