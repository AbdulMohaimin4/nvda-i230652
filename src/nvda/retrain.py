"""Automatic retraining controller.

Every new actionable drift alert calls ``request``. On each processed event the agent calls
``maybe_start``: if safe labelled data is insufficient the attempt is recorded as BLOCKED and the
request stays pending, so retraining resumes automatically once enough labels have matured.
Training runs in a background thread so event polling and predictions are never delayed.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Callable

import pandas as pd

from nvda.evidence import EvidenceLog, utcnow
from nvda.features import training_matrix
from nvda.lifecycle import Registry
from nvda.pipeline import run_training_cycle, write_manifest
from nvda.policy import Policy

log = logging.getLogger(__name__)


class RetrainController:
    def __init__(self, registry: Registry, policy: Policy, evidence: EvidenceLog, tracking_uri: str,
                 state_path: Path | None = None, background: bool = True):
        self.registry = registry
        self.policy = policy
        self.evidence = evidence
        self.tracking_uri = tracking_uri
        self.state_path = Path(state_path) if state_path else None
        self.background = background
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.pending: dict | None = None
        self.last_outcome: dict | None = None
        self.on_outcome: list[Callable[[dict], None]] = []
        if self.state_path and self.state_path.exists():
            saved = json.loads(self.state_path.read_text())
            self.pending, self.last_outcome = saved.get("pending"), saved.get("last_outcome")

    # ------------------------------------------------------------------ state
    def _save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"pending": self.pending, "last_outcome": self.last_outcome}, default=str))
            tmp.replace(self.state_path)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------ API
    def request(self, trigger_evidence_id: str, drift_summary: dict, event_id: str | None,
                model_version: str | None) -> str:
        with self._lock:
            trigger = {"type": "drift_alert", "trigger_evidence_id": trigger_evidence_id,
                       "event_id": event_id, "reason": drift_summary.get("reason"),
                       "drifting_features": drift_summary.get("drifting_features"),
                       "performance": {k: drift_summary.get("performance", {}).get(k)
                                       for k in ("brier_flag", "bias_flag", "brier_excess", "mean_signed_error")},
                       "requested_at": utcnow()}
            superseded = self.pending
            self.pending = trigger
            self._save()
        return self.evidence.event("RETRAIN_REQUESTED", "QUEUED", {
            "trigger_evidence_id": trigger_evidence_id, "trigger": trigger,
            "superseded_request": superseded, "training_in_progress": self.running}, event_id, model_version)

    def data_sufficiency(self, df: pd.DataFrame, as_of: str) -> dict:
        visible = df[df["date"] <= as_of]
        _, y, _ = training_matrix(visible)
        cur = self.registry.current()
        cutoff = cur.trained_through if cur else None
        new_labels = int((visible["date"] > cutoff).sum()) if cutoff else len(y)
        need_total = self.policy.min_train_labels + self.policy.min_holdout
        ok = len(y) >= need_total and new_labels >= self.policy.min_new_labels_for_retrain
        return {"sufficient": bool(ok), "labelled_rows": int(len(y)), "required_labelled_rows": need_total,
                "new_labels_since_cutoff": new_labels, "incumbent_cutoff": cutoff,
                "required_new_labels": self.policy.min_new_labels_for_retrain}

    def maybe_start(self, df: pd.DataFrame, as_of: str, event_id: str | None) -> str:
        """Returns idle | running | blocked | started. Never blocks on training."""
        with self._lock:
            if self.pending is None:
                return "idle"
            if self.running:
                return "running"
            trigger = dict(self.pending)
        suff = self.data_sufficiency(df, as_of)
        cur = self.registry.current()
        if not suff["sufficient"]:
            self.evidence.event("TRAIN", "BLOCKED", {
                "reason": "insufficient safe labelled data; request stays pending and resumes automatically",
                "trigger_evidence_id": trigger["trigger_evidence_id"], "label_cutoff_candidate": as_of,
                **suff}, event_id, cur.version if cur else None)
            return "blocked"
        snapshot = df[df["date"] <= as_of].copy()
        with self._lock:
            self.pending = None
            self._save()
        if self.background:
            self._thread = threading.Thread(target=self._run, args=(snapshot, as_of, event_id, trigger),
                                            name="retrain", daemon=True)
            self._thread.start()
        else:
            self._run(snapshot, as_of, event_id, trigger)
        return "started"

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # ------------------------------------------------------------------ worker
    def _run(self, df: pd.DataFrame, as_of: str, event_id: str | None, trigger: dict) -> None:
        try:
            result = run_training_cycle(df, as_of, self.registry, self.policy, self.evidence,
                                        self.tracking_uri, event_id=event_id, trigger=trigger,
                                        data_source="visible-validated-history")
            if result["outcome"] == "promoted":
                write_manifest(self.registry, self.evidence.root)
        except Exception as exc:  # noqa: BLE001 - recorded, incumbent keeps serving
            log.exception("retraining crashed")
            self.evidence.event("ERROR", "RETRAIN_CRASHED", {"error": f"{type(exc).__name__}: {exc}",
                                                              "trigger": trigger}, event_id, None)
            result = {"outcome": "failed", "reason": str(exc)}
        if result["outcome"] == "blocked":
            with self._lock:                 # keep the request so it resumes later
                self.pending = trigger
        self.last_outcome = {"at": utcnow(), "event_id": event_id, **{k: v for k, v in result.items()
                                                                      if k != "checks"}}
        self._save()
        for fn in self.on_outcome:
            try:
                fn(result)
            except Exception:  # noqa: BLE001
                log.exception("outcome hook failed")
