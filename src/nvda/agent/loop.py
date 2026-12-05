"""The self-operating agent: listen for events, decide once per event, submit, keep evidence.

Replay mode (central API polling; nothing here needs a manual command):

* every poll: GET /v1/session; the server's ``poll_seconds`` overrides POLL_SECONDS when present.
* WAITING  - fetch the warm-up snapshot once, merge it into history; the model is already loaded.
* OPEN     - for a *new* event: FETCH -> verify session/event/as_of (mismatch: discard, re-poll) ->
             archive raw bytes -> data_sha256 -> VALIDATE -> merge into history -> settle matured labels
             -> DRIFT_CHECK -> RETRAIN_REQUESTED (if actionable) -> retrain controller -> PREDICT or
             ABSTAIN -> persist envelope -> SUBMIT (retry identical bytes within the deadline).
             An event that already has a persisted envelope is never decided again: a pending one is
             re-sent byte-for-byte, an accepted one is left alone.
* CLOSED   - no new decision; a pending envelope gets one identical retry to recover its receipt.
* FINISHED - fetch the final snapshot, settle labels, stop prediction polling. The evidence outbox keeps
             delivering until the evidence cutoff.

Offline mode never builds a central client: it trains (if needed) and makes one local prediction for the
last date of DATASET_PATH, which is shown by the API but never submitted.

Agent ``state`` strings (``/agent/status``): STARTING, CONFIG_ERROR, AUTH_ERROR, OFFLINE_READY, WAITING,
PROCESSING, SUBMITTED, SUBMIT_FAILED, CLOSED, FINISHED, SESSION_MISMATCH, POLL_ERROR.
``last_action`` is the action of the latest agent event (FETCH, VALIDATE, DRIFT_CHECK, ...).
"""
from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path

import pandas as pd

from nvda.agent.client import ApiError, AuthError, MarketClient, SessionInfo
from nvda.agent.outbox import EvidenceOutbox
from nvda.agent.state import ACCEPTED, FAILED, PENDING, AgentState
from nvda.config import ConfigError, Settings
from nvda.data.canonical import data_sha256
from nvda.data.history import HistoryStore, archive_snapshot
from nvda.data.validate import validate_snapshot
from nvda.drift import DriftMonitor
from nvda.evidence import EvidenceLog
from nvda.features import bars_to_frame
from nvda.lifecycle import ModelHandle, Registry
from nvda.pipeline import run_training_cycle, write_manifest
from nvda.policy import Policy, effective_policy
from nvda.retrain import RetrainController
from nvda.train import dvc_md5_for, load_csv_frame

log = logging.getLogger(__name__)

STATES = ("STARTING", "CONFIG_ERROR", "AUTH_ERROR", "OFFLINE_READY", "WAITING", "PROCESSING", "SUBMITTED",
          "SUBMIT_FAILED", "CLOSED", "FINISHED", "SESSION_MISMATCH", "POLL_ERROR")
AUTH_RETRY_SECONDS = 30.0
REPOLL_SECONDS = 0.5


def _finite_prob(p) -> float | None:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return None
    return p if math.isfinite(p) and 0.0 <= p <= 1.0 else None


class Agent:
    def __init__(self, settings: Settings, *, client: MarketClient | None = None,
                 outbox_client: MarketClient | None = None, policy: Policy | None = None,
                 background_retrain: bool = True):
        self.settings = settings
        if policy is None:
            policy, self.policy_report = effective_policy(settings.data_mode, settings.raw_overrides)
        else:
            self.policy_report = {"requested": {}, "applied": {}, "ignored": {}}
        self.policy = policy
        root = settings.evidence_path
        root.mkdir(parents=True, exist_ok=True)
        self.session_id = settings.session_id if settings.is_replay else None
        self.evidence = EvidenceLog(root, settings.roll_no, self.session_id)
        self.evidence.listeners.append(self._on_event)
        self.state = AgentState(root / "agent.db")  # separate from the history store (state.db)
        self.history = HistoryStore(settings.state_db)
        self.registry = Registry(settings.models_path, policy)
        self.monitor = DriftMonitor(policy, root / "drift_state.json")
        self.retrain = RetrainController(self.registry, policy, self.evidence, settings.mlflow_tracking_uri,
                                         root / "retrain_state.json", background=background_retrain)
        self.retrain.on_outcome.append(self._on_retrain_outcome)

        self.status_state = "STARTING"
        self.last_action: str | None = None
        self.config_error: str | None = None
        self.last_error: str | None = None   # latest unresolved fault, shown on the setup page (no secrets)
        self.server_poll_seconds: float | None = None   # last poll_seconds announced by the server
        self.finished = False
        self._error_key: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.client: MarketClient | None = None
        self.outbox: EvidenceOutbox | None = None

        if settings.is_replay:
            try:
                self.client = client or MarketClient.from_settings(settings)
                outbox_client = outbox_client or client or MarketClient.from_settings(settings)
            except ConfigError as exc:
                self.config_error = str(exc)
                self.status_state = "CONFIG_ERROR"
                log.error("replay configuration error: %s", exc)
                self.evidence.event("ERROR", "CONFIG_ERROR", {"error": str(exc)}, None, None, central=False)
            else:
                self.outbox = EvidenceOutbox(self.state, outbox_client, self.evidence)
                self.evidence.central_hook = self.outbox.enqueue

    # ================================================================== status for the API

    def _on_event(self, record: dict) -> None:
        self.last_action = record["action"]

    def _on_retrain_outcome(self, result: dict) -> None:
        if result.get("outcome") in {"promoted", "rejected", "failed"}:
            self.state.incr(f"retrains_{result['outcome']}_total")

    def serving(self) -> ModelHandle | None:
        cur = self.registry.current()
        return cur if cur is not None else self.registry.baseline()

    def ready(self) -> bool:
        return self.config_error is None and self.serving() is not None

    def status(self) -> dict:
        cur = self.registry.current()
        return {"roll_no": self.settings.roll_no, "last_event_id": self.state.get("last_event_id"),
                "state": self.status_state, "last_action": self.last_action,
                "model_version": cur.version if cur else None,
                "drift_detected": self.state.get("drift_detected"),
                "last_receipt_id": self.state.get("last_receipt_id")}

    def latest_prediction(self) -> dict | None:
        sub = self.state.latest_submission()
        return sub["envelope"] if sub else self.state.get("offline_prediction")

    # ================================================================== lifecycle

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name="agent", daemon=True)
        self._thread.start()

    def stop(self, timeout: float | None = 10.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        if self.outbox is not None:
            self.outbox.stop()

    def close(self, timeout: float = 60.0) -> bool:
        """Stop every thread of this agent and release its databases, so another Agent can take over the same
        state (connection change from the setup page). False if something is still running after ``timeout``:
        the caller must then keep this agent, because two agents must never decide the same event."""
        deadline = time.monotonic() + timeout
        self.stop(timeout)
        self.retrain.join(max(0.0, deadline - time.monotonic()))
        busy = ((self._thread is not None and self._thread.is_alive()) or self.retrain.running
                or (self.outbox is not None and self.outbox.running))
        if busy:
            return False
        self.state.close()
        self.history.close()
        return True

    def run(self) -> None:
        """Thread body: bootstrap, then poll until FINISHED (replay) or return (offline)."""
        try:
            self.bootstrap()
        except Exception as exc:  # noqa: BLE001 - the baseline fallback can still serve
            log.exception("bootstrap failed")
            self.evidence.event("ERROR", "BOOTSTRAP_FAILED", {"error": f"{type(exc).__name__}: {exc}"})
        if self.config_error:
            return
        if not self.settings.is_replay:
            self.offline_prediction()
            return
        self.outbox.start()
        while not self._stop.is_set() and not self.finished:
            try:
                delay = self.run_once()
            except Exception as exc:  # noqa: BLE001 - keep listening whatever happens
                log.exception("poll iteration crashed")
                self._error("CRASH", {"error": f"{type(exc).__name__}: {exc}"})
                delay = self.settings.poll_seconds
            self._stop.wait(delay)

    def bootstrap(self) -> None:
        """Make sure a production model exists: train on DATASET_PATH through the gate if needed."""
        if self.registry.current() is not None:
            write_manifest(self.registry, self.settings.evidence_path)
            return
        path = self.settings.dataset_path
        if not Path(path).exists():
            self.evidence.event("ERROR", "DATASET_MISSING", {"dataset_path": str(path),
                                                             "fallback": self.registry.baseline().version})
            return
        df, report = load_csv_frame(path)
        result = run_training_cycle(df, str(df["date"].iloc[-1]), self.registry, self.policy, self.evidence,
                                    self.settings.mlflow_tracking_uri,
                                    trigger={"type": "bootstrap", "reason": "no production model at start",
                                             "invalid_dataset_rows": report.n_invalid},
                                    data_source=str(path), dvc_md5=dvc_md5_for(Path(path)))
        write_manifest(self.registry, self.settings.evidence_path)
        log.info("bootstrap training: %s", result["outcome"])

    # ================================================================== offline

    def offline_prediction(self) -> dict:
        """Local-only decision for the last CSV date (never submitted anywhere)."""
        rows_report = load_csv_frame(self.settings.dataset_path)[1] if Path(self.settings.dataset_path).exists() \
            else None
        if rows_report is not None:
            self.history.apply_snapshot(rows_report, "dataset")
        df = bars_to_frame(self.history.bars())
        if df.empty:
            self.status_state = "OFFLINE_READY"
            return {}
        as_of = str(df["date"].iloc[-1])
        bars = df.to_dict("records")
        drift = self._drift_check(df, None)
        envelope = self._decide(None, as_of, None, df, True, data_sha256(bars), drift)
        self.state.set("offline_prediction", envelope)
        self.status_state = "OFFLINE_READY"
        return envelope

    # ================================================================== replay

    def run_once(self) -> float:
        """One poll. Returns the number of seconds to wait before the next poll."""
        # the server's poll_seconds, once seen, also paces the retry after a failed poll: falling back to
        # POLL_SECONDS there let three injected 503s outlast a short event window (live compose run)
        poll = self.server_poll_seconds or self.settings.poll_seconds
        try:
            s = self.client.get_session()
        except AuthError as exc:
            self._error("AUTH", {"error": exc.describe()}, state="AUTH_ERROR")
            return AUTH_RETRY_SECONDS
        except ApiError as exc:
            self.state.incr("poll_failures_total")
            self._error("POLL", {"error": exc.describe()}, state="POLL_ERROR", record=False)
            return max(poll, exc.retry_after or 0.0)
        if s.poll_seconds:
            poll = self.server_poll_seconds = s.poll_seconds
        self.outbox.set_deadline(s.evidence_deadline_utc)
        if s.session_id != self.session_id:
            self._error("SESSION_MISMATCH", {"expected": self.session_id, "server": s.session_id},
                        state="SESSION_MISMATCH")
            return poll
        self._error_key = None
        self.last_error = None

        self._recover_pending(exclude=s.event_id if s.phase == "OPEN" else None)
        if s.phase == "WAITING":
            self.status_state = "WAITING"
            self._warmup()
        elif s.phase == "OPEN" and s.event_id:
            return self._handle_open(s, poll)
        elif s.phase == "CLOSED":
            self.status_state = "CLOSED"
        elif s.phase == "FINISHED":
            self._finish(s)
        return poll

    # ------------------------------------------------------------------ phases

    def _warmup(self) -> None:
        key = f"warmup_done:{self.session_id}"
        if self.state.get(key):
            return
        try:
            snap = self.client.get_bars(self.settings.bars_limit)
        except ApiError as exc:
            self._error("WARMUP_FETCH", {"error": exc.describe()}, record=False)
            return
        path = archive_snapshot(self.settings.evidence_path, self.session_id, None, snap.raw_bytes)
        report = validate_snapshot(snap.bars)
        merge = self.history.apply_snapshot(report, f"{self.session_id}/warmup")
        self.evidence.event("FETCH", "WARMUP", {"rows": len(snap.bars), "archive": self._rel(path),
                                                "data_sha256": data_sha256(snap.bars)})
        self.evidence.event("VALIDATE", "FAILED" if report.n_invalid else "PASS",
                            {**report.summary(), "merge": merge, "snapshot": "warmup"})
        if report.n_invalid:
            self.state.incr("validation_failures_total")
        self.state.set(key, True)

    def _handle_open(self, s: SessionInfo, poll: float) -> float:
        sub = self.state.get_submission(self.session_id, s.event_id)
        if sub is None:
            return self._process_event(s, poll)
        if sub["status"] == PENDING:
            self._send(s.event_id, sub["envelope"], s.deadline_utc, None)
        else:
            self.status_state = "SUBMITTED" if sub["status"] == ACCEPTED else "SUBMIT_FAILED"
        return poll

    def _finish(self, s: SessionInfo) -> None:
        try:
            snap = self.client.get_bars(self.settings.bars_limit)
        except ApiError as exc:
            self._error("FINAL_FETCH", {"error": exc.describe()}, record=False)
            return  # try again on the next poll
        path = archive_snapshot(self.settings.evidence_path, self.session_id, "final", snap.raw_bytes)
        report = validate_snapshot(snap.bars)
        merge = self.history.apply_snapshot(report, f"{self.session_id}/final")
        settled = self._settle_labels()
        self.evidence.event("FETCH", "FINAL", {"rows": len(snap.bars), "as_of": snap.as_of,
                                               "archive": self._rel(path), "merge": merge,
                                               "labels_settled": settled,
                                               "evidence_deadline_utc": s.raw.get("evidence_deadline_utc")})
        self.status_state = "FINISHED"
        self.finished = True

    def _recover_pending(self, exclude: str | None) -> None:
        """Envelopes of earlier events still without a receipt: one identical retry each."""
        for sub in self.state.pending_submissions(self.session_id):
            if sub["event_id"] != exclude:
                self._send(sub["event_id"], sub["envelope"], None, None)

    # ------------------------------------------------------------------ one event

    def _process_event(self, s: SessionInfo, poll: float) -> float:
        started = time.perf_counter()
        event, as_of = s.event_id, s.as_of
        self.status_state = "PROCESSING"
        try:
            snap = self.client.get_bars(self.settings.bars_limit)
        except ApiError as exc:
            self._error("FETCH", {"error": exc.describe()}, record=False)
            return min(poll, 1.0)
        if (snap.session_id, snap.event_id, snap.as_of) != (s.session_id, event, as_of):
            kept = archive_snapshot(self.settings.evidence_path, self.session_id, f"{event}-discarded",
                                    snap.raw_bytes)  # preserved for audit, never used for a decision
            self.evidence.event("FETCH", "MISMATCH_DISCARDED", {
                "session": [s.session_id, event, as_of], "bars": [snap.session_id, snap.event_id, snap.as_of],
                "archive": self._rel(kept), "action": "discarded the snapshot and re-polled"},
                event, self._version())
            self.state.incr("fetch_mismatches_total")
            return REPOLL_SECONDS

        path = archive_snapshot(self.settings.evidence_path, self.session_id, event, snap.raw_bytes)
        dhash = data_sha256(snap.bars)
        self.evidence.event("FETCH", "OK", {"rows": len(snap.bars), "as_of": as_of, "data_sha256": dhash,
                                            "archive": self._rel(path), "limit": self.settings.bars_limit},
                            event, self._version())
        report = validate_snapshot(snap.bars)
        merge = self.history.apply_snapshot(report, f"{self.session_id}/{event}")
        as_of_valid = as_of in report.valid
        self.evidence.event("VALIDATE", "FAILED" if report.n_invalid else "PASS",
                            {**report.summary(), "merge": merge, "as_of_bar_valid": as_of_valid},
                            event, self._version())
        if report.n_invalid:
            self.state.incr("validation_failures_total")

        df = bars_to_frame(self.history.bars(until=as_of))
        self._settle_labels()
        drift = self._drift_check(df, event)
        if not df.empty:
            self.retrain.maybe_start(df, str(df["date"].iloc[-1]), event)

        envelope = self._decide(event, as_of, s.next_session, df, as_of_valid, dhash, drift)
        self.state.save_submission(self.session_id, event, envelope,
                                   s.deadline_utc.isoformat() if s.deadline_utc else None)
        self.state.set("last_event_id", event)
        self._send(event, self.state.get_submission(self.session_id, event)["envelope"], s.deadline_utc,
                   started)
        return poll

    def _drift_check(self, df: pd.DataFrame, event: str | None) -> dict:
        prod = self.registry.current()
        matured = self.state.matured(prod.version) if prod else []
        result = self.monitor.check(df, prod.trained_through if prod else None, matured)
        summary = self.monitor.summary(result)
        eid = self.evidence.event("DRIFT_CHECK", "DETECTED" if result["detected"] else "NOT_DETECTED",
                                  summary, event, self._version())
        self.state.set("drift_detected", bool(result["detected"]))
        perf = summary["performance"]
        self.state.set("last_drift", {"statistic": summary["statistic"], "min_p_value": summary["min_p_value"],
                                      "drifting_features": summary["drifting_features"],
                                      "model_brier": perf.get("model_brier"),
                                      "baseline_brier": perf.get("baseline_brier"),
                                      "mean_signed_error": perf.get("mean_signed_error"),
                                      "perf_labels": perf.get("n_labels")})
        if result["actionable"]:
            self.state.incr("drift_alerts_total")
            self.retrain.request(eid, summary, event, self._version())
        return result

    def _decide(self, event: str | None, as_of: str, target_date: str | None, df: pd.DataFrame,
                as_of_valid: bool, dhash: str | None, drift: dict) -> dict:
        prod = self.registry.current()
        if prod is not None and prod.trained_through and prod.trained_through > as_of:
            prod = None  # a model fitted on observations after as_of must never be served or cited
        try:
            base = self.registry.baseline()
        except Exception:  # noqa: BLE001
            log.exception("baseline predictor unavailable")
            base = None

        def safe_predict(handle):
            if handle is None or df.empty:
                return None
            try:
                return _finite_prob(handle.predict_latest(df))
            except Exception:  # noqa: BLE001
                log.exception("prediction failed for %s", handle.version)
                return None

        valid_input = as_of_valid and dhash is not None and not df.empty and str(df["date"].iloc[-1]) == as_of
        p_model = safe_predict(prod) if valid_input else None
        p_base = safe_predict(base) if valid_input else None
        perf_bad = bool(drift["performance_drift"].get("detected"))

        served, p, reason, why = None, None, "OK", None
        if not valid_input:
            reason, why = "INVALID_DATA", "the as_of bar is missing or invalid, or the snapshot cannot be hashed"
        elif len(df) < self.policy.min_history_rows:
            reason, why = "INSUFFICIENT_DATA", f"{len(df)} valid rows < {self.policy.min_history_rows}"
        elif p_model is not None and not perf_bad:
            served, p = prod, p_model
        elif p_base is not None:
            served, p = base, p_base
            why = ("production model underperforms the baseline on matured labels" if perf_bad and p_model
                   is not None else "no usable production model; baseline fallback")
        elif prod is None and base is None:
            reason, why = "MODEL_UNAVAILABLE", "neither a production model nor the baseline could be loaded"
        else:
            reason, why = "INSUFFICIENT_DATA", "not enough history to compute features"

        meta = served or prod
        if served is not None:
            p = round(p, 6)
            envelope_model = {"model_version": served.version, "model_sha256": served.sha256,
                              "trained_through": served.trained_through or as_of}
        else:
            envelope_model = {"model_version": meta.version if meta else None,
                              "model_sha256": meta.sha256 if meta else None,
                              "trained_through": meta.trained_through if meta else None}
        envelope = {
            "schema_version": "1.0", "roll_no": self.settings.roll_no, "session_id": self.session_id,
            "event_id": event, "symbol": "NVDA", "as_of": as_of, "target_date": target_date,
            "status": "PREDICTED" if served is not None else "ABSTAINED",
            "direction": None if served is None else ("UP" if p > 0.5 else "DOWN"),
            "probability_up": p if served is not None else None,
            **envelope_model,
            "data_sha256": dhash,  # null only when hashing failed, which always means INVALID_DATA
            "drift_detected": bool(drift["detected"]),
            "reason_code": reason,
        }
        if served is not None:
            self.evidence.event("PREDICT", "PREDICTED", {
                "probability_up": p, "direction": envelope["direction"], "served_version": served.version,
                "production_probability": p_model, "baseline_probability": p_base, "fallback_reason": why,
                "performance_drift": perf_bad}, event, served.version)
        else:
            self.evidence.event("ABSTAIN", reason, {"reason_code": reason, "why": why,
                                                    "rows": len(df), "as_of_bar_valid": as_of_valid},
                                event, meta.version if meta else None)
        if event is not None and served is not None:
            self.state.record_label(self.session_id, event, as_of, target_date,
                                    prod.version if prod else None, p_model, p, p_base, served.version)
        return envelope

    def _send(self, event: str, envelope: dict, deadline, started: float | None) -> None:
        def on_attempt(a):
            n = self.state.next_attempt_no(self.session_id, event)
            self.evidence.predictions.write({
                "timestamp_utc": a.timestamp_utc, "roll_no": self.settings.roll_no,
                "session_id": self.session_id, "event_id": event, "attempt_no": n, "payload": envelope,
                "http_status": a.http_status, "receipt": a.receipt, "error": a.error})

        out = self.client.post_prediction(envelope, deadline, on_attempt)
        latency = None if started is None else time.perf_counter() - started
        version = envelope.get("model_version")
        if out.accepted:
            self.state.finish_submission(self.session_id, event, ACCEPTED, out.http_status, out.receipt, None,
                                         latency)
            self.state.set("last_receipt_id", out.receipt["receipt_id"])
            self.status_state = "SUBMITTED"
            self.evidence.event("SUBMIT", "ACCEPTED", {
                "receipt_id": out.receipt["receipt_id"], "http_status": out.http_status,
                "identical_retry": out.replayed, "attempts": len(out.attempts), "status": envelope["status"],
                "latency_seconds": latency}, event, version)
            return
        self.state.incr("submission_failures_total")
        final = out.error is not None and not out.error.retryable
        self.state.finish_submission(self.session_id, event, FAILED if final else PENDING, out.http_status,
                                     None, out.error.describe() if out.error else None, latency)
        self.status_state = "SUBMIT_FAILED"
        self.evidence.event("SUBMIT", "REJECTED" if final else "RETRY_PENDING", {
            "http_status": out.http_status, "error": out.error.describe() if out.error else None,
            "attempts": len(out.attempts), "will_retry": not final}, event, version)
        if isinstance(out.error, AuthError):
            self.status_state = "AUTH_ERROR"

    # ------------------------------------------------------------------ helpers

    def _settle_labels(self) -> int:
        n = 0
        for lab in self.state.unsettled_labels():
            a, t = self.history.get(lab["as_of"]), self.history.get(lab["target_date"])
            if a is not None and t is not None:
                self.state.settle_label(lab["session_id"], lab["event_id"], int(t.close > a.close))
                n += 1
        return n

    def _version(self) -> str | None:
        cur = self.registry.current()
        return cur.version if cur else None

    def _rel(self, path: Path) -> str:
        try:
            return str(Path(path).relative_to(self.settings.evidence_path))
        except ValueError:
            return str(path)

    def _error(self, key: str, details: dict, state: str | None = None, record: bool = True) -> None:
        """Log an error once per distinct condition (no evidence flood while a fault persists)."""
        if state:
            self.status_state = state
        self.last_error = f"{key}: {details.get('error') or details}"
        if self._error_key == key:
            return
        self._error_key = key
        log.warning("%s: %s", key, details)
        if record:
            self.evidence.event("ERROR", key, details, None, self._version(),
                                central=key not in {"AUTH", "SESSION_MISMATCH"})
