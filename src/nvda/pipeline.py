"""One training cycle: TRAIN -> QUALITY_CHECK -> PROMOTE | REJECT, with full provenance.

Shared by the `make train` command and the agent's automatic retraining.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from nvda.data.canonical import data_sha256
from nvda.evidence import EvidenceLog, utcnow
from nvda.lifecycle import Registry, quality_gate, train_candidate
from nvda.policy import POLICY_VERSION, Policy
from nvda.tracking import log_training_run

log = logging.getLogger(__name__)


def frame_data_hash(df: pd.DataFrame) -> str | None:
    """Canonical hash of the validated bars used for training (same recipe as the contract)."""
    return data_sha256(df[["date", "open", "high", "low", "close", "volume"]].to_dict("records"))


def write_manifest(registry: Registry, evidence_root: Path, extra: dict | None = None) -> dict | None:
    cur = registry.current()
    if cur is None:
        return None
    m = cur.meta
    manifest = {
        "generated_at": utcnow(),
        "model_version": cur.version,
        "model_path": cur.path,
        "model_sha256": cur.sha256,
        "model_family": "recency-weighted L2 logistic regression",
        "trained_through": cur.trained_through,
        "data_sha256": m.get("data_sha256"),
        "data_source": m.get("data_source"),
        "dvc_md5": m.get("dvc_md5"),
        "dvc_rev": m.get("dvc_rev"),
        "mlflow_run_id": m.get("mlflow_run_id"),
        "validation_metrics": m.get("metrics"),
        "walk_forward_metrics": m.get("cv"),
        "previous_version": m.get("previous_version"),
        "promoted_at": m.get("promoted_at"),
        "policy_version": m.get("policy_version"),
        **(extra or {}),
    }
    for root in {Path(evidence_root), registry.root}:
        root.mkdir(parents=True, exist_ok=True)
        (root / "model_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def run_training_cycle(df: pd.DataFrame, as_of: str | None, registry: Registry, policy: Policy,
                       evidence: EvidenceLog, tracking_uri: str, *, event_id: str | None = None,
                       trigger: dict | None = None, data_source: str = "", dvc_md5: str | None = None,
                       dvc_rev: str | None = None) -> dict:
    """Train a candidate and promote it only if it passes the frozen quality gate.

    Returns {"outcome": "promoted"|"rejected"|"failed"|"blocked", ...}.
    """
    trigger = trigger or {"type": "manual"}
    incumbent = registry.current()
    inc_version = incumbent.version if incumbent else None
    dhash = frame_data_hash(df[df["date"] <= as_of] if as_of else df)

    cand = train_candidate(df, policy, as_of)
    if cand.status == "BLOCKED":
        evidence.event("TRAIN", "BLOCKED", {"reason": cand.reason, "trigger": trigger, "data_sha256": dhash,
                                            "min_required": policy.min_train_labels + policy.min_holdout},
                       event_id, inc_version)
        return {"outcome": "blocked", "reason": cand.reason}
    if cand.status == "FAILED":
        evidence.event("TRAIN", "FAILED", {"reason": cand.reason, "trigger": trigger, "data_sha256": dhash},
                       event_id, inc_version)
        return {"outcome": "failed", "reason": cand.reason}

    meta = {"data_sha256": dhash, "data_source": data_source, "dvc_md5": dvc_md5, "dvc_rev": dvc_rev,
            "trigger": trigger, "as_of": as_of, "n_labels": cand.n_labels}
    cand_path, cand_sha, reload_ok = registry.save_candidate(cand, meta)

    run_id, mlflow_error = log_training_run(
        tracking_uri, run_name=f"train-{cand.trained_through}",
        params={"model_family": "logreg_recency_weighted", "C": policy.model_C,
                "half_life": policy.recency_half_life, "holdout_size": policy.holdout_size,
                "features": ",".join(cand.model.features), "policy_version": POLICY_VERSION,
                "trigger": trigger.get("type")},
        metrics={**cand.metrics, **{k: v for k, v in cand.cv.items() if isinstance(v, (int, float))},
                 "n_labels": cand.n_labels},
        tags={"data_sha256": dhash, "dvc_md5": dvc_md5 or "", "dvc_rev": dvc_rev or "",
              "data_source": data_source, "trained_through": cand.trained_through,
              "model_sha256": cand_sha, "incumbent_version": inc_version or "none",
              "event_id": event_id or ""},
        artifact_path=cand_path,
        extra_json={"metrics": cand.metrics, "cv": cand.cv, "trigger": trigger, "data_sha256": dhash})
    meta["mlflow_run_id"] = run_id

    evidence.event("TRAIN", "SUCCEEDED", {
        "trigger": trigger, "data_sha256": dhash, "dvc_md5": dvc_md5, "label_cutoff": cand.trained_through,
        "n_labels": cand.n_labels, "candidate_sha256": cand_sha, "mlflow_run_id": run_id,
        "mlflow_error": mlflow_error, "holdout_metrics": cand.metrics}, event_id, inc_version)

    passed, checks = quality_gate(cand, policy, incumbent, as_of, reload_ok)
    evidence.event("QUALITY_CHECK", "PASS" if passed else "FAIL", {
        "candidate_sha256": cand_sha, "incumbent_version": inc_version, "checks": checks,
        "policy_version": POLICY_VERSION}, event_id, inc_version)

    if not passed:
        failed = [k for k, v in checks.items() if not v["pass"]]
        registry.record_rejection(cand_sha, {"failed_checks": failed, "mlflow_run_id": run_id})
        evidence.event("REJECT", "REJECTED", {
            "candidate_sha256": cand_sha, "failed_checks": failed, "serving_version": inc_version,
            "serving_sha256": incumbent.sha256 if incumbent else None, "mlflow_run_id": run_id},
            event_id, inc_version)
        _tag_run(tracking_uri, run_id, "REJECTED")
        return {"outcome": "rejected", "failed_checks": failed, "checks": checks, "mlflow_run_id": run_id}

    new = registry.promote(cand_path, cand_sha, cand, meta)
    serving = registry.current()
    evidence.event("PROMOTE", "PROMOTED", {
        "old_version": inc_version, "old_sha256": incumbent.sha256 if incumbent else None,
        "new_version": new.version, "new_sha256": new.sha256,
        "serving_version_after_reload": serving.version if serving else None,
        "serving_sha256_after_reload": serving.sha256 if serving else None,
        "mlflow_run_id": run_id, "trained_through": new.trained_through}, event_id, new.version)
    _tag_run(tracking_uri, run_id, "PROMOTED", new.version)
    return {"outcome": "promoted", "version": new.version, "sha256": new.sha256, "checks": checks,
            "mlflow_run_id": run_id}


def _tag_run(tracking_uri: str, run_id: str | None, decision: str, version: str | None = None) -> None:
    if not run_id:
        return
    try:
        import mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.MlflowClient()
        client.set_tag(run_id, "promotion_decision", decision)
        if version:
            client.set_tag(run_id, "deployed_model_version", version)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not tag MLflow run: %s", exc)
