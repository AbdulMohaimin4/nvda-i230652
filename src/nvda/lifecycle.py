"""Training, quality gate, model registry, promotion and fallback."""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nvda.data.canonical import file_sha256
from nvda.evaluate import all_metrics, baseline_probs, brier, clean, finite_probs
from nvda.features import FEATURES, label_cutoff, training_matrix
from nvda.model import BaselineModel, DirectionModel
from nvda.policy import POLICY_VERSION, Policy

log = logging.getLogger(__name__)

BASELINE_VERSION = "nvda-baseline-v1"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------------
@dataclass
class TrainResult:
    status: str                              # TRAINED | BLOCKED | FAILED
    reason: str = ""
    model: DirectionModel | None = None
    metrics: dict = field(default_factory=dict)
    cv: dict = field(default_factory=dict)
    trained_through: str | None = None
    n_labels: int = 0
    holdout_dates: list[str] = field(default_factory=list)
    holdout_y: np.ndarray | None = None
    holdout_p: np.ndarray | None = None
    holdout_baseline: np.ndarray | None = None
    holdout_X: pd.DataFrame | None = None


def walk_forward(X: pd.DataFrame, y: pd.Series, C: float, half_life: float | None, min_train: int,
                 test_size: int = 60) -> dict:
    """Expanding-window walk-forward evaluation with a 1-row purge between train and test."""
    ys, ps, bs = [], [], []
    base_all = baseline_probs(y.to_numpy())
    start = min_train
    folds = 0
    while start + test_size <= len(y):
        train_end = start - 1                      # purge one row
        m = DirectionModel(C, half_life).fit(X.iloc[:train_end], y.iloc[:train_end])
        sl = slice(start, start + test_size)
        ps.append(m.predict_proba_rows(X.iloc[sl]))
        ys.append(y.iloc[sl].to_numpy())
        bs.append(base_all[sl])
        start += test_size
        folds += 1
    if not folds:
        return {"folds": 0}
    yy, pp, bb = np.concatenate(ys), np.concatenate(ps), np.concatenate(bs)
    return clean({"folds": folds, **all_metrics(yy, pp, "cv_model_"), **all_metrics(yy, bb, "cv_baseline_")})


def train_candidate(df: pd.DataFrame, policy: Policy, as_of: str | None = None) -> TrainResult:
    """Fit a candidate on validated, date-sorted bars visible at ``as_of``."""
    try:
        if as_of is not None:
            df = df[df["date"] <= as_of].reset_index(drop=True)
        X, y, dates = training_matrix(df)
        if len(y) < policy.min_train_labels + policy.min_holdout:
            return TrainResult("BLOCKED", f"insufficient labelled rows: {len(y)} < "
                               f"{policy.min_train_labels + policy.min_holdout}", n_labels=len(y))
        h = min(policy.holdout_size, len(y) - policy.min_train_labels)
        split = len(y) - h
        cv = walk_forward(X.iloc[:split], y.iloc[:split], policy.model_C, policy.recency_half_life,
                          policy.min_train_labels)
        eval_model = DirectionModel(policy.model_C, policy.recency_half_life).fit(X.iloc[:split - 1], y.iloc[:split - 1])
        p_hold = eval_model.predict_proba_rows(X.iloc[split:])
        y_hold = y.iloc[split:].to_numpy()
        b_hold = baseline_probs(y.to_numpy(), policy.baseline_window, policy.baseline_clip)[split:]
        final = DirectionModel(policy.model_C, policy.recency_half_life).fit(X, y)
        metrics = clean({**all_metrics(y_hold, p_hold, "holdout_model_"),
                         **all_metrics(y_hold, b_hold, "holdout_baseline_")})
        return TrainResult(
            "TRAINED", model=final, metrics=metrics, cv=cv,
            trained_through=label_cutoff(df, dates), n_labels=len(y),
            holdout_dates=dates.iloc[split:].tolist(), holdout_y=y_hold, holdout_p=p_hold,
            holdout_baseline=b_hold, holdout_X=X.iloc[split:].reset_index(drop=True),
        )
    except Exception as exc:  # noqa: BLE001 - every failure must be recorded, not crash the agent
        log.exception("training failed")
        return TrainResult("FAILED", f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------------------------
# quality gate
# --------------------------------------------------------------------------------------------
def quality_gate(cand: TrainResult, policy: Policy, incumbent: "ModelHandle | None",
                 as_of: str | None, reload_check: bool) -> tuple[bool, dict]:
    checks: dict[str, dict] = {}
    n = 0 if cand.holdout_y is None else len(cand.holdout_y)
    checks["min_holdout"] = {"value": n, "threshold": policy.min_holdout, "pass": n >= policy.min_holdout}
    checks["finite_probabilities"] = {"pass": cand.holdout_p is not None and finite_probs(cand.holdout_p)}
    m_b = cand.metrics.get("holdout_model_brier")
    b_b = cand.metrics.get("holdout_baseline_brier")
    ok = m_b is not None and b_b is not None and m_b <= b_b + policy.gate_brier_tolerance_vs_baseline
    checks["brier_vs_baseline"] = {"candidate": m_b, "baseline": b_b,
                                   "tolerance": policy.gate_brier_tolerance_vs_baseline, "pass": bool(ok)}
    bias = None if cand.holdout_p is None else float(np.mean(cand.holdout_p) - np.mean(cand.holdout_y))
    checks["calibration_bias"] = {"value": bias, "threshold": policy.gate_max_abs_bias,
                                  "pass": bias is not None and abs(bias) <= policy.gate_max_abs_bias}
    checks["cutoff_not_after_as_of"] = {"trained_through": cand.trained_through, "as_of": as_of,
                                        "pass": as_of is None or (cand.trained_through or "") <= as_of}
    checks["artifact_reload_identical"] = {"pass": bool(reload_check)}

    # Incumbent comparison only on holdout rows the incumbent never saw (fairness).
    comp = {"pass": True, "applicable": False}
    if incumbent is not None and incumbent.kind == "logreg" and cand.holdout_X is not None:
        mask = np.array([d >= (incumbent.trained_through or "") for d in cand.holdout_dates])
        comp["rows"] = int(mask.sum())
        comp["min_rows"] = policy.gate_min_incumbent_compare_rows
        if mask.sum() >= policy.gate_min_incumbent_compare_rows:
            inc_p = incumbent.model.predict_proba_rows(cand.holdout_X[mask])
            cb, ib = brier(cand.holdout_y[mask], cand.holdout_p[mask]), brier(cand.holdout_y[mask], inc_p)
            comp.update({"applicable": True, "candidate": cb, "incumbent": ib,
                         "tolerance": policy.gate_brier_tolerance_vs_incumbent,
                         "pass": bool(cb <= ib + policy.gate_brier_tolerance_vs_incumbent)})
        else:
            comp["note"] = "incumbent trained on (part of) holdout; comparison not fair, skipped"
    checks["brier_vs_incumbent"] = comp
    passed = all(c["pass"] for c in checks.values())
    return passed, checks


# --------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------
@dataclass
class ModelHandle:
    version: str
    kind: str
    path: str
    sha256: str
    trained_through: str | None
    model: object
    meta: dict

    def predict_latest(self, df: pd.DataFrame) -> float | None:
        return self.model.predict_latest(df)


class Registry:
    """File-based model store with an atomically swapped production pointer."""

    def __init__(self, root: Path, policy: Policy):
        self.root = Path(root)
        self.policy = policy
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "versions").mkdir(exist_ok=True)
        (self.root / "candidates").mkdir(exist_ok=True)
        self._lock = threading.RLock()
        self._current: ModelHandle | None = None
        self._baseline: ModelHandle | None = None

    # ----- paths
    @property
    def pointer(self) -> Path:
        return self.root / "production.json"

    @property
    def lifecycle_log(self) -> Path:
        return self.root / "lifecycle.jsonl"

    def _append_lifecycle(self, record: dict) -> None:
        with open(self.lifecycle_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    # ----- baseline fallback
    def baseline(self) -> ModelHandle:
        with self._lock:
            if self._baseline is None:
                d = self.root / "baseline"
                d.mkdir(exist_ok=True)
                path = d / "model.joblib"
                if not path.exists():
                    joblib.dump(BaselineModel(self.policy.baseline_window, self.policy.baseline_clip), path)
                self._baseline = ModelHandle(BASELINE_VERSION, "baseline", str(path), file_sha256(path),
                                             None, joblib.load(path), {"kind": "baseline"})
            return self._baseline

    # ----- production
    def load_production(self) -> ModelHandle | None:
        """(Re)load the production model if the pointer changed. Hash-verified."""
        with self._lock:
            if not self.pointer.exists():
                self._current = None
                return None
            meta = json.loads(self.pointer.read_text())
            if self._current is not None and (self._current.version, self._current.sha256) == \
                    (meta["version"], meta["sha256"]):  # identical bytes can be promoted under a new version
                return self._current
            path = Path(meta["path"])
            if not path.exists() or file_sha256(path) != meta["sha256"]:
                log.error("production artifact missing or hash mismatch: %s", path)
                self._current = None
                return None
            self._current = ModelHandle(meta["version"], meta["kind"], str(path), meta["sha256"],
                                        meta.get("trained_through"), joblib.load(path), meta)
            return self._current

    def current(self) -> ModelHandle | None:
        """Production model. Re-reads the small pointer file every time, so a model promoted by another
        process (``make train`` next to the running agent) is served from the next call on; the artifact
        is only re-hashed and loaded when the pointer's sha256 changed."""
        return self.load_production()

    def next_version(self) -> str:
        existing = [p.name for p in (self.root / "versions").iterdir() if p.name.startswith("nvda-v")]
        nums = [int(n.split("-v")[1]) for n in existing if n.split("-v")[1].isdigit()]
        return f"nvda-v{max(nums, default=0) + 1}"

    def save_candidate(self, cand: TrainResult, extra_meta: dict) -> tuple[Path, str, bool]:
        """Write the candidate artifact; return (path, sha256, reload_identical)."""
        cid = f"cand-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}"
        d = self.root / "candidates" / cid
        d.mkdir(parents=True)
        path = d / "model.joblib"
        joblib.dump(cand.model, path)
        sha = file_sha256(path)
        reloaded = joblib.load(path)
        same = cand.holdout_X is not None and np.allclose(
            reloaded.predict_proba_rows(cand.holdout_X), cand.model.predict_proba_rows(cand.holdout_X))
        meta = {"candidate_id": cid, "sha256": sha, "trained_through": cand.trained_through,
                "metrics": cand.metrics, "cv": cand.cv, "features": FEATURES, "C": cand.model.C,
                "half_life": cand.model.half_life, "policy_version": POLICY_VERSION, **extra_meta}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
        return path, sha, bool(same)

    def promote(self, cand_path: Path, sha: str, cand: TrainResult, extra_meta: dict) -> ModelHandle:
        with self._lock:
            old = self.current()
            version = self.next_version()
            vdir = self.root / "versions" / version
            vdir.mkdir(parents=True)
            dst = vdir / "model.joblib"
            shutil.copy2(cand_path, dst)
            if file_sha256(dst) != sha:
                raise RuntimeError("artifact hash changed during promotion")
            meta = {"version": version, "kind": "logreg", "path": str(dst), "sha256": sha,
                    "trained_through": cand.trained_through, "metrics": cand.metrics, "cv": cand.cv,
                    "promoted_at": utcnow(), "previous_version": old.version if old else None,
                    "previous_sha256": old.sha256 if old else None, "policy_version": POLICY_VERSION,
                    "features": FEATURES, "C": cand.model.C, "half_life": cand.model.half_life, **extra_meta}
            (vdir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
            tmp = self.pointer.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
            os.replace(tmp, self.pointer)            # atomic swap
            self._current = None
            new = self.load_production()
            if new is None or new.sha256 != sha:
                raise RuntimeError("promoted model failed to load")
            self._append_lifecycle({"ts": utcnow(), "action": "PROMOTE", "version": version, "sha256": sha,
                                    "previous_version": meta["previous_version"]})
            return new

    def rollback(self) -> ModelHandle | None:
        """Point production back at the previous version (manual/emergency fallback)."""
        with self._lock:
            cur = self.current()
            if cur is None or not cur.meta.get("previous_version"):
                return None
            prev_meta = json.loads((self.root / "versions" / cur.meta["previous_version"] / "meta.json").read_text())
            tmp = self.pointer.with_suffix(".tmp")
            tmp.write_text(json.dumps(prev_meta, indent=2, sort_keys=True))
            os.replace(tmp, self.pointer)
            self._current = None
            self._append_lifecycle({"ts": utcnow(), "action": "ROLLBACK", "from": cur.version,
                                    "to": prev_meta["version"]})
            return self.load_production()

    def record_rejection(self, cand_sha: str | None, reason: dict) -> None:
        self._append_lifecycle({"ts": utcnow(), "action": "REJECT", "candidate_sha256": cand_sha, **reason})
