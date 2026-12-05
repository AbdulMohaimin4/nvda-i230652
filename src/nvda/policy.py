"""FROZEN decision policy. Rationale for every value is in DECISIONS.md.

These constants are the submitted, inspectable decision criteria. Environment overrides are
accepted in offline mode only (for experiments); in replay mode they are ignored and the
attempt is logged, so runtime configuration can never change the frozen criteria.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

POLICY_VERSION = "policy-1.0"


@dataclass(frozen=True)
class Policy:
    # ---------------- data / features ----------------
    feature_lookback: int = 21          # rows of history needed for the longest feature window (20) + 1
    min_history_rows: int = 22          # fewer valid rows than this -> INSUFFICIENT_DATA

    # ---------------- model / training ----------------
    model_C: float = 0.001              # L2 inverse regularisation; walk-forward best (evidence/model_selection.json)
    recency_half_life: float = 250      # sample weight halves every 250 sessions back (~1 trading year)
    min_train_labels: int = 250         # ~1 trading year of labelled transitions required to (re)train
    holdout_size: int = 120             # most recent labelled rows held out for the quality gate
    min_holdout: int = 60               # gate refuses to judge on fewer rows
    min_new_labels_for_retrain: int = 5 # retrain blocked until this many labels matured since incumbent cutoff
    baseline_window: int = 60           # spec baseline: UP fraction over up to 60 visible labelled transitions
    baseline_clip: float = 0.05         # clip baseline to [0.05, 0.95]

    # ---------------- quality gate ----------------
    gate_brier_tolerance_vs_baseline: float = 0.005   # candidate Brier <= baseline Brier + tol
    gate_brier_tolerance_vs_incumbent: float = 0.005  # candidate Brier <= incumbent Brier + tol (fair rows only)
    gate_min_incumbent_compare_rows: int = 20          # rows after incumbent cutoff needed for a fair comparison
    gate_max_abs_bias: float = 0.10                    # |mean(p) - mean(y)| on holdout

    # ---------------- data drift (two-sample KS) ----------------
    drift_recent_window: int = 20       # last N valid sessions
    drift_reference_window: int = 250   # sessions preceding the recent window
    drift_alpha: float = 0.001          # per-feature KS p-value; 8.7% alert rate on real history, shifts caught in ~9-13 sessions
    drift_min_features: int = 1         # number of drifting features that raises an alert

    # ---------------- performance / bias drift on matured labels ----------------
    perf_window: int = 20               # most recent matured predictions
    perf_min_labels: int = 20           # sample requirement before judging performance
    perf_brier_excess_vs_baseline: float = 0.02  # model rolling Brier worse than spec baseline by > this
    perf_bias_threshold: float = 0.25   # |mean(p - y)| above this = systematic error

    # ---------------- alerting / retraining ----------------
    retrain_cooldown_events: int = 10   # a persisting alert re-triggers retraining at most every N events

    def as_dict(self) -> dict:
        return {"policy_version": POLICY_VERSION, **asdict(self)}


FROZEN_POLICY = Policy()

_OVERRIDABLE = {
    "DRIFT_RECENT_WINDOW": ("drift_recent_window", int),
    "DRIFT_REFERENCE_WINDOW": ("drift_reference_window", int),
    "DRIFT_ALPHA": ("drift_alpha", float),
    "PERF_WINDOW": ("perf_window", int),
}


def effective_policy(data_mode: str, raw_overrides: dict) -> tuple[Policy, dict]:
    """Return (policy, report). Overrides apply only in offline mode."""
    report = {"requested": dict(raw_overrides), "applied": {}, "ignored": {}}
    if not raw_overrides:
        return FROZEN_POLICY, report
    if data_mode != "offline":
        report["ignored"] = dict(raw_overrides)
        report["reason"] = "replay mode uses frozen policy only"
        return FROZEN_POLICY, report
    changes = {}
    for env_key, raw in raw_overrides.items():
        attr, cast = _OVERRIDABLE[env_key]
        try:
            changes[attr] = cast(raw)
            report["applied"][env_key] = raw
        except ValueError:
            report["ignored"][env_key] = raw
    return replace(FROZEN_POLICY, **changes), report
