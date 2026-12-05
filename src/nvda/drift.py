"""Drift and bias detection.

* Data drift: two-sample Kolmogorov-Smirnov test per monitored feature, comparing the most recent
  ``recent_window`` valid sessions with the ``reference_window`` sessions the serving model was trained
  on (ending at its training cutoff). Only validated rows are used, so malformed data is reported as a
  data-quality problem, never as drift.
* Performance / bias drift on matured labels only: the model's rolling Brier score compared with the
  spec baseline's Brier on the same events, and the mean signed error (systematic over/under-prediction).
* A *new actionable* alert (rising edge, or a persisting alert after a cooldown) requests retraining.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from nvda.policy import Policy

MONITORED = ["ret_1", "range", "volume_z20"]   # chosen by scripts/drift_calibration.py


def drift_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Per-session monitored quantities (computed only from that session and the previous close)."""
    close = df["close"].astype(float)
    logv = np.log1p(df["volume"].astype(float))
    mu, sd = logv.rolling(20).mean(), logv.rolling(20).std()
    mu60, sd60 = logv.rolling(60).mean(), logv.rolling(60).std()
    return pd.DataFrame({
        "date": df["date"].values,
        "ret_1": np.log(close).diff().values,
        "range": np.log(df["high"].astype(float) / df["low"].astype(float)).values,
        "log_volume": logv.values,
        "volume_z20": ((logv - mu) / sd.replace(0, np.nan)).values,
        "volume_z60": ((logv - mu60) / sd60.replace(0, np.nan)).values,
    })


def ks_drift(f: pd.DataFrame, features: list[str], recent: int, reference: int, alpha: float,
             ref_end: str | None, min_features: int = 1) -> dict:
    """KS test of the last ``recent`` rows of ``f`` against ``reference`` rows ending at ``ref_end``.

    If ``ref_end`` is None (or the reference would overlap the recent window) the reference is the
    ``reference`` rows immediately before the recent window.
    """
    f = f.dropna(subset=features).reset_index(drop=True)
    if len(f) < recent + 30:
        return {"detected": False, "sufficient": False, "n_rows": len(f),
                "required": recent + 30, "features": {}}
    rec = f.iloc[-recent:]
    rec_start = len(f) - recent
    if ref_end is not None:
        end = int((f["date"] <= ref_end).sum())
        end = min(end, rec_start)
    else:
        end = rec_start
    ref = f.iloc[max(0, end - reference):end]
    if len(ref) < 30:
        return {"detected": False, "sufficient": False, "n_rows": len(f), "reference_rows": len(ref),
                "required": 30, "features": {}}
    per = {}
    for c in features:
        res = ks_2samp(rec[c].to_numpy(), ref[c].to_numpy())
        per[c] = {"statistic": round(float(res.statistic), 4), "p_value": float(res.pvalue),
                  "recent_mean": float(rec[c].mean()), "reference_mean": float(ref[c].mean()),
                  "drift": bool(res.pvalue < alpha)}
    n_drift = sum(v["drift"] for v in per.values())
    return {"detected": n_drift >= min_features, "sufficient": True, "features": per,
            "drifting_features": [k for k, v in per.items() if v["drift"]],
            "max_statistic": max(v["statistic"] for v in per.values()),
            "min_p_value": min(v["p_value"] for v in per.values()),
            "alpha": alpha, "recent_window": [str(rec["date"].iloc[0]), str(rec["date"].iloc[-1])],
            "reference_window": [str(ref["date"].iloc[0]), str(ref["date"].iloc[-1])],
            "recent_rows": len(rec), "reference_rows": len(ref)}


def performance_drift(matured: list[dict], policy: Policy) -> dict:
    """``matured``: [{"p": model prob, "b": baseline prob, "y": 0/1}] oldest -> newest."""
    window = matured[-policy.perf_window:]
    n = len(window)
    if n < policy.perf_min_labels:
        return {"detected": False, "sufficient": False, "n_labels": n, "required": policy.perf_min_labels}
    p = np.array([m["p"] for m in window], float)
    b = np.array([m["b"] for m in window], float)
    y = np.array([m["y"] for m in window], float)
    model_brier, base_brier = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    bias = float(np.mean(p - y))
    excess = model_brier - base_brier
    brier_flag = excess > policy.perf_brier_excess_vs_baseline
    bias_flag = abs(bias) > policy.perf_bias_threshold
    return {"detected": bool(brier_flag or bias_flag), "sufficient": True, "n_labels": n,
            "model_brier": model_brier, "baseline_brier": base_brier, "brier_excess": excess,
            "brier_excess_threshold": policy.perf_brier_excess_vs_baseline, "mean_signed_error": bias,
            "bias_threshold": policy.perf_bias_threshold, "brier_flag": bool(brier_flag),
            "bias_flag": bool(bias_flag), "up_rate": float(y.mean())}


@dataclass
class DriftState:
    detected: bool = False
    events_since_trigger: int = 10**6
    alerts: int = 0
    last_result: dict = field(default_factory=dict)


class DriftMonitor:
    """Combines data and performance drift and decides when an alert is *new and actionable*."""

    def __init__(self, policy: Policy, state_path: Path | None = None):
        self.policy = policy
        self.state_path = Path(state_path) if state_path else None
        self._lock = threading.Lock()
        self.state = DriftState()
        if self.state_path and self.state_path.exists():
            self.state = DriftState(**json.loads(self.state_path.read_text()))

    def _save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state.__dict__, default=str))
            tmp.replace(self.state_path)

    def check(self, df: pd.DataFrame, trained_through: str | None, matured: list[dict]) -> dict:
        """Run both detectors on validated bars (date-sorted) and update alert state."""
        p = self.policy
        data = ks_drift(drift_frame(df), MONITORED, p.drift_recent_window, p.drift_reference_window,
                        p.drift_alpha, trained_through, p.drift_min_features)
        perf = performance_drift(matured, p)
        detected = bool(data["detected"] or perf["detected"])
        with self._lock:
            s = self.state
            s.events_since_trigger += 1
            rising = detected and not s.detected
            persisting_due = detected and s.detected and s.events_since_trigger >= p.retrain_cooldown_events
            actionable = bool(rising or persisting_due)
            if actionable:
                s.alerts += 1
                s.events_since_trigger = 0
            s.detected = detected
            result = {"detected": detected, "actionable": actionable,
                      "reason": "rising_edge" if rising else ("cooldown_elapsed" if persisting_due else None),
                      "data_drift": data, "performance_drift": perf,
                      "cooldown_events": p.retrain_cooldown_events, "alerts_total": s.alerts}
            s.last_result = {k: result[k] for k in ("detected", "actionable", "reason")}
            self._save()
        return result

    def summary(self, result: dict) -> dict:
        """Compact decision inputs for the central DRIFT_CHECK evidence (<64 KiB)."""
        d, pf = result["data_drift"], result["performance_drift"]
        return {
            "method": "two-sample KS per feature vs. training reference + rolling Brier/bias on matured labels",
            "statistic": d.get("max_statistic"), "min_p_value": d.get("min_p_value"),
            "threshold": {"alpha": self.policy.drift_alpha,
                          "brier_excess": self.policy.perf_brier_excess_vs_baseline,
                          "bias": self.policy.perf_bias_threshold},
            "window": {"recent": d.get("recent_window"), "reference": d.get("reference_window"),
                       "perf_labels": pf.get("n_labels")},
            "features": d.get("features"), "drifting_features": d.get("drifting_features", []),
            "data_sufficient": d.get("sufficient"), "performance": pf,
            "detected": result["detected"], "actionable": result["actionable"], "reason": result["reason"],
        }
