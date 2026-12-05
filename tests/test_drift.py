"""Data drift, performance/bias drift and the actionable-alert logic."""
import json
from dataclasses import replace

import numpy as np

from conftest import synthetic_frame
from nvda.data.validate import validate_snapshot
from nvda.drift import MONITORED, DriftMonitor, drift_frame, ks_drift, performance_drift
from nvda.features import bars_to_frame
from nvda.policy import FROZEN_POLICY

P = FROZEN_POLICY


def shifted(df, start, vol_mult=1.0, volume_mult=1.0):
    """Scale returns/ranges/volumes from row `start` onwards (keeps OHLC valid)."""
    out = df.copy()
    r = np.log(out["close"]).diff().fillna(0).to_numpy()
    r[start:] *= vol_mult
    close = out["close"].iloc[0] * np.exp(np.cumsum(r))
    k = close / out["close"].to_numpy()
    for c in ("open", "high", "low"):
        out[c] = out[c] * k
    span = (out["high"] - out["low"]).to_numpy()
    mid = ((out["high"] + out["low"]) / 2).to_numpy()
    span[start:] *= vol_mult
    out["close"] = close
    out["high"] = np.maximum(mid + span / 2, np.maximum(out["open"], out["close"]))
    out["low"] = np.minimum(mid - span / 2, np.minimum(out["open"], out["close"]))
    out.loc[start:, "volume"] = (out.loc[start:, "volume"] * volume_mult).astype(int)
    return out


def check(df, tt=None):
    return ks_drift(drift_frame(df), MONITORED, P.drift_recent_window, P.drift_reference_window,
                    P.drift_alpha, tt)


def test_no_drift_on_stationary_data():
    assert not check(synthetic_frame(400, seed=3))["detected"]


def test_volatility_shift_detected():
    df = shifted(synthetic_frame(400, seed=3), 380, vol_mult=4.0)
    res = check(df)
    assert res["detected"] and set(res["drifting_features"]) & {"ret_1", "range"}


def test_volume_shift_detected_on_real_history(dataset_path):
    """Real NVDA history + 15 bootstrapped sessions with 3x volume (as in drift calibration)."""
    from nvda.data.validate import read_csv_rows
    from scripts.drift_calibration import continuation

    df = bars_to_frame(validate_snapshot(read_csv_rows(dataset_path)).valid)
    ext = continuation(df, 15, seed=0, volume_mult=3.0)
    assert "volume_z20" in check(ext, tt=df["date"].iloc[-1])["drifting_features"]
    assert not check(continuation(df, 15, seed=0), tt=df["date"].iloc[-1])["drifting_features"].count("volume_z20")


def test_reference_anchored_at_training_cutoff():
    df = synthetic_frame(400, seed=3)
    res = check(df, tt=df["date"].iloc[300])
    assert res["reference_window"][1] == df["date"].iloc[300]


def test_insufficient_history_is_not_drift():
    res = check(synthetic_frame(40))
    assert res["sufficient"] is False and res["detected"] is False


def test_malformed_rows_are_quality_issue_not_drift():
    df = synthetic_frame(400, seed=3)
    rows = df.to_dict("records")
    for r in rows[-10:]:
        r["volume"] = -1            # malformed -> removed by validation
    report = validate_snapshot(rows)
    assert report.n_invalid == 10
    clean = bars_to_frame(report.valid)
    assert not check(clean)["detected"]


def matured(n, p, b, y):
    return [{"p": p, "b": b, "y": y[i % len(y)]} for i in range(n)]


def test_performance_drift_needs_minimum_labels():
    res = performance_drift(matured(10, 0.9, 0.5, [0]), P)
    assert res["sufficient"] is False and not res["detected"]


def test_systematic_bias_detected():
    res = performance_drift(matured(20, 0.6, 0.3, [0, 0, 0, 1]), P)   # model says UP, market falls
    assert res["detected"] and res["bias_flag"]


def test_model_worse_than_baseline_detected():
    res = performance_drift(matured(20, 0.75, 0.5, [0, 1]), P)
    assert res["brier_flag"] and res["brier_excess"] > P.perf_brier_excess_vs_baseline


def test_well_behaved_model_not_flagged():
    res = performance_drift(matured(20, 0.55, 0.55, [1, 0, 1, 1, 0]), P)
    assert not res["detected"]


def test_alert_rising_edge_then_cooldown(tmp_path):
    df_drift = shifted(synthetic_frame(400, seed=3), 380, vol_mult=4.0)
    df_ok = synthetic_frame(400, seed=3)
    mon = DriftMonitor(replace(P, retrain_cooldown_events=3), tmp_path / "drift.json")
    assert not mon.check(df_ok, None, [])["actionable"]
    first = mon.check(df_drift, None, [])
    assert first["actionable"] and first["reason"] == "rising_edge"
    assert not mon.check(df_drift, None, [])["actionable"]       # persisting: no new alert
    assert not mon.check(df_drift, None, [])["actionable"]
    again = mon.check(df_drift, None, [])
    assert again["actionable"] and again["reason"] == "cooldown_elapsed"
    # state survives restart
    assert DriftMonitor(P, tmp_path / "drift.json").state.alerts == 2
    summary = mon.summary(again)
    assert {"statistic", "threshold", "window"} <= set(summary) and len(json.dumps(summary)) < 64 * 1024
