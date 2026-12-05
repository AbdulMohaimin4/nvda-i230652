"""Calibrate the data-drift detector on the development history.

Usage: uv run python scripts/drift_calibration.py data/nvda.csv evidence/drift_calibration.json

1. False-alarm rate: run the detector at every session of the real history (no injected change).
2. Detection delay: append synthetic continuations with injected shifts (volatility, volume level,
   return trend) and count sessions until the first alert.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from nvda.data.validate import read_csv_rows, validate_snapshot
from nvda.drift import drift_frame, ks_drift
from nvda.features import bars_to_frame

RECENT, REFERENCE = 20, 250
ALPHAS = [0.01, 0.001, 0.0001]
FEATURE_SETS = {
    "ret+range+volz60": ["ret_1", "range", "volume_z60"],
    "ret+range+logvol": ["ret_1", "range", "log_volume"],
    "ret+range+volz": ["ret_1", "range", "volume_z20"],
    "ret+range": ["ret_1", "range"],
}


def continuation(df: pd.DataFrame, n: int, seed: int, vol_mult=1.0, volume_mult=1.0, drift=0.0) -> pd.DataFrame:
    """Bootstrap n new sessions from the last year of real returns, then apply a shift."""
    rng = np.random.default_rng(seed)
    tail = df.iloc[-250:]
    r = np.log(tail["close"]).diff().dropna().to_numpy()
    rel_hi = (tail["high"] / tail[["open", "close"]].max(axis=1)).to_numpy()
    rel_lo = (tail["low"] / tail[["open", "close"]].min(axis=1)).to_numpy()
    rows, close = [], float(df["close"].iloc[-1])
    dates = pd.bdate_range(pd.Timestamp(df["date"].iloc[-1]) + pd.Timedelta(days=1), periods=n)
    for i in range(n):
        k = rng.integers(0, len(r))
        new_close = close * np.exp(r[k] * vol_mult + drift)
        o = close
        hi = max(o, new_close) * (1 + (rel_hi[k] - 1) * vol_mult)
        lo = min(o, new_close) * (1 - (1 - rel_lo[k]) * vol_mult)
        vol = int(tail["volume"].iloc[rng.integers(0, len(tail))] * volume_mult)
        rows.append({"date": dates[i].strftime("%Y-%m-%d"), "open": o, "high": hi, "low": lo,
                     "close": new_close, "volume": vol})
        close = new_close
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def alerts(df: pd.DataFrame, features: list[str], alpha: float, start: int) -> list[bool]:
    f = drift_frame(df)
    out = []
    for t in range(start, len(df)):
        res = ks_drift(f.iloc[: t + 1], features, RECENT, REFERENCE, alpha, ref_end=None)
        out.append(res["detected"])
    return out


def main(csv_path: str, out_path: str) -> None:
    df = bars_to_frame(validate_snapshot(read_csv_rows(csv_path)).valid)
    start = RECENT + REFERENCE + 21
    scenarios = {"no_shift": {}, "volatility_x2": {"vol_mult": 2.0}, "volume_x3": {"volume_mult": 3.0},
                 "trend_-1pct_per_day": {"drift": -0.01}, "trend_+1pct_per_day": {"drift": 0.01}}
    report = {"recent_window": RECENT, "reference_window": REFERENCE, "results": {}}
    for name, feats in FEATURE_SETS.items():
        for alpha in ALPHAS:
            hist = alerts(df, feats, alpha, start)
            key = f"{name}@{alpha}"
            res = {"false_alarm_rate_history": float(np.mean(hist)), "history_sessions": len(hist)}
            for sc, kw in scenarios.items():
                delays = []
                for seed in range(5):
                    ext = continuation(df, 40, seed, **kw)
                    a = alerts(ext, feats, alpha, len(df))
                    delays.append(next((i + 1 for i, x in enumerate(a) if x), None))
                res[sc] = {"first_alert_session": delays,
                           "detected_within_40": sum(d is not None for d in delays)}
            report["results"][key] = res
            print(key, "FAR=%.3f" % res["false_alarm_rate_history"],
                  {sc: res[sc]["first_alert_session"] for sc in scenarios})
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
