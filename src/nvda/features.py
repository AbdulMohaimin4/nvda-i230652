"""Feature and label construction. Every feature at row t uses rows <= t only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from nvda.data.validate import Bar

FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_4", "ret_5",
    "mean_ret_5", "mean_ret_10", "mean_ret_20",
    "vol_5", "vol_20",
    "range", "body", "gap",
    "volume_z20", "volume_chg",
]

# Monitored for distribution drift (scale-free, comparable across price regimes).
DRIFT_FEATURES = ["ret_1", "range", "volume_z20"]


def bars_to_frame(bars: list[Bar] | dict[str, Bar]) -> pd.DataFrame:
    items = bars.values() if isinstance(bars, dict) else bars
    df = pd.DataFrame([b.as_dict() for b in items])
    if df.empty:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    return df.sort_values("date").reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return features aligned to df rows (NaN where history is insufficient)."""
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    logc = np.log(close)
    r = logc.diff()
    for k in range(1, 6):
        out[f"ret_{k}"] = r.shift(k - 1)
    for w in (5, 10, 20):
        out[f"mean_ret_{w}"] = r.rolling(w).mean()
    out["vol_5"] = r.rolling(5).std()
    out["vol_20"] = r.rolling(20).std()
    out["range"] = np.log(df["high"].astype(float) / df["low"].astype(float))
    out["body"] = np.log(close / df["open"].astype(float))
    out["gap"] = np.log(df["open"].astype(float) / close.shift(1))
    logv = np.log1p(df["volume"].astype(float))
    mu = logv.rolling(20).mean()
    sd = logv.rolling(20).std()
    out["volume_z20"] = ((logv - mu) / sd.replace(0, np.nan)).fillna(0.0).where(sd.notna())
    out["volume_chg"] = logv.diff()
    return out[FEATURES]


def build_labels(df: pd.DataFrame) -> pd.Series:
    """y_t = 1 if next valid close > close_t else 0 (ties DOWN). Last row has no label."""
    close = df["close"].astype(float)
    nxt = close.shift(-1)
    y = (nxt > close).astype(float)
    y[nxt.isna()] = np.nan
    return y


def training_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Rows with complete features and a known label. Returns X, y, row dates."""
    X = build_features(df)
    y = build_labels(df)
    mask = X.notna().all(axis=1) & y.notna()
    return X[mask].reset_index(drop=True), y[mask].astype(int).reset_index(drop=True), df.loc[mask, "date"].reset_index(drop=True)


def label_cutoff(df: pd.DataFrame, dates_used: pd.Series) -> str | None:
    """Latest observation date used in fitting, including the close that defines the last label."""
    if dates_used.empty:
        return None
    last = dates_used.iloc[-1]
    idx = df.index[df["date"] == last][0]
    return str(df.loc[idx + 1, "date"])
