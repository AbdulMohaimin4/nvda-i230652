"""Metrics and the spec's causal baseline."""
from __future__ import annotations

import math

import numpy as np


def baseline_probs(y: np.ndarray, window: int = 60, clip: float = 0.05) -> np.ndarray:
    """Causal baseline for row i: UP fraction of labels y[i-window:i] (labels visible at row i).

    The label of row i-1 becomes known at row i's close, so y[:i] is exactly what is visible.
    With no visible labels the baseline is 0.5.
    """
    y = np.asarray(y, dtype=float)
    out = np.empty(len(y))
    for i in range(len(y)):
        past = y[max(0, i - window):i]
        out[i] = 0.5 if len(past) == 0 else float(np.clip(past.mean(), clip, 1 - clip))
    return out


def baseline_prob_next(y_visible: np.ndarray, window: int = 60, clip: float = 0.05) -> float:
    y_visible = np.asarray(y_visible, dtype=float)[-window:]
    if len(y_visible) == 0:
        return 0.5
    return float(np.clip(y_visible.mean(), clip, 1 - clip))


def brier(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean((p - y) ** 2)) if len(y) else float("nan")


def log_loss(y, p, eps: float = 1e-12) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if len(y) else float("nan")


def accuracy(y, p) -> float:
    y, p = np.asarray(y, int), np.asarray(p, float)
    return float(np.mean((p > 0.5).astype(int) == y)) if len(y) else float("nan")


def balanced_accuracy(y, p) -> float | None:
    y, pred = np.asarray(y, int), (np.asarray(p, float) > 0.5).astype(int)
    if len(set(y.tolist())) < 2:
        return None
    tpr = np.mean(pred[y == 1] == 1)
    tnr = np.mean(pred[y == 0] == 0)
    return float((tpr + tnr) / 2)


def all_metrics(y, p, prefix: str = "") -> dict:
    out = {
        "brier": brier(y, p),
        "log_loss": log_loss(y, p),
        "accuracy": accuracy(y, p),
        "balanced_accuracy": balanced_accuracy(y, p),
        "n": int(len(y)),
        "mean_p": float(np.mean(p)) if len(y) else float("nan"),
        "up_rate": float(np.mean(y)) if len(y) else float("nan"),
    }
    return {f"{prefix}{k}": v for k, v in out.items()}


def finite_probs(p) -> bool:
    p = np.asarray(p, float)
    return bool(len(p) and np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1)))


def clean(d: dict) -> dict:
    """Replace NaN/None with None so dicts are JSON safe."""
    return {k: (None if v is None or (isinstance(v, float) and math.isnan(v)) else v) for k, v in d.items()}
