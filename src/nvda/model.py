"""Serialisable model wrappers: the learned model and the baseline fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nvda.evaluate import baseline_prob_next
from nvda.features import FEATURES, build_features, build_labels


def make_estimator(C: float) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=1000)),
    ])


def recency_weights(n: int, half_life: float | None) -> np.ndarray:
    """Weight 1 for the newest row, halving every ``half_life`` rows back; mean-normalised."""
    if not half_life:
        return np.ones(n)
    w = 0.5 ** ((n - 1 - np.arange(n)) / half_life)
    return w / w.mean()


class DirectionModel:
    """Strongly regularised, recency-weighted L2 logistic regression on causal OHLCV features."""

    kind = "logreg"

    def __init__(self, C: float, half_life: float | None = None):
        self.C = C
        self.half_life = half_life
        self.estimator = make_estimator(C)
        self.features = list(FEATURES)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DirectionModel":
        self.estimator.fit(X[self.features].to_numpy(), y.to_numpy(),
                           clf__sample_weight=recency_weights(len(y), self.half_life))
        return self

    def predict_proba_rows(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X[self.features].to_numpy())[:, 1]

    def predict_latest(self, df: pd.DataFrame) -> float | None:
        """Probability of UP for the last row of a validated, date-sorted frame."""
        X = build_features(df).iloc[[-1]]
        if X.isna().any(axis=1).iloc[0]:
            return None
        return float(self.predict_proba_rows(X)[0])


class BaselineModel:
    """Spec baseline: historical UP fraction over up to 60 visible labelled transitions."""

    kind = "baseline"

    def __init__(self, window: int = 60, clip: float = 0.05):
        self.window = window
        self.clip = clip

    def predict_latest(self, df: pd.DataFrame) -> float | None:
        y = build_labels(df).dropna().to_numpy()
        if len(y) == 0:
            return None
        return baseline_prob_next(y, self.window, self.clip)
