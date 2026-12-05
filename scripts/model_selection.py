"""Compare candidate model families with leakage-safe walk-forward evaluation.

Usage: uv run python scripts/model_selection.py data/nvda.csv evidence/model_selection.json

Every candidate is scored on the same expanding-window folds (60-session test blocks, first fold after
250 labelled sessions, 1-row purge). The spec baseline is scored on the same rows.
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nvda.data.validate import read_csv_rows, validate_snapshot
from nvda.evaluate import all_metrics, baseline_probs, clean
from nvda.features import bars_to_frame, training_matrix

warnings.filterwarnings("ignore")

class RecencyWeighted:
    """Logistic regression whose sample weights halve every `half_life` sessions back in time."""

    def __init__(self, C, half_life):
        self.C, self.half_life = C, half_life

    def fit(self, X, y):
        w = 0.5 ** ((len(y) - 1 - np.arange(len(y))) / self.half_life)
        self.m = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000))
        self.m.fit(X, y, logisticregression__sample_weight=w / w.mean())
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X)


CANDIDATES = {
    "logreg_C0.001_hl125": lambda: RecencyWeighted(0.001, 125),
    "logreg_C0.001_hl250": lambda: RecencyWeighted(0.001, 250),
    "logreg_C0.001_hl500": lambda: RecencyWeighted(0.001, 500),
    "prior_expanding": lambda: DummyClassifier(strategy="prior"),   # control: long-run UP rate, no features
    "logreg_C0.0003": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.0003, max_iter=1000)),
    "logreg_C0.001": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=1000)),
    "logreg_C0.01": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000)),
    "logreg_C0.05": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000)),
    "logreg_C0.2": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000)),
    "logreg_C1.0": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
    "hgb_calibrated_shallow": lambda: CalibratedClassifierCV(
        HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=100, min_samples_leaf=40,
                                       random_state=0),
        method="sigmoid", cv=3),
    "hgb_calibrated": lambda: CalibratedClassifierCV(
        HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0),
        method="sigmoid", cv=3),
}


def main(csv_path: str, out_path: str) -> None:
    df = bars_to_frame(validate_snapshot(read_csv_rows(csv_path)).valid)
    X, y, dates = training_matrix(df)
    Xn, yn = X.to_numpy(), y.to_numpy()
    base = baseline_probs(yn)
    min_train, test = 250, 60
    folds = []
    start = min_train
    while start + test <= len(yn):
        folds.append((start - 1, slice(start, start + test)))
        start += test

    results = {}
    yy = np.concatenate([yn[sl] for _, sl in folds])
    results["baseline_ufrac60"] = clean(all_metrics(yy, np.concatenate([base[sl] for _, sl in folds])))
    results["constant_0.5"] = clean(all_metrics(yy, np.full(len(yy), 0.5)))
    for name, make in CANDIDATES.items():
        ps = []
        for train_end, sl in folds:
            m = make().fit(Xn[:train_end], yn[:train_end])
            ps.append(m.predict_proba(Xn[sl])[:, 1])
        p = np.concatenate(ps)
        r = clean(all_metrics(yy, p))
        fold_b = [float(np.mean((pp - yn[sl]) ** 2) - np.mean((base[sl] - yn[sl]) ** 2))
                  for pp, (_, sl) in zip(ps, folds)]
        r["folds_beating_baseline"] = int(sum(d < 0 for d in fold_b))
        d = (p - yy) ** 2 - (np.concatenate([base[sl] for _, sl in folds]) - yy) ** 2
        r["brier_diff_vs_baseline_mean"] = float(d.mean())
        r["brier_diff_vs_baseline_se"] = float(d.std(ddof=1) / np.sqrt(len(d)))
        r["brier_skill_vs_baseline"] = 1 - r["brier"] / results["baseline_ufrac60"]["brier"]
        results[name] = r

    report = {
        "data": csv_path, "labelled_rows": int(len(yn)), "first_label_date": dates.iloc[0],
        "last_label_date": dates.iloc[-1], "folds": len(folds), "test_rows": int(len(yy)),
        "design": "expanding window, 60-row test blocks, first fold after 250 rows, 1-row purge",
        "results": results,
    }
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"{'model':<20}{'brier':>8}{'logloss':>9}{'acc':>7}{'bal_acc':>9}{'skill':>8}{'folds<base':>11}{'diff/se':>9}")
    for k, r in results.items():
        print(f"{k:<20}{r['brier']:>8.4f}{r['log_loss']:>9.4f}{r['accuracy']:>7.3f}"
              f"{(r['balanced_accuracy'] or 0):>9.3f}{r.get('brier_skill_vs_baseline', 0):>8.4f}"
              f"{str(r.get('folds_beating_baseline', '-')) + '/' + str(len(folds)):>11}"
              f"{(r['brier_diff_vs_baseline_mean'] / r['brier_diff_vs_baseline_se']) if 'brier_diff_vs_baseline_se' in r else 0:>9.2f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
