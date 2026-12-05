"""Model training, evaluation and probability output."""
import numpy as np

from conftest import synthetic_frame
from nvda.data.validate import read_csv_rows, validate_snapshot
from nvda.evaluate import all_metrics, balanced_accuracy, brier, finite_probs
from nvda.features import bars_to_frame
from nvda.lifecycle import train_candidate
from nvda.model import BaselineModel, DirectionModel, recency_weights
from nvda.policy import FROZEN_POLICY


def test_candidate_outputs_valid_probabilities(frame):
    cand = train_candidate(frame, FROZEN_POLICY)
    assert cand.status == "TRAINED"
    assert finite_probs(cand.holdout_p)
    assert len(cand.holdout_p) == FROZEN_POLICY.holdout_size
    assert cand.cv["folds"] >= 1
    p = cand.model.predict_latest(frame)
    assert 0.0 <= p <= 1.0


def test_training_blocked_with_too_few_labels():
    cand = train_candidate(synthetic_frame(200), FROZEN_POLICY)
    assert cand.status == "BLOCKED" and "insufficient" in cand.reason


def test_training_failure_is_reported_not_raised(frame):
    broken = frame.drop(columns=["volume"])
    assert train_candidate(broken, FROZEN_POLICY).status == "FAILED"


def test_predict_latest_needs_full_feature_window():
    df = synthetic_frame(400)
    m = DirectionModel(0.001, 250)
    cand = train_candidate(df, FROZEN_POLICY)
    assert cand.model.predict_latest(df.iloc[:15]) is None
    assert m.C == 0.001


def test_baseline_model_matches_spec_rule():
    df = synthetic_frame(100)
    p = BaselineModel(60, 0.05).predict_latest(df)
    up = (df["close"].shift(-1) > df["close"]).iloc[:-1].astype(float).to_numpy()[-60:]
    assert abs(p - np.clip(up.mean(), 0.05, 0.95)) < 1e-12


def test_recency_weights():
    w = recency_weights(501, 250)
    assert w[-1] / w[-251] == 2.0 and abs(w.mean() - 1) < 1e-12
    assert (recency_weights(5, None) == 1).all()


def test_metrics():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.6, 0.4])
    assert abs(brier(y, p) - np.mean((p - y) ** 2)) < 1e-12
    assert balanced_accuracy(y, p) == 1.0
    assert balanced_accuracy(np.array([1, 1]), np.array([0.6, 0.4])) is None
    assert all_metrics(y, p)["n"] == 4


def test_real_dataset_beats_spec_baseline_on_holdout(dataset_path):
    df = bars_to_frame(validate_snapshot(read_csv_rows(dataset_path)).valid)
    cand = train_candidate(df, FROZEN_POLICY)
    assert cand.metrics["holdout_model_brier"] <= cand.metrics["holdout_baseline_brier"]


def test_training_respects_as_of_no_future_leakage(frame):
    as_of = frame["date"].iloc[450]
    cand = train_candidate(frame, FROZEN_POLICY, as_of)
    assert cand.status == "TRAINED"
    assert cand.trained_through <= as_of
    # identical result when the future rows are not even present
    cand2 = train_candidate(frame.iloc[:451], FROZEN_POLICY, as_of)
    assert np.allclose(cand.holdout_p, cand2.holdout_p)
