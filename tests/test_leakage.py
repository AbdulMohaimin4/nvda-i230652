"""Date/label leakage: nothing at time t may depend on information after t."""
import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_frame
from nvda.evaluate import baseline_probs
from nvda.features import FEATURES, build_features, build_labels, label_cutoff, training_matrix


def test_features_unchanged_when_future_rows_change(frame):
    t = 300
    before = build_features(frame).iloc[: t + 1]
    future = frame.copy()
    future.loc[t + 1:, ["open", "high", "low", "close"]] *= 3.0
    future.loc[t + 1:, "volume"] = 1
    after = build_features(future).iloc[: t + 1]
    pd.testing.assert_frame_equal(before, after)


def test_features_unchanged_when_future_rows_removed(frame):
    full = build_features(frame).iloc[:300]
    truncated = build_features(frame.iloc[:300])
    pd.testing.assert_frame_equal(full, truncated)


def test_label_definition_matches_spec(spec_rows):
    df = pd.DataFrame(spec_rows)
    y = build_labels(df)
    assert y.iloc[0] == 1          # 123 -> 125 is UP
    assert y.iloc[1] == 0          # 125 -> 121 is DOWN
    assert np.isnan(y.iloc[2])     # final visible row has no label


def test_tie_is_down():
    df = pd.DataFrame({"close": [10.0, 10.0, 11.0]})
    assert build_labels(df).tolist()[:2] == [0.0, 1.0]


def test_final_visible_row_never_in_training(frame):
    X, y, dates = training_matrix(frame)
    assert frame["date"].iloc[-1] not in set(dates)
    assert label_cutoff(frame, dates) == frame["date"].iloc[-1]


def test_baseline_is_causal():
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1], dtype=float)
    b1 = baseline_probs(y, window=60)
    y2 = y.copy()
    y2[6:] = 1 - y2[6:]                # change the future
    assert np.allclose(b1[:7], baseline_probs(y2, window=60)[:7])
    assert b1[0] == 0.5                 # nothing visible yet


def test_feature_window_needs_twenty_one_rows():
    df = synthetic_frame(30)
    X = build_features(df)
    assert X.iloc[:20].isna().any(axis=1).all()
    assert not X.iloc[20:].isna().any(axis=1).any()
    assert list(X.columns) == FEATURES


@pytest.mark.parametrize("col", ["open", "high", "low", "volume"])
def test_same_day_inputs_only_used_up_to_t(frame, col):
    """Changing a value at t+1 must not change the features at t."""
    changed = frame.copy()
    changed.loc[401, col] = changed.loc[401, col] * 2
    pd.testing.assert_frame_equal(build_features(frame).iloc[:401], build_features(changed).iloc[:401])
