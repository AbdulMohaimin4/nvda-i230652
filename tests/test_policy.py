"""Frozen policy: runtime settings can never change decision criteria during replay."""
import dataclasses

import pytest

from nvda.policy import FROZEN_POLICY, effective_policy


def test_policy_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        FROZEN_POLICY.drift_alpha = 0.5


def test_replay_ignores_overrides():
    policy, report = effective_policy("replay", {"DRIFT_ALPHA": "0.5"})
    assert policy is FROZEN_POLICY
    assert report["ignored"] == {"DRIFT_ALPHA": "0.5"} and not report["applied"]


def test_offline_applies_valid_overrides_only():
    policy, report = effective_policy("offline", {"DRIFT_RECENT_WINDOW": "30", "DRIFT_ALPHA": "x"})
    assert policy.drift_recent_window == 30 and policy.drift_alpha == FROZEN_POLICY.drift_alpha
    assert report["ignored"] == {"DRIFT_ALPHA": "x"}


def test_policy_exported_with_version():
    d = FROZEN_POLICY.as_dict()
    assert d["policy_version"] and d["model_C"] == 0.001
