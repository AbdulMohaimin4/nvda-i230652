"""Automatic retraining: request on alert, blocked when data is insufficient, resumes, runs in background."""
import json
from dataclasses import replace

import pytest

from conftest import synthetic_frame
from nvda.evidence import EvidenceLog
from nvda.lifecycle import Registry
from nvda.pipeline import run_training_cycle
from nvda.policy import FROZEN_POLICY
from nvda.retrain import RetrainController

P = FROZEN_POLICY


@pytest.fixture
def lifecycle_env(tmp_path):
    reg = Registry(tmp_path / "models", P)
    ev = EvidenceLog(tmp_path / "ev", "23I-0652", None)
    return reg, ev, f"file:{tmp_path / 'mlruns'}"


def actions(ev):
    return [(json.loads(x)["action"], json.loads(x)["outcome"]) for x in ev.agent_events.path.read_text().splitlines()]


def test_retrain_blocked_then_resumes_automatically(lifecycle_env, tmp_path):
    reg, ev, uri = lifecycle_env
    df = synthetic_frame(520, seed=5)
    setup = replace(P, gate_brier_tolerance_vs_baseline=1.0, gate_max_abs_bias=1.0)  # setup only: force an incumbent
    assert run_training_cycle(df.iloc[:500], None, reg, setup, ev, uri)["outcome"] == "promoted"
    ctl = RetrainController(reg, P, ev, uri, tmp_path / "retrain.json", background=False)
    ctl.request("drift-evidence-1", {"reason": "rising_edge"}, "evt-1", reg.current().version)
    # only 2 new labels matured -> blocked, request kept
    assert ctl.maybe_start(df.iloc[:502], df["date"].iloc[501], "evt-2") == "blocked"
    assert ctl.pending is not None
    # restart keeps the pending request
    ctl = RetrainController(reg, P, ev, uri, tmp_path / "retrain.json", background=False)
    assert ctl.pending["trigger_evidence_id"] == "drift-evidence-1"
    assert ctl.maybe_start(df, df["date"].iloc[-1], "evt-3") == "started"
    assert ctl.pending is None and ctl.last_outcome["outcome"] in {"promoted", "rejected"}
    acts = actions(ev)
    assert ("RETRAIN_REQUESTED", "QUEUED") in acts and ("TRAIN", "BLOCKED") in acts
    train = [json.loads(x) for x in ev.agent_events.path.read_text().splitlines()
             if json.loads(x)["action"] == "TRAIN" and json.loads(x)["outcome"] == "SUCCEEDED"][-1]
    assert train["details"]["trigger"]["trigger_evidence_id"] == "drift-evidence-1"
    assert train["details"]["label_cutoff"] <= df["date"].iloc[-1] and train["details"]["data_sha256"]


def test_retraining_runs_in_background(lifecycle_env):
    reg, ev, uri = lifecycle_env
    df = synthetic_frame(500, seed=6)
    ctl = RetrainController(reg, P, ev, uri, background=True)
    outcomes = []
    ctl.on_outcome.append(outcomes.append)
    ctl.request("drift-evidence-2", {}, "evt-9", None)
    assert ctl.maybe_start(df, df["date"].iloc[-1], "evt-9") == "started"
    ctl.join(60)
    assert outcomes and outcomes[0]["outcome"] == "promoted"
    assert ctl.maybe_start(df, df["date"].iloc[-1], "evt-10") == "idle"


def test_idle_without_request(lifecycle_env):
    reg, ev, uri = lifecycle_env
    ctl = RetrainController(reg, P, ev, uri, background=False)
    df = synthetic_frame(300)
    assert ctl.maybe_start(df, df["date"].iloc[-1], None) == "idle"
