"""Model promotion, rejection, fallback and rollback through the real training cycle."""
import json
from dataclasses import replace

import pytest

from conftest import synthetic_frame
from nvda.evidence import EvidenceLog
from nvda.lifecycle import BASELINE_VERSION, Registry
from nvda.pipeline import run_training_cycle, write_manifest
from nvda.policy import FROZEN_POLICY


@pytest.fixture
def env(tmp_path):
    reg = Registry(tmp_path / "models", FROZEN_POLICY)
    ev = EvidenceLog(tmp_path / "evidence", "23I-0652", None)
    return reg, ev, f"file:{tmp_path / 'mlruns'}"


def actions(ev):
    return [json.loads(line)["action"] + ":" + json.loads(line)["outcome"]
            for line in ev.agent_events.path.read_text().splitlines()]


def test_passing_candidate_becomes_serving_model(env, frame):
    reg, ev, uri = env
    assert reg.current() is None
    r = run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)
    assert r["outcome"] == "promoted" and r["mlflow_run_id"]
    cur = reg.current()
    assert cur.version == "nvda-v1" and cur.sha256 == r["sha256"]
    assert actions(ev) == ["TRAIN:SUCCEEDED", "QUALITY_CHECK:PASS", "PROMOTE:PROMOTED"]
    manifest = write_manifest(reg, ev.root)
    assert manifest["model_sha256"] == cur.sha256 and manifest["mlflow_run_id"] == r["mlflow_run_id"]


def test_failing_candidate_rejected_and_incumbent_keeps_serving(env, frame):
    reg, ev, uri = env
    run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)
    incumbent = reg.current()
    impossible = replace(FROZEN_POLICY, gate_brier_tolerance_vs_baseline=-1.0)  # nothing can pass
    r = run_training_cycle(synthetic_frame(500, seed=7), None, reg, impossible, ev, uri)
    assert r["outcome"] == "rejected" and "brier_vs_baseline" in r["failed_checks"]
    assert reg.current().sha256 == incumbent.sha256
    assert actions(ev)[-3:] == ["TRAIN:SUCCEEDED", "QUALITY_CHECK:FAIL", "REJECT:REJECTED"]
    assert '"REJECT"' in reg.lifecycle_log.read_text()


def test_blocked_training_recorded(env):
    reg, ev, uri = env
    r = run_training_cycle(synthetic_frame(150), None, reg, FROZEN_POLICY, ev, uri)
    assert r["outcome"] == "blocked" and reg.current() is None
    assert actions(ev) == ["TRAIN:BLOCKED"]


def test_incumbent_compared_only_on_unseen_rows(env, frame):
    reg, ev, uri = env
    run_training_cycle(frame.iloc[:420], None, reg, FROZEN_POLICY, ev, uri)
    r = run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)
    comp = r["checks"]["brier_vs_incumbent"]
    assert comp["applicable"] and comp["rows"] >= 20


def test_corrupted_artifact_falls_back_to_baseline(env, frame):
    reg, ev, uri = env
    run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)
    path = reg.current().path
    with open(path, "ab") as fh:
        fh.write(b"tamper")
    fresh = Registry(reg.root, FROZEN_POLICY)
    assert fresh.current() is None                         # hash mismatch -> refuse to serve
    base = fresh.baseline()
    assert base.version == BASELINE_VERSION and 0 < base.predict_latest(frame) < 1


def test_rollback_restores_previous_version(env, frame):
    reg, ev, uri = env
    run_training_cycle(frame.iloc[:420], None, reg, FROZEN_POLICY, ev, uri)
    run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)
    assert reg.current().version == "nvda-v2"
    assert reg.rollback().version == "nvda-v1"


def test_promoted_model_survives_restart(env, frame):
    reg, ev, uri = env
    run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)
    sha = reg.current().sha256
    assert Registry(reg.root, FROZEN_POLICY).current().sha256 == sha


def test_promotion_by_another_process_is_served_without_restart(env, frame):
    """`make train` runs in its own process next to the agent: the agent's registry must see its promotion."""
    reg, ev, uri = env
    run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)
    serving = Registry(reg.root, FROZEN_POLICY)          # the running agent's registry, holding nvda-v1
    assert serving.current().version == "nvda-v1"
    r = run_training_cycle(frame, None, reg, FROZEN_POLICY, ev, uri)  # the other process promotes again
    assert r["outcome"] == "promoted"
    assert serving.current().version == "nvda-v2"
