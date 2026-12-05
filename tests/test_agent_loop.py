"""The agent end-to-end against the local mock (fake clock, no network, no sleeping)."""
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from mock_server.app import MockConfig, create_app
from mock_server.market import parse_scenarios
from nvda.agent.client import MarketClient
from nvda.agent.loop import Agent
from nvda.agent.state import ACCEPTED, PENDING
from nvda.config import Settings
from nvda.evidence import EvidenceLog
from nvda.lifecycle import Registry
from nvda.pipeline import run_training_cycle
from nvda.policy import FROZEN_POLICY
from tests.conftest import synthetic_frame
from tests.test_api_client import FakeTime

ENVELOPE_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
                 "status", "direction", "probability_up", "model_version", "model_sha256", "trained_through",
                 "data_sha256", "drift_detected", "reason_code"}
ATTEMPT_KEYS = {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status",
                "receipt", "error"}


@pytest.fixture
def history():
    return synthetic_frame(n=520, seed=5).round(4).to_dict("records")


@pytest.fixture
def world(tmp_path, history):
    """Mock server + settings + a production model trained before the agent starts."""
    csv = tmp_path / "nvda.csv"
    import pandas as pd
    pd.DataFrame(history).to_csv(csv, index=False)
    settings = Settings(roll_no="23I-0652", data_mode="replay", dataset_path=csv, market_api_url="http://mock",
                        market_api_token="dev-token", session_id="mock-01", poll_seconds=5, bars_limit=750,
                        evidence_path=tmp_path / "evidence", models_path=tmp_path / "models",
                        mlflow_tracking_uri=f"file:{tmp_path / 'mlruns'}", slack_webhook_configured=False)
    setup = replace(FROZEN_POLICY, gate_brier_tolerance_vs_baseline=1.0, gate_max_abs_bias=1.0)
    reg = Registry(settings.models_path, setup)
    df = pd.DataFrame(history)
    run_training_cycle(df, str(df["date"].iloc[-1]), reg, setup,
                       EvidenceLog(tmp_path / "setup-ev", "23I-0652", None), settings.mlflow_tracking_uri)
    assert reg.current() is not None
    return {"settings": settings, "tmp": tmp_path, "history": history}


def start(world, scenarios="", events=4, **mock):
    clock = FakeTime()
    cfg = MockConfig(auto_advance=False, events=events, scenarios=parse_scenarios(scenarios), **mock)
    app = create_app(cfg, world["history"], clock.now)
    http = TestClient(app, base_url="http://mock")
    world.update(clock=clock, http=http, app=app)
    return new_agent(world)


def new_agent(world, settings=None):
    clock, http = world["clock"], world["http"]
    client = MarketClient("http://mock", "dev-token", http=http, sleep=clock.sleep, now=clock.now)
    agent = Agent(settings or world["settings"], client=client, background_retrain=False)
    agent.bootstrap()
    return agent


def advance(world, n=1):
    for _ in range(n):
        world["http"].post("/admin/advance")


def report(world):
    return world["http"].get("/admin/state").json()


def lines(world, name):
    path = world["settings"].evidence_path / name
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def actions(world):
    return [(r["action"], r["outcome"], r["event_id"]) for r in lines(world, "agent_events.jsonl")]


# ------------------------------------------------------------------ happy path

def test_full_session_one_accepted_decision_per_event(world):
    agent = start(world, events=3)
    agent.run_once()                                   # WAITING: warm-up
    assert agent.status_state == "WAITING" and agent.history.count() == 520
    for _ in range(3):
        advance(world)                                 # OPEN
        agent.run_once()
        agent.run_once()                               # a repeated poll is not a new event
        assert agent.status_state == "SUBMITTED"
        advance(world)                                 # CLOSED
        agent.run_once()
    advance(world)                                     # FINISHED
    agent.run_once()
    assert agent.finished and agent.status_state == "FINISHED"

    rep = report(world)
    assert [p["event_id"] for p in rep["predictions"]] == ["evt-0001", "evt-0002", "evt-0003"]
    assert rep["missed"] == [] and all(p["status"] == "PREDICTED" for p in rep["predictions"])
    attempts = lines(world, "predictions.jsonl")
    assert len(attempts) == 3 and all(set(a) == ATTEMPT_KEYS for a in attempts)
    assert all(set(a["payload"]) == ENVELOPE_KEYS and a["http_status"] == 201 for a in attempts)
    first = attempts[0]["payload"]
    assert first["target_date"] == agent.history.bars()[-3].date  # server-supplied next session
    assert first["model_version"] == "nvda-v1" and first["trained_through"] <= first["as_of"]

    # every processed event produced a DRIFT_CHECK, and the outbox delivers them all centrally
    agent.outbox.send_pending()
    assert rep["evidence_total"] == 0 and report(world)["evidence_by_action"]["DRIFT_CHECK"] == 3
    receipts = lines(world, "agent_receipts.jsonl")
    assert receipts and all(r["http_status"] == 201 for r in receipts)

    # delayed labels: all three settled once the final bar was visible
    assert len(agent.state.matured()) == 3
    st = agent.status()
    assert st["last_event_id"] == "evt-0003" and st["last_receipt_id"] == rep["predictions"][-1]["receipt_id"]
    assert st["model_version"] == "nvda-v1" and st["drift_detected"] in {True, False}


def test_transient_submit_failures_are_retried_and_each_attempt_logged(world):
    agent = start(world)
    advance(world)
    mock = world["app"].state.session
    original = agent.client.get_bars

    def get_bars_then_fail(limit):  # inject the failures into the POST that follows the fetch
        snap = original(limit)
        mock.fail_next.extend([503, 429])
        return snap
    agent.client.get_bars = get_bars_then_fail
    agent.run_once()
    attempts = lines(world, "predictions.jsonl")
    assert [a["http_status"] for a in attempts] == [503, 429, 201]
    assert [a["attempt_no"] for a in attempts] == [1, 2, 3]
    assert len({json.dumps(a["payload"], sort_keys=True) for a in attempts}) == 1
    assert agent.state.counter("submission_failures_total") == 0  # finally accepted


# ------------------------------------------------------------------ exactly once across restarts

def test_restart_resends_the_persisted_envelope_not_a_new_forecast(world):
    agent = start(world)
    advance(world)
    agent._send = lambda *a, **k: None                 # crash after persisting, before sending
    agent.run_once()
    saved = agent.state.get_submission("mock-01", "evt-0001")
    assert saved["status"] == PENDING and report(world)["predictions"] == []

    again = new_agent(world)                           # restart
    again.run_once()
    rep = report(world)
    assert len(rep["predictions"]) == 1
    assert lines(world, "predictions.jsonl")[0]["payload"] == saved["envelope"]
    assert sum(1 for a in actions(world) if a[0] in {"PREDICT", "ABSTAIN"}) == 1  # decided once
    again.run_once()
    assert len(report(world)["predictions"]) == 1


def test_lost_receipt_recovered_by_identical_retry_even_after_close(world):
    agent = start(world)
    advance(world)
    agent.run_once()
    receipt = agent.state.get_submission("mock-01", "evt-0001")["receipt"]
    agent.state.finish_submission("mock-01", "evt-0001", PENDING, None, None, "receipt lost")
    advance(world)                                     # CLOSED
    again = new_agent(world)
    again.run_once()
    sub = again.state.get_submission("mock-01", "evt-0001")
    assert sub["status"] == ACCEPTED and sub["receipt"]["receipt_id"] == receipt["receipt_id"]
    assert lines(world, "predictions.jsonl")[-1]["http_status"] == 200


def test_closed_phase_makes_no_new_decision(world):
    agent = start(world)
    advance(world, 2)                                  # evt-0001 opened and closed without us
    agent.run_once()
    assert agent.state.get_submission("mock-01", "evt-0001") is None
    assert report(world)["missed"] == ["evt-0001"]


# ------------------------------------------------------------------ data problems

def test_malformed_as_of_bar_abstains_then_repaired_bar_is_used(world):
    agent = start(world, scenarios="1:null_close")
    advance(world)
    agent.run_once()
    sub = agent.state.get_submission("mock-01", "evt-0001")
    env = sub["envelope"]
    assert sub["status"] == ACCEPTED
    assert env["status"] == "ABSTAINED" and env["reason_code"] == "INVALID_DATA" and env["direction"] is None
    assert env["data_sha256"] is not None  # the received snapshot is still hashable
    assert ("VALIDATE", "FAILED", "evt-0001") in actions(world)
    assert agent.state.counter("validation_failures_total") == 1
    bad_date = env["as_of"]
    assert agent.history.get(bad_date) is None          # never fabricated
    raw = (world["settings"].evidence_path / "snapshots" / "mock-01" / "evt-0001.json").read_bytes()
    assert b'"close":null' in raw                       # original received snapshot preserved

    advance(world, 2)
    agent.run_once()
    assert agent.history.get(bad_date) is not None      # repaired on the next release
    assert agent.state.get_submission("mock-01", "evt-0002")["envelope"]["status"] == "PREDICTED"


def test_event_mismatch_between_session_and_bars_is_discarded_and_repolled(world):
    agent = start(world, scenarios="2:stale_bars")
    advance(world)
    agent.run_once()
    advance(world, 2)
    assert agent.run_once() == 0.5                      # stale snapshot discarded
    assert agent.state.get_submission("mock-01", "evt-0002") is None
    assert ("FETCH", "MISMATCH_DISCARDED", "evt-0002") in actions(world)
    assert (world["settings"].evidence_path / "snapshots" / "mock-01" / "evt-0002-discarded.json").exists()
    agent.run_once()
    assert agent.state.get_submission("mock-01", "evt-0002")["status"] == ACCEPTED


def test_insufficient_history_abstains(world):
    clock = FakeTime()
    app = create_app(MockConfig(auto_advance=False, events=2),
                     synthetic_frame(n=30, seed=1).round(4).to_dict("records"), clock.now)
    http = TestClient(app, base_url="http://mock")
    world.update(clock=clock, http=http, app=app)
    settings = replace(world["settings"], bars_limit=10)
    agent = new_agent(world, settings)
    advance(world)
    agent.run_once()
    env = agent.state.get_submission("mock-01", "evt-0001")["envelope"]
    assert env["status"] == "ABSTAINED" and env["reason_code"] == "INSUFFICIENT_DATA"
    assert env["data_sha256"] is not None and agent.state.get_submission("mock-01", "evt-0001")["status"] == ACCEPTED
    # the production model was trained after this as_of: it is neither served nor cited
    assert env["model_version"] is None and env["trained_through"] is None


# ------------------------------------------------------------------ drift, fallback, retraining

def test_actionable_drift_requests_retraining_and_records_trigger(world, monkeypatch):
    agent = start(world)
    real = agent.monitor.check

    def drifting(df, trained_through, matured):
        result = real(df, trained_through, matured)
        result.update(detected=True, actionable=True, reason="rising_edge")
        return result
    monkeypatch.setattr(agent.monitor, "check", drifting)
    advance(world)
    agent.run_once()
    acts = actions(world)
    drift = [r for r in lines(world, "agent_events.jsonl") if r["action"] == "DRIFT_CHECK"][-1]
    req = [r for r in lines(world, "agent_events.jsonl") if r["action"] == "RETRAIN_REQUESTED"][-1]
    assert drift["outcome"] == "DETECTED" and req["details"]["trigger_evidence_id"] == drift["evidence_id"]
    assert ("TRAIN", "BLOCKED", "evt-0001") in acts      # too few new labels since the incumbent cutoff
    assert agent.retrain.pending is not None             # request kept; resumes automatically
    assert agent.state.get_submission("mock-01", "evt-0001")["envelope"]["drift_detected"] is True


def test_performance_drift_serves_the_baseline_fallback(world, monkeypatch):
    agent = start(world)
    real = agent.monitor.check

    def perf_bad(df, trained_through, matured):
        result = real(df, trained_through, matured)
        result["performance_drift"] = {**result["performance_drift"], "detected": True}
        result["detected"] = True
        return result
    monkeypatch.setattr(agent.monitor, "check", perf_bad)
    advance(world)
    agent.run_once()
    env = agent.state.get_submission("mock-01", "evt-0001")["envelope"]
    assert env["status"] == "PREDICTED" and env["reason_code"] == "OK"
    assert env["model_version"] == "nvda-baseline-v1" and env["trained_through"] == env["as_of"]
    predict = [r for r in lines(world, "agent_events.jsonl") if r["action"] == "PREDICT"][-1]
    assert predict["details"]["production_probability"] is not None  # still monitored


def test_tampered_production_model_falls_back_to_baseline(world):
    agent = start(world)
    cur = agent.registry.current()
    with open(cur.path, "ab") as fh:
        fh.write(b"tamper")
    agent.registry._current = None
    advance(world)
    agent.run_once()
    env = agent.state.get_submission("mock-01", "evt-0001")["envelope"]
    assert env["status"] == "PREDICTED" and env["model_version"] == "nvda-baseline-v1"


# ------------------------------------------------------------------ configuration

def test_replay_without_credentials_reports_config_error_and_never_polls(world):
    settings = replace(world["settings"], market_api_token="", session_id="")
    agent = Agent(settings)
    assert agent.status_state == "CONFIG_ERROR" and not agent.ready()
    assert agent.client is None and agent.outbox is None
    agent.run()                                          # returns immediately, no polling
    assert agent.status()["state"] == "CONFIG_ERROR"
    assert ("ERROR", "CONFIG_ERROR", None) in actions(world)


def test_offline_mode_never_builds_a_client_and_predicts_locally(world):
    settings = replace(world["settings"], data_mode="offline", market_api_url="", market_api_token="",
                       session_id="")
    agent = Agent(settings)
    assert agent.client is None and agent.outbox is None and agent.evidence.central_hook is None
    agent.run()
    assert agent.status_state == "OFFLINE_READY" and agent.ready()
    env = agent.latest_prediction()
    assert set(env) == ENVELOPE_KEYS and env["status"] == "PREDICTED" and env["session_id"] is None
    assert not (settings.evidence_path / "predictions.jsonl").exists()  # nothing was submitted


def test_bootstrap_trains_when_no_production_model(world, tmp_path):
    settings = replace(world["settings"], models_path=tmp_path / "fresh-models", data_mode="offline",
                       market_api_url="", market_api_token="", session_id="")
    agent = Agent(settings)
    agent.bootstrap()
    acts = [a[:2] for a in actions(world)]
    assert ("TRAIN", "SUCCEEDED") in acts
    gate = [a for a in acts if a[0] == "QUALITY_CHECK"]
    assert len(gate) == 1
    if gate[0][1] == "PASS":
        assert agent.registry.current() is not None and (settings.evidence_path / "model_manifest.json").exists()
    else:
        assert agent.registry.current() is None and agent.serving().version == "nvda-baseline-v1"
    assert agent.ready()


def test_wrong_session_is_not_processed(world):
    agent = start(world)
    agent.session_id = "someone-else"
    advance(world)
    agent.run_once()
    assert agent.status_state == "SESSION_MISMATCH" and report(world)["predictions"] == []


def test_failed_poll_is_retried_at_the_server_interval_not_the_env_fallback(world):
    """Regression (live compose run): after a 503 the agent waited POLL_SECONDS=5 instead of the server's
    1 s, and three injected failures outlasted a short event window."""
    agent = start(world, poll_seconds=1)
    assert world["settings"].poll_seconds == 5
    assert agent.run_once() == 1                         # server interval learned
    world["http"].post("/admin/fail-next", json={"statuses": [503]})
    assert agent.run_once() == 1 and agent.status_state == "POLL_ERROR"
    world["http"].post("/admin/fail-next", json={"statuses": [429]})
    assert agent.run_once() >= 1                         # Retry-After, if larger, still wins
    assert agent.state.counter("poll_failures_total") == 2
