"""Student API (port 8000), metrics and the connection setup page, against the local mock (no network)."""
import os
import stat
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from mock_server.app import MockConfig, create_app as create_mock
from nvda.agent.client import MarketClient
from nvda.agent.loop import Agent
from nvda.api.app import create_app
from nvda.api.metrics import histogram_buckets
from nvda.api.supervisor import AgentSupervisor
from tests.test_agent_loop import history, world  # noqa: F401 - shared fixtures
from tests.test_api_client import FakeTime

REQUIRED_METRICS = ('nvda_predictions_total{status="PREDICTED"}', 'nvda_predictions_total{status="ABSTAINED"}',
                    "nvda_data_validation_failures_total", "nvda_drift_detected",
                    'nvda_model_retrains_total{outcome="promoted"}', 'nvda_model_retrains_total{outcome="rejected"}',
                    'nvda_model_retrains_total{outcome="failed"}', 'nvda_prediction_latency_seconds_bucket{le="+Inf"}',
                    "nvda_prediction_latency_seconds_count", "nvda_submission_failures_total")


@pytest.fixture
def mock(world):  # noqa: F811
    clock = FakeTime()
    mock_app = create_mock(MockConfig(auto_advance=False, events=3), world["history"], clock.now)
    world.update(clock=clock, http=TestClient(mock_app, base_url="http://mock"))
    return world


def supervisor_for(w, settings):
    """Supervisor whose agents and connection checks talk to the in-process mock; no threads."""
    def client(url, token):
        return MarketClient(url, token, http=w["http"], sleep=w["clock"].sleep, now=w["clock"].now)

    def agent(s):
        if s.missing_replay_settings() or not s.is_replay:
            return Agent(s, background_retrain=False)
        return Agent(s, client=client(s.market_api_url, s.market_api_token), background_retrain=False)

    return AgentSupervisor(settings, agent_factory=agent, client_factory=client, autostart=False)


def api(sup):
    return TestClient(create_app(sup))


def metric(text, name):
    for line in text.splitlines():
        if line.startswith(name + " "):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name} not exposed")


def admin(w, path):
    w["http"].post(path)


# ------------------------------------------------------------------ offline

def test_offline_endpoints(world):  # noqa: F811
    settings = replace(world["settings"], data_mode="offline", market_api_url="", market_api_token="",
                       session_id="")
    sup = supervisor_for(world, settings)
    with api(sup) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "23I-0652"}
        assert c.get("/prediction/latest").status_code == 404
        m = c.get("/metrics")
        assert m.status_code == 200 and m.headers["content-type"].startswith("text/plain")
        for name in REQUIRED_METRICS:  # every required series exists before the first event
            assert metric(m.text, name) == 0

        sup.agent.run()  # bootstrap + local prediction (normally the thread started by the lifespan)
        r = c.get("/ready")
        assert r.status_code == 200 and r.json() == {"ready": True, "model_version": "nvda-v1"}
        pred = c.get("/prediction/latest").json()
        assert pred["status"] == "PREDICTED" and pred["session_id"] is None
        st = c.get("/agent/status").json()
        assert set(st) == {"roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
                           "last_receipt_id"}
        assert st["state"] == "OFFLINE_READY" and st["last_event_id"] is None

        view = c.get("/setup/connection").json()
        assert view["setup_enabled"] is False and view["needs_setup"] is False
        r = c.post("/setup/connection", json={"market_api_url": "http://mock", "market_api_token": "dev-token",
                                             "session_id": "mock-01"})
        assert r.status_code == 409 and r.json()["error_code"] == "NOT_REPLAY"
        assert "<dialog" in c.get("/").text


def test_unloadable_settings_still_answer_health(monkeypatch):
    monkeypatch.delenv("ROLL_NO", raising=False)
    sup = AgentSupervisor(None, settings_error="ROLL_NO is required")
    with api(sup) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": None}
        assert c.get("/ready").status_code == 503
        assert c.get("/agent/status").json()["state"] == "CONFIG_ERROR"
        assert c.get("/setup/connection").json()["error"] == "ROLL_NO is required"
        assert c.get("/metrics").status_code == 200


# ------------------------------------------------------------------ replay

def test_replay_metrics_follow_the_agent_and_survive_restart(mock):
    sup = supervisor_for(mock, mock["settings"])
    with api(sup) as c:
        agent = sup.agent
        agent.run_once()                     # WAITING: warm-up
        admin(mock, "/admin/advance")        # OPEN evt-0001
        agent.run_once()
        st = c.get("/agent/status").json()
        assert st["state"] == "SUBMITTED" and st["last_event_id"] == "evt-0001" and st["last_receipt_id"]
        assert st["drift_detected"] in (True, False) and st["last_action"] == "SUBMIT"
        assert c.get("/prediction/latest").json()["event_id"] == "evt-0001"
        text = c.get("/metrics").text
        assert metric(text, 'nvda_predictions_total{status="PREDICTED"}') == 1
        assert metric(text, "nvda_prediction_latency_seconds_count") == 1
        assert metric(text, 'nvda_agent_state{state="SUBMITTED"}') == 1
        assert metric(text, 'nvda_evidence_outbox{status="PENDING"}') >= 1
        assert 'nvda_model_info{kind=' in text and "dev-token" not in text

    sup2 = supervisor_for(mock, mock["settings"])  # restart: counters come back from agent.db
    with api(sup2) as c:
        text = c.get("/metrics").text
        assert metric(text, 'nvda_predictions_total{status="PREDICTED"}') == 1
        assert metric(text, "nvda_prediction_latency_seconds_count") == 1
        assert c.get("/prediction/latest").json()["event_id"] == "evt-0001"


def test_setup_page_connects_a_deployment_without_credentials(mock):
    env = replace(mock["settings"], market_api_url="", market_api_token="", session_id="")
    sup = supervisor_for(mock, env)
    with api(sup) as c:
        view = c.get("/setup/connection").json()
        assert view["state"] == "CONFIG_ERROR" and view["needs_setup"] and "MARKET_API_URL" in view["error"]
        assert c.get("/ready").status_code == 503

        def post(url="http://mock", token="dev-token", session="mock-01"):
            return c.post("/setup/connection", json={"market_api_url": url, "market_api_token": token,
                                                     "session_id": session})

        assert post(url="http://mock/v1").json()["error_code"] == "INVALID_URL"
        assert post(url="mock").status_code == 422
        assert post(token="").json()["error_code"] == "TOKEN_REQUIRED"
        r = post(token="wrong")
        assert r.status_code == 401 and r.json()["error_code"] == "TOKEN_REJECTED" and "wrong" not in r.text
        r = post(session="mock-02")
        assert r.status_code == 409 and r.json()["error_code"] == "SESSION_MISMATCH"
        assert sup.source == "env" and not (env.evidence_path / "connection.json").exists()

        r = post(url="http://mock/")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["source"] == "saved" and body["market_api_url"] == "http://mock" and body["token_set"]
        assert body["checked"]["session_id"] == "mock-01" and "dev-token" not in r.text
        saved = env.evidence_path / "connection.json"
        assert stat.S_IMODE(os.stat(saved).st_mode) == 0o600
        assert c.get("/ready").status_code == 200

        sup.agent.run_once()                   # the new agent polls with the saved connection
        assert c.get("/agent/status").json()["state"] == "WAITING"
        assert "dev-token" not in c.get("/setup/connection").text

        # a blank token keeps the current one
        assert post(token="").status_code == 200

    sup2 = supervisor_for(mock, env)          # restart: the saved connection wins over (empty) .env
    with api(sup2) as c:
        assert sup2.source == "saved" and sup2.settings.market_api_token == "dev-token"
        assert c.get("/setup/connection").json()["needs_setup"] is False
        r = c.delete("/setup/connection")      # "use .env values"
        assert r.status_code == 200 and r.json()["source"] == "env" and r.json()["state"] == "CONFIG_ERROR"
        assert not (env.evidence_path / "connection.json").exists()


def test_saved_connection_overrides_env_on_start(mock):
    env = replace(mock["settings"], market_api_token="old-token")
    sup = supervisor_for(mock, env)
    sup.start()
    sup.agent.run_once()
    assert sup.agent.status_state == "AUTH_ERROR" and sup.view()["needs_setup"]
    sup.configure("http://mock", "dev-token", "mock-01")
    sup2 = supervisor_for(mock, env)
    sup2.start()
    assert sup2.source == "saved"
    sup2.agent.run_once()
    assert sup2.agent.status_state == "WAITING"


def test_histogram_buckets_are_cumulative():
    assert histogram_buckets([0.2, 0.7, 3.0], (0.5, 1.0, 5.0)) == [
        ("0.5", 1.0), ("1.0", 2.0), ("5.0", 3.0), ("+Inf", 3.0)]
