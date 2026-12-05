"""The local mock of the central API follows the published contract (v1 + evidence v2)."""
import statistics
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from mock_server.app import MockConfig, create_app
from mock_server.market import Market, parse_scenarios
from tests.conftest import synthetic_frame

AUTH = {"Authorization": "Bearer dev-token"}
HEX = "a" * 64


class Clock:
    def __init__(self):
        self.t = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.t

    def add(self, seconds):
        self.t += timedelta(seconds=seconds)


def history(n=300):
    return synthetic_frame(n=n, seed=3).round(4).to_dict("records")


@pytest.fixture
def clock():
    return Clock()


def make(clock, **kw):
    cfg = MockConfig(auto_advance=False, events=kw.pop("events", 4), **kw)
    app = create_app(cfg, history(), clock)
    return TestClient(app), app.state.session


def advance(api, times=1):
    for _ in range(times):
        api.post("/admin/advance")


def envelope(sess, **kw):
    s = api_session(sess)
    body = {"schema_version": "1.0", "roll_no": "23I-0652", "session_id": "mock-01",
            "event_id": s["event_id"], "symbol": "NVDA", "as_of": s["as_of"],
            "target_date": s["next_session"], "status": "PREDICTED", "direction": "UP",
            "probability_up": 0.56, "model_version": "nvda-v2", "model_sha256": HEX,
            "trained_through": "2016-01-01", "data_sha256": HEX, "drift_detected": False,
            "reason_code": "OK"}
    body.update(kw)
    return body


def api_session(api):
    return api.get("/v1/session", headers=AUTH).json()


def evidence(event_id, eid="e-1", **kw):
    body = {"schema_version": "1.0", "roll_no": "23I-0652", "session_id": "mock-01", "event_id": event_id,
            "evidence_id": eid, "timestamp_utc": "2026-12-05T10:00:15Z", "action": "DRIFT_CHECK",
            "outcome": "NOT_DETECTED", "model_version": "nvda-v2", "details": {"statistic": 0.1}}
    body.update(kw)
    return body


def test_requires_bearer_token(clock):
    api, _ = make(clock)
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        r = api.get("/v1/session", headers=headers)
        assert r.status_code == 401 and set(r.json()) == {"error_code", "message"}


def test_waiting_phase_serves_warmup_history_with_null_event(clock):
    api, _ = make(clock)
    s = api_session(api)
    assert s["phase"] == "WAITING" and s["mode"] == "REPLAY"
    assert s["event_id"] is None and s["as_of"] is None and s["deadline_utc"] is None
    b = api.get("/v1/bars?limit=1500", headers=AUTH).json()
    assert b["event_id"] is None and b["as_of"] is None and len(b["bars"]) == 300
    assert api.get("/v1/bars?limit=0", headers=AUTH).status_code == 422


def test_open_event_releases_exactly_one_new_bar_and_supplies_next_session(clock):
    api, sess = make(clock)
    advance(api)
    s = api_session(api)
    b = api.get("/v1/bars?limit=750", headers=AUTH).json()
    assert s["phase"] == "OPEN" and s["event_id"] == b["event_id"] == "evt-0001"
    assert b["as_of"] == s["as_of"] == b["bars"][-1]["date"]
    assert s["next_session"] > s["as_of"]  # supplied by the server, never computed by the client
    assert all(bar["date"] <= s["as_of"] for bar in b["bars"])
    assert [x["date"] for x in b["bars"]] == sorted(x["date"] for x in b["bars"])
    assert len(api.get("/v1/bars?limit=5", headers=AUTH).json()["bars"]) == 5


def test_prediction_idempotency_201_200_409(clock):
    api, _ = make(clock)
    advance(api)
    p = envelope(api)
    first = api.post("/v1/predictions", json=p, headers=AUTH)
    again = api.post("/v1/predictions", json=p, headers=AUTH)
    assert first.status_code == 201 and again.status_code == 200
    assert first.json() == again.json() and first.json()["status"] == "ACCEPTED"
    other = api.post("/v1/predictions", json={**p, "probability_up": 0.4, "direction": "DOWN"}, headers=AUTH)
    assert other.status_code == 409


def test_late_or_closed_submission_rejected_but_identical_retry_recovers_receipt(clock):
    api, _ = make(clock, window_seconds=90)
    advance(api)
    p = envelope(api)
    receipt = api.post("/v1/predictions", json=p, headers=AUTH).json()
    advance(api)  # CLOSED
    assert api_session(api)["phase"] == "CLOSED"
    assert api.post("/v1/predictions", json=p, headers=AUTH).json() == receipt
    advance(api)  # OPEN evt-0002; let the deadline pass
    late = envelope(api)
    clock.add(91)
    r = api.post("/v1/predictions", json=late, headers=AUTH)
    assert r.status_code == 409 and r.json()["error_code"] == "EVENT_CLOSED"


@pytest.mark.parametrize("change, status", [
    ({"roll_no": "99X-0000"}, 403),
    ({"session_id": "other"}, 403),
    ({"direction": "DOWN"}, 422),                      # inconsistent with p=0.56
    ({"probability_up": 1.5}, 422),
    ({"target_date": "2099-01-01"}, 422),
    ({"trained_through": "2999-01-01"}, 422),
    ({"status": "ABSTAINED", "direction": None, "probability_up": None, "reason_code": "MODEL_UNAVAILABLE",
      "data_sha256": None}, 422),                      # null data hash only for INVALID_DATA
    ({"event_id": "evt-0099"}, 409),
])
def test_invalid_predictions_rejected(clock, change, status):
    api, _ = make(clock)
    advance(api)
    assert api.post("/v1/predictions", json=envelope(api, **change), headers=AUTH).status_code == status


def test_invalid_data_abstention_with_null_hash_accepted(clock):
    api, _ = make(clock)
    advance(api)
    p = envelope(api, status="ABSTAINED", direction=None, probability_up=None, reason_code="INVALID_DATA",
                 data_sha256=None)
    assert api.post("/v1/predictions", json=p, headers=AUTH).status_code == 201


def test_malformed_bar_is_repaired_on_next_release(clock):
    api, _ = make(clock, scenarios=parse_scenarios("2:null_close"))
    advance(api, 3)  # OPEN evt-0002
    bad = api.get("/v1/bars?limit=750", headers=AUTH).json()
    assert bad["bars"][-1]["close"] is None and bad["bars"][-1]["date"] == bad["as_of"]
    advance(api, 2)  # OPEN evt-0003
    fixed = {b["date"]: b for b in api.get("/v1/bars?limit=750", headers=AUTH).json()["bars"]}
    assert isinstance(fixed[bad["as_of"]]["close"], float)


@pytest.mark.parametrize("kind, check", [
    ("negative_volume", lambda bars: bars[-1]["volume"] < 0),
    ("bad_ohlc", lambda bars: bars[-1]["high"] < bars[-1]["low"]),
    ("duplicate_date", lambda bars: bars[-1]["date"] == bars[-2]["date"]
     and bars[-1]["close"] != bars[-2]["close"]),
    ("missing_field", lambda bars: "open" not in bars[-1]),
])
def test_malformed_scenarios(clock, kind, check):
    api, _ = make(clock, scenarios=parse_scenarios(f"1:{kind}"))
    advance(api)
    assert check(api.get("/v1/bars?limit=750", headers=AUTH).json()["bars"])


def test_stale_bars_scenario_serves_previous_event_once(clock):
    api, _ = make(clock, scenarios=parse_scenarios("2:stale_bars"))
    advance(api, 3)
    assert api_session(api)["event_id"] == "evt-0002"
    assert api.get("/v1/bars?limit=10", headers=AUTH).json()["event_id"] == "evt-0001"
    assert api.get("/v1/bars?limit=10", headers=AUTH).json()["event_id"] == "evt-0002"


def test_evidence_contract(clock):
    api, _ = make(clock)
    advance(api)
    e = evidence("evt-0001")
    first = api.post("/v1/agent-events", json=e, headers=AUTH)
    assert first.status_code == 201
    assert api.post("/v1/agent-events", json=e, headers=AUTH).json() == first.json()
    assert api.post("/v1/agent-events", json={**e, "outcome": "DETECTED"}, headers=AUTH).status_code == 409
    assert api.post("/v1/agent-events", json=evidence(None, "e-2", action="TRAIN"), headers=AUTH).status_code == 201
    assert api.post("/v1/agent-events", json=evidence("evt-0003", "e-3"), headers=AUTH).status_code == 409
    assert api.post("/v1/agent-events", json=evidence("evt-0001", "e-4", action="GUESS"),
                    headers=AUTH).status_code == 422
    assert api.post("/v1/agent-events", json=evidence("evt-0001", "x" * 129), headers=AUTH).status_code == 422
    big = evidence("evt-0001", "e-5", details={"blob": "x" * 70_000})
    assert api.post("/v1/agent-events", json=big, headers=AUTH).status_code == 413


def test_finished_phase_and_evidence_cutoff(clock):
    api, sess = make(clock, events=2, evidence_grace_seconds=600)
    advance(api, 5)
    s = api_session(api)
    assert s["phase"] == "FINISHED" and s["event_id"] is None and s["next_session"] is None
    assert s["deadline_utc"] is None and s["evidence_deadline_utc"] is not None
    bars = api.get("/v1/bars?limit=750", headers=AUTH).json()
    assert bars["as_of"] == s["as_of"] == bars["bars"][-1]["date"] == sess.market.final_date()
    assert api.post("/v1/agent-events", json=evidence("evt-0002"), headers=AUTH).status_code == 201
    clock.add(601)
    assert api.post("/v1/agent-events", json=evidence("evt-0002", "late"), headers=AUTH).status_code == 409


def test_auto_advance_follows_the_clock(clock):
    cfg = MockConfig(events=2, auto_advance=True, waiting_seconds=20, window_seconds=90, gap_seconds=10)
    api = TestClient(create_app(cfg, history(), clock))
    assert api_session(api)["phase"] == "WAITING"
    clock.add(21)
    s = api_session(api)
    assert s["phase"] == "OPEN" and s["deadline_utc"] == "2026-12-05T10:01:50Z"
    clock.add(90)
    assert api_session(api)["phase"] == "CLOSED"
    clock.add(10 + 100 + 1000)
    assert api_session(api)["phase"] == "FINISHED"


def test_injected_transient_failures(clock):
    api, _ = make(clock)
    api.post("/admin/fail-next", json={"statuses": [503, 429]})
    assert api.get("/v1/session", headers=AUTH).status_code == 503
    r = api.get("/v1/session", headers=AUTH)
    assert r.status_code == 429 and r.headers["retry-after"] == "1"
    assert api.get("/v1/session", headers=AUTH).status_code == 200


def test_admin_report_scores_only_matured_events(clock):
    api, _ = make(clock, events=2)
    advance(api)
    api.post("/v1/predictions", json=envelope(api), headers=AUTH)
    assert api.get("/admin/state").json()["predictions"][0]["truth"] is None
    advance(api, 2)
    report = api.get("/admin/state").json()
    assert report["predictions"][0]["truth"] in {"UP", "DOWN"} and report["missed"] == []


def test_volatility_shift_changes_returns():
    import math
    rows = history(300)
    calm = Market(rows, 200, seed=1)
    shifted = Market(rows, 200, seed=1, scenarios=parse_scenarios("1:vol_shift"))

    def sd(m):
        closes = [r["close"] for r in m.replay]
        return statistics.pstdev(math.log(b / a) for a, b in zip(closes, closes[1:]))
    assert sd(shifted) > 2 * sd(calm)


def test_unknown_scenario_rejected():
    with pytest.raises(ValueError):
        parse_scenarios("2:meteor")
