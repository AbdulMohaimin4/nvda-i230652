"""Central API client: headers, error classes, retry-within-deadline, exact bytes, offline guard."""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from mock_server.app import MockConfig, create_app
from nvda.agent.client import (MAX_EVIDENCE_BYTES, AuthError, ConflictError, ContractError, MarketClient,
                               TransientError, parse_retry_after)
from nvda.config import ConfigError, load_settings
from tests.conftest import synthetic_frame

T0 = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)
RECEIPT = {"receipt_id": "0123456789abcdef0123456789abcdef", "accepted_at": "2026-12-05T10:00:12Z",
           "status": "ACCEPTED"}


class FakeTime:
    """Shared fake clock: sleeping advances 'now'."""

    def __init__(self, start=T0):
        self.t = start
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.t += timedelta(seconds=seconds)


def scripted(responses, seen):
    """httpx transport returning queued responses (or raising queued exceptions)."""
    queue = list(responses)

    def handler(request):
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item
    return httpx.MockTransport(handler)


def client(responses, seen=None, fake=None):
    seen = [] if seen is None else seen
    fake = fake or FakeTime()
    http = httpx.Client(transport=scripted(responses, seen))
    return MarketClient("https://central.example/", "s3cret-token", http=http, sleep=fake.sleep,
                        now=fake.now), seen, fake


def err(status, code="X", headers=None):
    return httpx.Response(status, json={"error_code": code, "message": "m"}, headers=headers)


ENVELOPE = {"schema_version": "1.0", "roll_no": "23I-0652", "event_id": "evt-0007", "probability_up": 0.61}


# ------------------------------------------------------------------ configuration

def test_offline_mode_cannot_build_a_client(monkeypatch):
    monkeypatch.setenv("ROLL_NO", "23I-0652")
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("MARKET_API_URL", "https://central.example")
    monkeypatch.setenv("MARKET_API_TOKEN", "t")
    monkeypatch.setenv("SESSION_ID", "s")
    with pytest.raises(ConfigError, match="replay"):
        MarketClient.from_settings(load_settings())


def test_replay_without_credentials_is_a_clear_error(monkeypatch):
    monkeypatch.setenv("ROLL_NO", "23I-0652")
    monkeypatch.setenv("DATA_MODE", "replay")
    for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(ConfigError, match="MARKET_API_TOKEN"):
        MarketClient.from_settings(load_settings())


def test_base_url_with_v1_rejected_and_token_not_in_repr():
    with pytest.raises(ConfigError):
        MarketClient("https://central.example/v1", "t")
    c = MarketClient("https://central.example", "s3cret-token")
    assert "s3cret" not in repr(c)


# ------------------------------------------------------------------ reads

def test_get_requests_carry_bearer_and_use_v1_paths():
    body = {"session_id": "demo-01", "phase": "OPEN", "event_id": "evt-0007", "as_of": "2025-03-06",
            "next_session": "2025-03-07", "deadline_utc": "2026-12-05T10:01:30Z", "poll_seconds": 5,
            "brand_new_field": {"ignored": True}}
    c, seen, _ = client([httpx.Response(200, json=body)])
    s = c.get_session()
    assert seen[0].url == "https://central.example/v1/session"
    assert seen[0].headers["authorization"] == "Bearer s3cret-token"
    assert s.event_id == "evt-0007" and s.poll_seconds == 5.0
    assert s.deadline_utc == datetime(2026, 12, 5, 10, 1, 30, tzinfo=timezone.utc)
    assert s.evidence_deadline_utc is None  # optional additive field absent


def test_get_bars_keeps_raw_bytes_and_untouched_malformed_rows():
    raw = (b'{"session_id":"demo-01","event_id":"evt-0007","as_of":"2025-03-06","bars":'
           b'[{"date":"2025-03-06","open":1,"high":2,"low":0.5,"close":null,"volume":-3}]}')
    c, seen, _ = client([httpx.Response(200, content=raw, headers={"content-type": "application/json"})])
    snap = c.get_bars(750)
    assert seen[0].url.params["limit"] == "750"
    assert snap.raw_bytes == raw and snap.bars[0]["close"] is None and snap.bars[0]["volume"] == -3


@pytest.mark.parametrize("response, exc", [
    (err(401), AuthError), (err(403), AuthError), (err(409), ConflictError), (err(422), ContractError),
    (err(503), TransientError), (err(429), TransientError),
    (httpx.Response(200, content=b"<html>"), TransientError),
])
def test_get_error_classification(response, exc):
    c, _, _ = client([response])
    with pytest.raises(exc):
        c.get_session()


def test_transport_error_is_transient():
    c, _, _ = client([httpx.ConnectError("refused")])
    with pytest.raises(TransientError):
        c.get_bars(10)


# ------------------------------------------------------------------ posts

def test_post_sends_json_with_bearer_and_returns_receipt():
    c, seen, _ = client([httpx.Response(201, json=RECEIPT)])
    out = c.post_prediction(ENVELOPE, deadline=T0 + timedelta(seconds=60))
    req = seen[0]
    assert req.url == "https://central.example/v1/predictions"
    assert req.headers["content-type"] == "application/json"
    assert req.headers["authorization"] == "Bearer s3cret-token"
    assert json.loads(req.content) == ENVELOPE
    assert out.accepted and out.receipt == RECEIPT and not out.replayed and len(out.attempts) == 1


def test_identical_retry_200_counts_as_accepted_with_original_receipt():
    c, _, _ = client([httpx.Response(200, json=RECEIPT)])
    out = c.post_prediction(ENVELOPE, deadline=None)
    assert out.accepted and out.replayed and out.receipt == RECEIPT


def test_transient_failures_retried_with_identical_bytes_and_logged_per_attempt():
    logged = []
    c, seen, fake = client([err(503), httpx.ConnectTimeout("slow"), httpx.Response(201, json=RECEIPT)])
    out = c.post_prediction(ENVELOPE, deadline=T0 + timedelta(seconds=60), on_attempt=logged.append)
    assert out.accepted and len(seen) == 3
    assert len({r.content for r in seen}) == 1  # never a regenerated payload
    assert [a.http_status for a in logged] == [503, None, 201]
    assert logged[0].error and logged[1].error and logged[2].error is None
    assert logged[2].receipt == RECEIPT and fake.sleeps == [0.5, 1.0]


def test_retry_after_is_honoured():
    c, _, fake = client([err(429, headers={"Retry-After": "3"}), httpx.Response(201, json=RECEIPT)])
    assert c.post_prediction(ENVELOPE, deadline=T0 + timedelta(seconds=60)).accepted
    assert fake.sleeps == [3.0]


def test_no_retry_past_the_deadline():
    c, seen, fake = client([err(429, headers={"Retry-After": "30"})])
    out = c.post_prediction(ENVELOPE, deadline=T0 + timedelta(seconds=20))
    assert not out.accepted and isinstance(out.error, TransientError) and len(seen) == 1
    assert fake.sleeps == []


@pytest.mark.parametrize("status, exc", [(401, AuthError), (403, AuthError), (409, ConflictError),
                                         (422, ContractError), (413, ContractError)])
def test_non_transient_errors_are_not_retried(status, exc):
    c, seen, _ = client([err(status), httpx.Response(201, json=RECEIPT)])
    out = c.post_prediction(ENVELOPE, deadline=T0 + timedelta(seconds=60))
    assert not out.accepted and isinstance(out.error, exc) and len(seen) == 1
    assert out.attempts[0].error.startswith(exc.kind)


def test_success_without_receipt_is_never_accepted():
    c, _, _ = client([httpx.Response(201, json={"status": "ACCEPTED"})])
    out = c.post_prediction(ENVELOPE, deadline=None)
    assert not out.accepted and out.receipt is None


def test_oversized_evidence_is_not_sent():
    c, seen, _ = client([])
    out = c.post_agent_event({"details": {"blob": "x" * MAX_EVIDENCE_BYTES}}, deadline=None)
    assert not out.accepted and out.error.status == 413 and seen == []


def test_nan_cannot_be_serialised():
    c, seen, _ = client([])
    with pytest.raises(ValueError):
        c.post_prediction({"probability_up": float("nan")}, deadline=None)
    assert seen == []


def test_server_clock_offset_used_for_deadlines():
    server_time = "Sat, 05 Dec 2026 10:00:30 GMT"  # server is 30 s ahead of the local clock
    c, _, _ = client([httpx.Response(200, json={"phase": "WAITING"}, headers={"Date": server_time})])
    c.get_session()
    assert c.clock_offset == timedelta(seconds=30)
    assert c.server_now() == T0 + timedelta(seconds=30)


def test_retry_after_http_date():
    assert parse_retry_after("Sat, 05 Dec 2026 10:00:05 GMT", T0) == 5.0
    assert parse_retry_after("garbage", T0) is None and parse_retry_after(None, T0) is None


# ------------------------------------------------------------------ against the local mock

def test_end_to_end_against_mock_with_injected_failures():
    clock = FakeTime()
    cfg = MockConfig(events=2, auto_advance=False)
    app = create_app(cfg, synthetic_frame(n=300, seed=3).round(4).to_dict("records"), clock.now)
    http = TestClient(app, base_url="http://mock")
    c = MarketClient("http://mock", "dev-token", http=http, sleep=clock.sleep, now=clock.now)

    assert c.get_session().phase == "WAITING"
    http.post("/admin/advance")
    s = c.get_session()
    snap = c.get_bars(750)
    assert (snap.session_id, snap.event_id, snap.as_of) == (s.session_id, s.event_id, s.as_of)
    assert json.loads(snap.raw_bytes)["bars"] == snap.bars

    payload = {"schema_version": "1.0", "roll_no": "23I-0652", "session_id": s.session_id,
               "event_id": s.event_id, "symbol": "NVDA", "as_of": s.as_of, "target_date": s.next_session,
               "status": "PREDICTED", "direction": "DOWN", "probability_up": 0.48, "model_version": "nvda-v2",
               "model_sha256": "b" * 64, "trained_through": snap.bars[-2]["date"], "data_sha256": "c" * 64,
               "drift_detected": False, "reason_code": "OK"}
    http.post("/admin/fail-next", json={"statuses": [503, 429]})
    first = c.post_prediction(payload, s.deadline_utc)
    assert first.accepted and [a.http_status for a in first.attempts] == [503, 429, 201]
    again = c.post_prediction(payload, s.deadline_utc)
    assert again.replayed and again.receipt == first.receipt
    conflict = c.post_prediction({**payload, "probability_up": 0.7, "direction": "UP"}, s.deadline_utc)
    assert isinstance(conflict.error, ConflictError)

    ev = {"schema_version": "1.0", "roll_no": "23I-0652", "session_id": s.session_id, "event_id": s.event_id,
          "evidence_id": "evt-0001-drift", "timestamp_utc": "2026-12-05T10:00:15Z", "action": "DRIFT_CHECK",
          "outcome": "NOT_DETECTED", "model_version": "nvda-v2", "details": {"statistic": 0.1}}
    assert c.post_agent_event(ev, deadline=None).http_status == 201

    bad = MarketClient("http://mock", "wrong", http=http, sleep=clock.sleep, now=clock.now)
    with pytest.raises(AuthError):
        bad.get_session()
