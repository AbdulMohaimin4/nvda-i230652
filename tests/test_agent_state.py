"""Durable agent state and the evidence outbox."""
import json
from datetime import timedelta

import httpx

from nvda.agent.client import MarketClient
from nvda.agent.outbox import EvidenceOutbox, fit_size, json_safe
from nvda.agent.state import ACCEPTED, EXPIRED, FAILED, PENDING, AgentState
from nvda.evidence import EvidenceLog
from tests.test_api_client import RECEIPT, T0, FakeTime


def test_submission_persisted_once_and_survives_restart(tmp_path):
    db = tmp_path / "state.db"
    st = AgentState(db)
    env = {"event_id": "evt-1", "probability_up": 0.53}
    assert st.save_submission("s", "evt-1", env, None)
    assert not st.save_submission("s", "evt-1", {"event_id": "evt-1", "probability_up": 0.9}, None)
    assert st.next_attempt_no("s", "evt-1") == 1 and st.next_attempt_no("s", "evt-1") == 2
    st.close()
    st = AgentState(db)
    sub = st.get_submission("s", "evt-1")
    assert sub["envelope"] == env and sub["status"] == PENDING and sub["attempts"] == 2
    assert [p["event_id"] for p in st.pending_submissions("s")] == ["evt-1"]
    st.finish_submission("s", "evt-1", ACCEPTED, 201, RECEIPT, None, 0.4)
    assert st.get_submission("s", "evt-1")["receipt"] == RECEIPT and st.pending_submissions("s") == []
    assert st.accepted_counts() == {"PREDICTED": 0, "ABSTAINED": 0, None: 1}


def test_labels_settle_and_filter_by_model(tmp_path):
    st = AgentState(tmp_path / "state.db")
    st.record_label("s", "e1", "2018-02-08", "2018-02-09", "nvda-v1", 0.6, 0.6, 0.55, "nvda-v1")
    st.record_label("s", "e2", "2018-02-09", "2018-02-12", "nvda-v2", 0.4, 0.4, 0.55, "nvda-v2")
    assert len(st.unsettled_labels()) == 2 and st.matured() == []
    st.settle_label("s", "e1", 1)
    st.settle_label("s", "e1", 0)  # settled labels never change
    assert st.matured()[0]["y"] == 1 and st.matured("nvda-v2") == []


def test_counters_and_kv_persist(tmp_path):
    st = AgentState(tmp_path / "state.db")
    st.incr("validation_failures_total")
    st.incr("validation_failures_total")
    st.set("last_event_id", "evt-3")
    st = AgentState(tmp_path / "state.db")
    assert st.counter("validation_failures_total") == 2 and st.get("last_event_id") == "evt-3"
    assert st.counter("unknown") == 0 and st.get("missing", "d") == "d"


def test_json_safe_and_size_limit():
    import numpy as np
    assert json_safe({"a": np.float64(0.5), "b": np.int64(3), "c": float("nan"), "d": np.bool_(True)}) == \
        {"a": 0.5, "b": 3, "c": None, "d": True}
    env = {"evidence_id": "e-1", "details": {"small": 1, "big": "x" * 70_000}}
    out = fit_size(env)
    assert out["details"]["truncated"] and out["details"]["small"] == 1 and "big" in out["details"]["omitted_keys"]
    assert len(json.dumps(out)) < 64 * 1024


def outbox_with(responses, tmp_path, fake=None):
    fake = fake or FakeTime()
    queue = list(responses)
    http = httpx.Client(transport=httpx.MockTransport(lambda req: queue.pop(0)))
    client = MarketClient("http://central", "t", http=http, sleep=fake.sleep, now=fake.now)
    st = AgentState(tmp_path / "state.db")
    ev = EvidenceLog(tmp_path / "ev", "23I-0652", "s")
    ob = EvidenceOutbox(st, client, ev)
    ev.central_hook = ob.enqueue
    return ob, st, ev, fake


def test_outbox_retries_transient_and_records_every_attempt(tmp_path):
    ob, st, ev, _ = outbox_with([httpx.Response(503, json={"error_code": "U", "message": "m"}),
                                 httpx.Response(201, json=RECEIPT)], tmp_path)
    ev.event("DRIFT_CHECK", "NOT_DETECTED", {"statistic": 0.1}, "evt-1", "nvda-v2")
    assert ob.send_pending()["transient"] and st.outbox_counts() == {PENDING: 1}
    assert ob.send_pending()["sent"] == 1 and st.outbox_counts() == {ACCEPTED: 1}
    lines = [json.loads(x) for x in (tmp_path / "ev" / "agent_receipts.jsonl").read_text().splitlines()]
    assert [x["http_status"] for x in lines] == [503, 201]
    assert set(lines[1]) == {"timestamp_utc", "payload", "http_status", "receipt", "error"}
    assert lines[1]["receipt"] == RECEIPT and lines[0]["payload"] == lines[1]["payload"]


def test_outbox_does_not_resend_rejected_evidence(tmp_path):
    ob, st, ev, _ = outbox_with([httpx.Response(422, json={"error_code": "X", "message": "bad"})], tmp_path)
    ev.event("TRAIN", "SUCCEEDED", {}, None, None)
    assert ob.send_pending()["failed"] == 1
    assert st.outbox_counts() == {FAILED: 1} and ob.send_pending()["sent"] == 0


def test_outbox_expires_after_evidence_cutoff(tmp_path):
    ob, st, ev, fake = outbox_with([], tmp_path)
    ev.event("TRAIN", "SUCCEEDED", {}, None, None)
    ob.set_deadline(T0 + timedelta(seconds=10))
    fake.sleep(11)
    assert ob.send_pending()["expired"] == 1 and st.outbox_counts() == {EXPIRED: 1}
