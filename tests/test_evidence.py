"""Evidence logs: JSON Lines, required fields, no secrets."""
import json

from nvda.evidence import EvidenceLog, redact

REQUIRED = {"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome", "model_version", "details"}
CENTRAL = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
           "outcome", "model_version", "details"}


def test_agent_event_has_required_fields_and_central_envelope(tmp_path):
    sent = []
    ev = EvidenceLog(tmp_path, "0012", "demo-01")
    ev.central_hook = sent.append
    eid = ev.event("DRIFT_CHECK", "NOT_DETECTED", {"statistic": 0.1, "threshold": 0.4}, "evt-1", "nvda-v2")
    line = json.loads((tmp_path / "agent_events.jsonl").read_text().splitlines()[0])
    assert REQUIRED <= set(line) and line["roll_no"] == "0012"
    assert set(sent[0]) == CENTRAL and sent[0]["evidence_id"] == eid and len(eid) <= 128
    assert sent[0]["schema_version"] == "1.0"


def test_offline_events_not_sent_centrally(tmp_path):
    ev = EvidenceLog(tmp_path, "23I-0652", None)
    ev.event("TRAIN", "SUCCEEDED", {})
    assert ev.central_hook is None


def test_secrets_redacted():
    text = "Authorization: Bearer abc.def-123 url https://hooks.slack.com/services/T0/B1/xyz"
    out = redact(text)
    assert "abc.def-123" not in out and "T0/B1/xyz" not in out


def test_one_json_object_per_line(tmp_path):
    ev = EvidenceLog(tmp_path, "23I-0652", None)
    for i in range(3):
        ev.event("PREDICT", "OK", {"i": i, "note": "multi\nline"})
    lines = (tmp_path / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and all(json.loads(x) for x in lines)
