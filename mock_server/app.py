"""Local mock of the instructor's central market API (contract v1 + evidence v2). Development only.

Run:  uvicorn mock_server.app:app --port 8080   (or the ``mock-market`` compose profile)

Environment (all optional):
  MOCK_TOKEN=dev-token  MOCK_ROLL_NO=23I-0652  MOCK_SESSION_ID=mock-01
  MOCK_DATASET=/data/nvda.csv   warm-up history served during WAITING
  MOCK_EVENTS=10                number of OPEN events
  MOCK_AUTO_ADVANCE=1           advance phases on the clock (0 = only via POST /admin/advance)
  MOCK_WAITING_SECONDS=20  MOCK_WINDOW_SECONDS=90  MOCK_GAP_SECONDS=10  MOCK_POLL_SECONDS=5
  MOCK_EVIDENCE_GRACE_SECONDS=600   evidence cutoff after FINISHED
  MOCK_SCENARIOS="3:null_close,4:stale_bars,6:vol_shift+volume_shift"   (see market.SCENARIOS)
  MOCK_FLAKY="503:0.1,429:0.05"     random transient failures per request
  MOCK_SEED=7  MOCK_RECORD_DIR=/mock-records   accepted submissions/evidence as JSON Lines

Admin (no auth; never part of the real contract): GET /admin/state, POST /admin/advance,
POST /admin/fail-next {"statuses":[503,429]}, POST /admin/flaky {"503":0.2}.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from mock_server.market import Market, parse_scenarios, read_csv

ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
           "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
ABSTAIN_REASONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
PREDICTION_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
                   "target_date", "status", "direction", "probability_up", "model_version",
                   "model_sha256", "trained_through", "data_sha256", "drift_detected", "reason_code"}
EVIDENCE_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc",
                 "action", "outcome", "model_version", "details"}
MAX_EVIDENCE_BYTES = 64 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _iso(dt: datetime | None) -> str | None:
    return None if dt is None else dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip() or default


@dataclass
class MockConfig:
    token: str = "dev-token"
    roll_no: str = "23I-0652"
    session_id: str = "mock-01"
    events: int = 10
    auto_advance: bool = True
    waiting_seconds: float = 20
    window_seconds: float = 90
    gap_seconds: float = 10
    poll_seconds: float = 5
    evidence_grace_seconds: float = 600
    scenarios: dict = field(default_factory=dict)
    flaky: dict = field(default_factory=dict)
    seed: int = 7
    record_dir: Path | None = None

    @classmethod
    def from_env(cls) -> "MockConfig":
        flaky = {}
        for part in filter(None, _env("MOCK_FLAKY", "").split(",")):
            status, _, rate = part.partition(":")
            flaky[int(status)] = float(rate)
        record = os.environ.get("MOCK_RECORD_DIR", "").strip()
        return cls(token=_env("MOCK_TOKEN", "dev-token"), roll_no=_env("MOCK_ROLL_NO", "23I-0652"),
                   session_id=_env("MOCK_SESSION_ID", "mock-01"), events=int(_env("MOCK_EVENTS", "10")),
                   auto_advance=_env("MOCK_AUTO_ADVANCE", "1") not in {"0", "false", "no"},
                   waiting_seconds=float(_env("MOCK_WAITING_SECONDS", "20")),
                   window_seconds=float(_env("MOCK_WINDOW_SECONDS", "90")),
                   gap_seconds=float(_env("MOCK_GAP_SECONDS", "10")),
                   poll_seconds=float(_env("MOCK_POLL_SECONDS", "5")),
                   evidence_grace_seconds=float(_env("MOCK_EVIDENCE_GRACE_SECONDS", "600")),
                   scenarios=parse_scenarios(_env("MOCK_SCENARIOS", "")), flaky=flaky,
                   seed=int(_env("MOCK_SEED", "7")), record_dir=Path(record) if record else None)


class ApiFailure(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}


class MockSession:
    """Phase machine: WAITING -> (OPEN i -> CLOSED i) for i in 1..N -> FINISHED."""

    def __init__(self, config: MockConfig, history: list[dict],
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.cfg = config
        self.clock = clock
        self.market = Market(history, config.events, config.seed, config.scenarios)
        self.lock = threading.RLock()
        self.rng = random.Random(config.seed)
        # step 0 = WAITING, steps 2i-1 / 2i = OPEN i / CLOSED i, step 2N+1 = FINISHED
        self.step = 0
        self.step_started = clock()
        self.finished_at: datetime | None = None
        self.opened_at: datetime | None = None
        self.predictions: dict[tuple, dict] = {}
        self.evidence: dict[tuple, dict] = {}
        self.stale_served: set[int] = set()
        self.fail_next: list[int] = []
        self.requests = 0

    # ------------------------------------------------------------------ phases

    def _duration(self, step: int) -> float:
        if step == 0:
            return self.cfg.waiting_seconds
        if step >= 2 * self.cfg.events + 1:
            return math.inf
        return self.cfg.window_seconds if step % 2 == 1 else self.cfg.gap_seconds

    def _enter(self, step: int, at: datetime) -> None:
        self.step, self.step_started = step, at
        if step % 2 == 1 and step < 2 * self.cfg.events + 1:
            self.opened_at = at
        if step == 2 * self.cfg.events + 1:
            self.finished_at = at

    def tick(self) -> None:
        if not self.cfg.auto_advance:
            return
        now = self.clock()
        while self.step < 2 * self.cfg.events + 1:
            end = self.step_started + timedelta(seconds=self._duration(self.step))
            if now < end:
                break
            self._enter(self.step + 1, end)

    def advance(self) -> None:
        if self.step < 2 * self.cfg.events + 1:
            self._enter(self.step + 1, self.clock())

    @property
    def phase(self) -> str:
        if self.step == 0:
            return "WAITING"
        if self.step >= 2 * self.cfg.events + 1:
            return "FINISHED"
        return "OPEN" if self.step % 2 == 1 else "CLOSED"

    @property
    def event(self) -> int | None:
        """1-based index of the current (OPEN or CLOSED) event."""
        return (self.step + 1) // 2 if self.phase in {"OPEN", "CLOSED"} else None

    @property
    def released(self) -> int:
        """Number of replay bars visible."""
        if self.phase == "WAITING":
            return 0
        if self.phase == "FINISHED":
            return self.cfg.events + 1
        return self.event

    def event_id(self, i: int) -> str:
        return f"evt-{i:04d}"

    def deadline(self) -> datetime | None:
        if self.event is None or self.opened_at is None:
            return None
        return self.opened_at + timedelta(seconds=self.cfg.window_seconds)

    def evidence_deadline(self) -> datetime | None:
        if self.finished_at is None:
            return None
        return self.finished_at + timedelta(seconds=self.cfg.evidence_grace_seconds)

    # ------------------------------------------------------------------ responses

    def session_body(self) -> dict:
        i = self.event
        body = {"session_id": self.cfg.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                "as_of": None, "next_session": None, "event_id": None, "deadline_utc": None,
                "poll_seconds": self.cfg.poll_seconds,
                "evidence_deadline_utc": _iso(self.evidence_deadline()), "server_time_utc": _iso(self.clock())}
        if i is not None:
            body.update(as_of=self.market.as_of(i), next_session=self.market.next_session(i),
                        event_id=self.event_id(i), deadline_utc=_iso(self.deadline()))
        elif self.phase == "FINISHED":
            body["as_of"] = self.market.final_date()
        return body

    def bars_body(self, limit: int) -> dict:
        i = self.event
        if i is not None and i >= 2 and self.phase == "OPEN" and "stale_bars" in \
                self.cfg.scenarios.get(i, set()) and i not in self.stale_served:
            self.stale_served.add(i)  # the event changed between /session and /bars: serve the old one
            i -= 1
            return {"session_id": self.cfg.session_id, "event_id": self.event_id(i),
                    "as_of": self.market.as_of(i), "bars": self.market.snapshot(i, limit)}
        body = {"session_id": self.cfg.session_id, "event_id": None, "as_of": None,
                "bars": self.market.snapshot(self.released, limit)}
        if i is not None:
            body.update(event_id=self.event_id(i), as_of=self.market.as_of(i))
        elif self.phase == "FINISHED":
            body["as_of"] = self.market.final_date()
        return body

    # ------------------------------------------------------------------ validation

    def check_prediction(self, p: dict) -> None:
        def bad(msg):
            raise ApiFailure(422, "INVALID_PAYLOAD", msg)

        missing, extra = PREDICTION_KEYS - set(p), set(p) - PREDICTION_KEYS
        if missing or extra:
            bad(f"missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
        if p["schema_version"] != "1.0" or p["symbol"] != "NVDA":
            bad("schema_version must be '1.0' and symbol 'NVDA'")
        i = self.event
        if p["as_of"] != self.market.as_of(i) or p["target_date"] != self.market.next_session(i):
            bad("as_of/target_date do not match the event")
        if not isinstance(p["drift_detected"], bool):
            bad("drift_detected must be boolean")
        sha = p["data_sha256"]
        if sha is not None and not (isinstance(sha, str) and _HEX64.match(sha)):
            bad("data_sha256 must be lowercase sha256 hex or null")
        if p["model_sha256"] is not None and not (isinstance(p["model_sha256"], str)
                                                  and _HEX64.match(p["model_sha256"])):
            bad("model_sha256 must be lowercase sha256 hex or null")
        tt = p["trained_through"]
        if tt is not None:
            try:
                if date.fromisoformat(tt) > date.fromisoformat(p["as_of"]):
                    bad("trained_through after as_of")
            except (TypeError, ValueError):
                bad("trained_through must be YYYY-MM-DD")
        if p["status"] == "PREDICTED":
            prob = p["probability_up"]
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob) \
                    or not 0 <= prob <= 1:
                bad("probability_up must be a finite number in [0,1]")
            if p["direction"] != ("UP" if prob > 0.5 else "DOWN"):
                bad("direction inconsistent with probability_up")
            if p["reason_code"] != "OK" or sha is None:
                bad("PREDICTED requires reason_code OK and data_sha256")
            if not isinstance(p["model_version"], str) or p["model_sha256"] is None or tt is None:
                bad("PREDICTED requires model_version, model_sha256 and trained_through")
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None:
                bad("ABSTAINED requires null direction and probability_up")
            if p["reason_code"] not in ABSTAIN_REASONS:
                bad(f"reason_code must be one of {sorted(ABSTAIN_REASONS)}")
            if sha is None and p["reason_code"] != "INVALID_DATA":
                bad("data_sha256 may be null only for INVALID_DATA")
        else:
            bad("status must be PREDICTED or ABSTAINED")

    def check_evidence(self, e: dict) -> None:
        def bad(msg):
            raise ApiFailure(422, "INVALID_PAYLOAD", msg)

        missing, extra = EVIDENCE_KEYS - set(e), set(e) - EVIDENCE_KEYS
        if missing or extra:
            bad(f"missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
        if e["schema_version"] != "1.0":
            bad("schema_version must be '1.0'")
        eid = e["evidence_id"]
        if not isinstance(eid, str) or not 1 <= len(eid) <= 128:
            bad("evidence_id must be a nonempty string of at most 128 characters")
        ts = e["timestamp_utc"]
        if not isinstance(ts, str) or not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)$", ts):
            bad("timestamp_utc must be RFC 3339 UTC")
        if e["action"] not in ACTIONS:
            bad("unknown action")
        if not isinstance(e["outcome"], str) or not e["outcome"]:
            bad("outcome must be a nonempty string")
        if e["model_version"] is not None and not isinstance(e["model_version"], str):
            bad("model_version must be string or null")
        if not isinstance(e["details"], dict):
            bad("details must be an object")
        ev = e["event_id"]
        released = {self.event_id(i) for i in range(1, min(self.released, self.cfg.events) + 1)}
        if ev is not None and ev not in released:
            raise ApiFailure(409, "UNKNOWN_EVENT", "event_id is not a released event of this session")

    # ------------------------------------------------------------------ writes

    def _receipt(self) -> dict:
        return {"receipt_id": uuid.uuid4().hex, "accepted_at": _iso(self.clock()), "status": "ACCEPTED"}

    def _record(self, name: str, item: dict) -> None:
        if self.cfg.record_dir is None:
            return
        self.cfg.record_dir.mkdir(parents=True, exist_ok=True)
        with open(self.cfg.record_dir / name, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    def _identity(self, body: dict) -> None:
        if body.get("roll_no") != self.cfg.roll_no:
            raise ApiFailure(403, "IDENTITY_MISMATCH", "roll_no does not match the credentials")
        if body.get("session_id") != self.cfg.session_id:
            raise ApiFailure(403, "IDENTITY_MISMATCH", "session_id does not match the current session")

    def submit_prediction(self, p: dict) -> tuple[int, dict]:
        self._identity(p)
        key = (p["session_id"], p["roll_no"], p.get("event_id"))
        if key in self.predictions:
            stored = self.predictions[key]
            if stored["payload"] == p:
                return 200, stored["receipt"]
            raise ApiFailure(409, "CONFLICTING_DUPLICATE", "a different record was already accepted")
        i = self.event
        if self.phase != "OPEN" or p.get("event_id") != self.event_id(i) or self.clock() > self.deadline():
            raise ApiFailure(409, "EVENT_CLOSED", "event is not open (closed, stale or unknown)")
        self.check_prediction(p)
        receipt = self._receipt()
        self.predictions[key] = {"payload": p, "receipt": receipt, "event": i}
        self._record("predictions.jsonl", {"payload": p, "receipt": receipt, "truth": self.market.truth(i)})
        return 201, receipt

    def submit_evidence(self, e: dict) -> tuple[int, dict]:
        self._identity(e)
        key = (e["session_id"], e["roll_no"], e.get("evidence_id"))
        if key in self.evidence:
            stored = self.evidence[key]
            if stored["payload"] == e:
                return 200, stored["receipt"]
            raise ApiFailure(409, "CONFLICTING_DUPLICATE", "evidence_id reused with different content")
        cutoff = self.evidence_deadline()
        if cutoff is not None and self.clock() > cutoff:
            raise ApiFailure(409, "EVIDENCE_CLOSED", "evidence cutoff has passed")
        self.check_evidence(e)
        receipt = self._receipt()
        self.evidence[key] = {"payload": e, "receipt": receipt}
        self._record("agent_events.jsonl", {"payload": e, "receipt": receipt})
        return 201, receipt

    def report(self) -> dict:
        rows = []
        for (_, _, event_id), item in sorted(self.predictions.items(), key=lambda kv: kv[1]["event"]):
            p, truth = item["payload"], self.market.truth(item["event"])
            visible = self.released > item["event"]  # truth only once the target bar is out
            rows.append({"event_id": event_id, "status": p["status"], "direction": p["direction"],
                         "probability_up": p["probability_up"], "truth": truth if visible else None,
                         "receipt_id": item["receipt"]["receipt_id"]})
        actions: dict[str, int] = {}
        for item in self.evidence.values():
            actions[item["payload"]["action"]] = actions.get(item["payload"]["action"], 0) + 1
        return {"phase": self.phase, "event_id": None if self.event is None else self.event_id(self.event),
                "events_total": self.cfg.events, "requests": self.requests,
                "scenarios": {str(k): sorted(v) for k, v in self.cfg.scenarios.items()},
                "predictions": rows, "missed": [self.event_id(i) for i in range(1, self.cfg.events + 1)
                                                if self.step > 2 * i - 1 and not any(  # window over
                                                    r["event_id"] == self.event_id(i) for r in rows)],
                "evidence_total": len(self.evidence), "evidence_by_action": actions}


def _error(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error_code": code, "message": message}, status_code=status, headers=headers)


def create_app(config: MockConfig | None = None, history: list[dict] | None = None,
               clock: Callable[[], datetime] | None = None) -> FastAPI:
    config = config or MockConfig.from_env()
    if history is None:
        history = read_csv(Path(_env("MOCK_DATASET", "/data/nvda.csv")))
    session = MockSession(config, history, **({"clock": clock} if clock else {}))
    app = FastAPI(title="NVDA central API mock", docs_url=None, redoc_url=None)
    app.state.session = session

    @app.middleware("http")
    async def contract_middleware(request: Request, call_next):
        if not request.url.path.startswith("/v1/"):
            return await call_next(request)
        with session.lock:
            session.requests += 1
            session.tick()
            auth = request.headers.get("authorization", "")
            if auth != f"Bearer {config.token}":
                return _error(401, "INVALID_CREDENTIALS", "missing or invalid bearer token")
            forced = session.fail_next.pop(0) if session.fail_next else None
            if forced is None:
                for status, rate in config.flaky.items():
                    if session.rng.random() < rate:
                        forced = status
                        break
        if forced is not None:
            headers = {"Retry-After": "1"} if forced == 429 else None
            return _error(forced, "RATE_LIMITED" if forced == 429 else "UNAVAILABLE",
                          "injected transient failure", headers)
        return await call_next(request)

    @app.get("/v1/session")
    def get_session():
        with session.lock:
            return session.session_body()

    @app.get("/v1/bars")
    def get_bars(limit: str = "750"):
        try:
            n = int(limit)
        except ValueError:
            n = 0
        if not 1 <= n <= 1500:
            return _error(422, "INVALID_LIMIT", "limit must be an integer in 1..1500")
        with session.lock:
            return session.bars_body(n)

    async def _json_body(request: Request, max_bytes: int | None = None):
        raw = await request.body()
        if max_bytes is not None and len(raw) > max_bytes:
            raise ApiFailure(413, "PAYLOAD_TOO_LARGE", f"body exceeds {max_bytes} bytes")
        if "application/json" not in request.headers.get("content-type", ""):
            raise ApiFailure(422, "INVALID_CONTENT_TYPE", "Content-Type must be application/json")
        try:
            body = json.loads(raw)
        except ValueError:
            raise ApiFailure(422, "INVALID_JSON", "body is not valid JSON") from None
        if not isinstance(body, dict):
            raise ApiFailure(422, "INVALID_PAYLOAD", "body must be a JSON object")
        return body

    @app.post("/v1/predictions")
    async def post_prediction(request: Request):
        try:
            body = await _json_body(request)
            with session.lock:
                status, receipt = session.submit_prediction(body)
        except ApiFailure as f:
            return _error(f.status, f.code, f.message, f.headers)
        return JSONResponse(receipt, status_code=status)

    @app.post("/v1/agent-events")
    async def post_agent_event(request: Request):
        try:
            body = await _json_body(request, MAX_EVIDENCE_BYTES)
            with session.lock:
                status, receipt = session.submit_evidence(body)
        except ApiFailure as f:
            return _error(f.status, f.code, f.message, f.headers)
        return JSONResponse(receipt, status_code=status)

    @app.get("/admin/state")
    def admin_state():
        with session.lock:
            session.tick()
            return session.report()

    @app.post("/admin/advance")
    def admin_advance():
        with session.lock:
            session.advance()
            return session.session_body()

    @app.post("/admin/fail-next")
    async def admin_fail_next(request: Request):
        body = await request.json()
        with session.lock:
            session.fail_next.extend(int(s) for s in body.get("statuses", []))
            return {"pending": session.fail_next}

    @app.post("/admin/flaky")
    async def admin_flaky(request: Request):
        body = await request.json()
        with session.lock:
            config.flaky = {int(k): float(v) for k, v in body.items()}
            return {"flaky": config.flaky}

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app


def __getattr__(name: str):  # lazy so importing the module in tests does not read /data/nvda.csv
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
