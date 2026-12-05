"""HTTP client for the instructor's central market API (integration contract v1 + evidence v2).

Responsibilities kept here, and only here:
* bearer token on every request, JSON content type on POST, base URL without ``/v1``;
* raw response bytes are kept so the agent can archive the snapshot exactly as received;
* error classification from the contract (401/403 config, 409 conflict/stale, 413/422 contract,
  429/503/5xx/transport transient);
* bounded retries of the *same serialised bytes* within a deadline, honouring ``Retry-After``;
* server time is authoritative: the offset to the server ``Date`` header is tracked and deadlines are
  compared against estimated server time.

The client never decides anything about predictions. It is constructed only in replay mode
(``MarketClient.from_settings`` refuses offline mode), so offline runs cannot reach a central URL.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable

import httpx

from nvda.config import ConfigError, Settings

MAX_EVIDENCE_BYTES = 64 * 1024
DEFAULT_TIMEOUT = 10.0
# Never start a retry so close to the deadline that the request cannot complete in time.
DEADLINE_MARGIN = timedelta(seconds=1)
BACKOFF_INITIAL = 0.5
BACKOFF_MAX = 8.0


# --------------------------------------------------------------------------- errors

class ApiError(Exception):
    """A request that did not produce an accepted response."""

    kind = "ERROR"
    retryable = False

    def __init__(self, message: str, status: int | None = None, error_code: str | None = None,
                 retry_after: float | None = None, body: Any = None):
        super().__init__(message)
        self.status = status
        self.error_code = error_code
        self.retry_after = retry_after
        self.body = body

    def describe(self) -> str:
        status = "transport" if self.status is None else str(self.status)
        code = f" {self.error_code}" if self.error_code else ""
        return f"{self.kind} [{status}{code}] {self}"


class AuthError(ApiError):
    """401/403: credentials or identity are wrong. A configuration problem; never retried blindly."""
    kind = "AUTH"


class ConflictError(ApiError):
    """409: closed/stale event or a conflicting duplicate. Not retried."""
    kind = "CONFLICT"


class ContractError(ApiError):
    """413/422 and other client errors: our request does not satisfy the contract. Not retried."""
    kind = "CONTRACT"


class TransientError(ApiError):
    """429/503/5xx, transport failures and unparseable responses: safe to retry within a deadline."""
    kind = "TRANSIENT"
    retryable = True


# --------------------------------------------------------------------------- results

@dataclass(frozen=True)
class SessionInfo:
    session_id: str | None
    symbol: str | None
    mode: str | None
    phase: str | None
    as_of: str | None
    next_session: str | None
    event_id: str | None
    deadline_utc: datetime | None
    poll_seconds: float | None
    evidence_deadline_utc: datetime | None
    raw: dict = field(repr=False, default_factory=dict)


@dataclass(frozen=True)
class BarsSnapshot:
    session_id: str | None
    event_id: str | None
    as_of: str | None
    bars: list
    raw_bytes: bytes = field(repr=False)


@dataclass
class Attempt:
    """One HTTP attempt of a POST; becomes one line of predictions.jsonl / agent_receipts.jsonl."""
    attempt_no: int
    timestamp_utc: str
    http_status: int | None
    receipt: dict | None
    error: str | None


@dataclass
class PostOutcome:
    accepted: bool
    http_status: int | None
    receipt: dict | None
    error: ApiError | None
    attempts: list[Attempt]

    @property
    def replayed(self) -> bool:
        """True when the server answered 200: an identical retry returning the original receipt."""
        return self.accepted and self.http_status == 200


# --------------------------------------------------------------------------- helpers

def parse_utc(value: Any) -> datetime | None:
    """RFC 3339 UTC timestamp -> aware datetime; None for null/invalid values."""
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def parse_retry_after(value: str | None, now: datetime) -> float | None:
    """Retry-After as delta-seconds or HTTP-date -> seconds to wait (>= 0)."""
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - now).total_seconds())


def serialize(payload: dict) -> bytes:
    """Deterministic UTF-8 JSON. Computed once per envelope so every retry sends identical bytes."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _error_from_response(resp: httpx.Response, retry_after: float | None) -> ApiError:
    try:
        body = resp.json()
    except ValueError:
        body = None
    code = body.get("error_code") if isinstance(body, dict) else None
    message = body.get("message") if isinstance(body, dict) else None
    message = str(message or resp.reason_phrase or "error")
    status = resp.status_code
    if status in (401, 403):
        cls = AuthError
    elif status == 409:
        cls = ConflictError
    elif status in (429, 503) or status >= 500:
        cls = TransientError
    else:  # 400, 404, 413, 422 ...: our request is wrong
        cls = ContractError
    return cls(message, status=status, error_code=code, retry_after=retry_after, body=body)


# --------------------------------------------------------------------------- client

class MarketClient:
    def __init__(self, base_url: str, token: str, *, timeout: float = DEFAULT_TIMEOUT,
                 http: httpx.Client | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        if not base_url or not token:
            raise ConfigError("MARKET_API_URL and MARKET_API_TOKEN are required for the central API.")
        base_url = base_url.rstrip("/")
        if base_url.endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL without /v1.")
        self.base_url = base_url
        self._token = token
        self._http = http or httpx.Client(timeout=timeout)
        self._sleep = sleep
        self._now = now
        self.clock_offset = timedelta(0)  # server time - local time, from the Date header

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs) -> "MarketClient":
        if not settings.is_replay:
            raise ConfigError("The central API client is only available in replay mode.")
        missing = settings.missing_replay_settings()
        if missing:
            raise ConfigError("Replay mode requires: " + ", ".join(missing))
        return cls(settings.market_api_url, settings.market_api_token, **kwargs)

    def __repr__(self) -> str:  # never show the token
        return f"MarketClient(base_url={self.base_url!r})"

    def close(self) -> None:
        self._http.close()

    # ----------------------------------------------------------------- time

    def server_now(self) -> datetime:
        return self._now() + self.clock_offset

    def _track_clock(self, resp: httpx.Response) -> None:
        date = resp.headers.get("date")
        if not date:
            return
        try:
            server = parsedate_to_datetime(date)
        except (TypeError, ValueError):
            return
        if server.tzinfo is None:
            server = server.replace(tzinfo=timezone.utc)
        # Date has one-second resolution: only adopt offsets larger than that granularity.
        offset = server - self._now()
        self.clock_offset = offset if abs(offset) > timedelta(seconds=1) else timedelta(0)

    # ----------------------------------------------------------------- transport

    def _request(self, method: str, path: str, *, params: dict | None = None,
                 content: bytes | None = None) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json"}
        if content is not None:
            headers["Content-Type"] = "application/json"
        try:
            resp = self._http.request(method, self.base_url + path, params=params, content=content,
                                      headers=headers)
        except httpx.HTTPError as exc:  # timeouts, connection errors, protocol errors
            raise TransientError(f"{type(exc).__name__}: {exc}") from None
        self._track_clock(resp)
        if resp.is_success:
            return resp
        raise _error_from_response(resp, parse_retry_after(resp.headers.get("retry-after"),
                                                           self.server_now()))

    def _get_json(self, path: str, params: dict | None = None) -> tuple[dict, bytes]:
        resp = self._request("GET", path, params=params)
        raw = resp.content
        try:
            body = json.loads(raw)
        except ValueError:
            raise TransientError(f"GET {path}: response is not JSON", status=resp.status_code) from None
        if not isinstance(body, dict):
            raise TransientError(f"GET {path}: response is not a JSON object", status=resp.status_code)
        return body, raw

    # ----------------------------------------------------------------- reads (single attempt)

    def get_session(self) -> SessionInfo:
        """One poll of GET /v1/session. Transient errors raise; the caller re-polls on its schedule."""
        body, _ = self._get_json("/v1/session")
        poll = body.get("poll_seconds")
        poll = float(poll) if isinstance(poll, (int, float)) and not isinstance(poll, bool) and poll > 0 else None
        return SessionInfo(
            session_id=body.get("session_id"), symbol=body.get("symbol"), mode=body.get("mode"),
            phase=body.get("phase"), as_of=body.get("as_of"), next_session=body.get("next_session"),
            event_id=body.get("event_id"), deadline_utc=parse_utc(body.get("deadline_utc")),
            poll_seconds=poll, evidence_deadline_utc=parse_utc(body.get("evidence_deadline_utc")),
            raw=body)

    def get_bars(self, limit: int) -> BarsSnapshot:
        """GET /v1/bars?limit=N. Bars are returned untouched (they may be malformed on purpose)."""
        body, raw = self._get_json("/v1/bars", params={"limit": int(limit)})
        bars = body.get("bars")
        if not isinstance(bars, list):
            raise TransientError("GET /v1/bars: 'bars' is not a list")
        return BarsSnapshot(session_id=body.get("session_id"), event_id=body.get("event_id"),
                            as_of=body.get("as_of"), bars=bars, raw_bytes=raw)

    # ----------------------------------------------------------------- writes (retried)

    def post_prediction(self, envelope: dict, deadline: datetime | None,
                        on_attempt: Callable[[Attempt], None] | None = None) -> PostOutcome:
        return self._post_with_retry("/v1/predictions", serialize(envelope), deadline, on_attempt)

    def post_agent_event(self, envelope: dict, deadline: datetime | None,
                         on_attempt: Callable[[Attempt], None] | None = None) -> PostOutcome:
        body = serialize(envelope)
        if len(body) > MAX_EVIDENCE_BYTES:  # fail locally rather than spend a request on a 413
            err = ContractError(f"evidence envelope is {len(body)} bytes (max {MAX_EVIDENCE_BYTES})",
                                status=413, error_code="PAYLOAD_TOO_LARGE")
            return PostOutcome(False, None, None, err, [])
        return self._post_with_retry("/v1/agent-events", body, deadline, on_attempt)

    def _post_with_retry(self, path: str, body: bytes, deadline: datetime | None,
                         on_attempt: Callable[[Attempt], None] | None) -> PostOutcome:
        """POST the same bytes until accepted, a non-retryable error, or the deadline.

        ``deadline=None`` means a single attempt (the caller owns any later retry).
        """
        attempts: list[Attempt] = []
        backoff = BACKOFF_INITIAL
        while True:
            status, receipt, error = None, None, None
            try:
                resp = self._request("POST", path, content=body)
                status = resp.status_code
                try:
                    receipt = resp.json()
                except ValueError:
                    receipt = None
                if not (isinstance(receipt, dict) and receipt.get("receipt_id")):
                    # Never treat a response without a receipt as accepted.
                    error = TransientError(f"POST {path}: {status} without a receipt", status=status)
                    receipt = receipt if isinstance(receipt, dict) else None
            except ApiError as exc:
                status, error = exc.status, exc
                receipt = exc.body if isinstance(exc.body, dict) else None

            attempt = Attempt(len(attempts) + 1, _iso(self._now()), status,
                              receipt if error is None else None,
                              None if error is None else error.describe())
            attempts.append(attempt)
            if on_attempt is not None:
                on_attempt(attempt)

            if error is None:
                return PostOutcome(True, status, receipt, None, attempts)
            if not error.retryable or deadline is None:
                return PostOutcome(False, status, None, error, attempts)

            wait = error.retry_after if error.retry_after is not None else backoff
            backoff = min(backoff * 2, BACKOFF_MAX)
            if self.server_now() + timedelta(seconds=wait) + DEADLINE_MARGIN >= deadline:
                return PostOutcome(False, status, None, error, attempts)
            self._sleep(wait)
