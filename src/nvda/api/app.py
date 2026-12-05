"""Student REST API on port 8000 (local inspection) + the connection setup page.

| Endpoint                 | Response |
|--------------------------|----------|
| GET /health              | 200 ``{status:"ok", roll_no}`` while the process is alive |
| GET /ready               | 200/503 ``{ready, model_version}``: a model (production or baseline fallback) is loaded and the configuration is usable |
| GET /prediction/latest   | last attempted prediction envelope (offline: the local prediction), 404 before the first one |
| GET /agent/status        | ``{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id}`` |
| GET /metrics             | Prometheus text exposition (see ``nvda.api.metrics``) |
| GET /                    | status page; opens the connection modal when the replay connection is missing or rejected |
| GET /setup/connection    | connection summary for the page (never the token) |
| POST /setup/connection   | ``{market_api_url, market_api_token, session_id}``: check, save, switch the agent |
| DELETE /setup/connection | forget the saved connection and use the ``.env`` values again |

``state`` and ``last_action`` strings are documented in ``nvda.agent.loop``. The agent runs in a thread
started by the app lifespan, so ``docker compose up`` alone starts listening; the page is optional.
"""
from __future__ import annotations

import logging
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel

from nvda.api.metrics import build_registry, render
from nvda.api.supervisor import AgentSupervisor, SetupError
from nvda.config import ConfigError, load_settings

log = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("page.html")


class ConnectionIn(BaseModel):
    market_api_url: str = ""
    market_api_token: str = ""
    session_id: str = ""


def default_supervisor() -> AgentSupervisor:
    try:
        settings = load_settings()
    except ConfigError as exc:
        log.error("configuration error: %s", exc)
        return AgentSupervisor(None, settings_error=str(exc))
    return AgentSupervisor(settings)


def create_app(supervisor: AgentSupervisor | None = None) -> FastAPI:
    holder: dict = {"sup": supervisor}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if holder["sup"] is None:
            holder["sup"] = default_supervisor()
        app.state.supervisor = holder["sup"]
        app.state.metrics = build_registry(holder["sup"])
        holder["sup"].start()
        try:
            yield
        finally:
            holder["sup"].stop()

    app = FastAPI(title="NVDA direction agent", lifespan=lifespan)

    def sup() -> AgentSupervisor:
        return app.state.supervisor

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": sup().roll_no}

    @app.get("/ready")
    def ready():
        agent = sup().agent
        handle = agent.serving() if agent is not None else None
        ok = agent is not None and agent.ready()
        body = {"ready": ok, "model_version": handle.version if handle is not None else None}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def prediction_latest():
        agent = sup().agent
        env = agent.latest_prediction() if agent is not None else None
        if not env:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "No prediction attempted yet."},
                                status_code=404)
        return env

    @app.get("/agent/status")
    def agent_status():
        agent = sup().agent
        if agent is None:
            return {"roll_no": sup().roll_no, "last_event_id": None, "state": "CONFIG_ERROR",
                    "last_action": None, "model_version": None, "drift_detected": None, "last_receipt_id": None}
        return agent.status()

    @app.get("/metrics")
    def metrics():
        for attempt in range(2):  # a scrape racing a connection switch may hit the old, closed database once
            try:
                return Response(render(app.state.metrics), media_type=CONTENT_TYPE_LATEST)
            except sqlite3.ProgrammingError:
                if attempt:
                    raise

    @app.get("/", response_class=HTMLResponse)
    def page():
        return HTMLResponse(PAGE.read_text())

    @app.get("/setup/connection")
    def connection_view():
        return sup().view()

    def setup_error(exc: SetupError) -> JSONResponse:
        return JSONResponse({"error_code": exc.error_code, "message": exc.message}, status_code=exc.status)

    @app.post("/setup/connection")
    def connection_set(body: ConnectionIn):
        try:
            return sup().configure(body.market_api_url, body.market_api_token, body.session_id)
        except SetupError as exc:
            return setup_error(exc)

    @app.delete("/setup/connection")
    def connection_reset():
        try:
            return sup().reset()
        except SetupError as exc:
            return setup_error(exc)

    return app


app = create_app()
