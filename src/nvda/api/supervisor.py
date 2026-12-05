"""Owns the running agent for the API process and swaps it when the connection changes.

A connection change never edits a running agent in place: the old agent is stopped completely (poll loop,
evidence outbox, background retrain) and its databases closed, then a new Agent is built on the same
EVIDENCE_PATH / MODELS_PATH with the new connection. All durable state (submissions, labels, counters,
outbox, history, registry) lives on disk, so the new agent continues exactly where the old one stopped.
"""
from __future__ import annotations

import os
import threading
from typing import Callable

from nvda.agent.client import ApiError, AuthError, MarketClient
from nvda.agent.loop import Agent
from nvda.api.connection import ConnectionStore, apply_saved, normalize_url
from nvda.config import ConfigError, Settings

# agent states in which the page opens the connection modal by itself
NEEDS_SETUP = {"CONFIG_ERROR", "AUTH_ERROR", "SESSION_MISMATCH"}
PROBE_TIMEOUT = 10.0


class SetupError(Exception):
    def __init__(self, status: int, error_code: str, message: str):
        super().__init__(message)
        self.status, self.error_code, self.message = status, error_code, message


class AgentSupervisor:
    def __init__(self, settings: Settings | None, *, settings_error: str | None = None,
                 agent_factory: Callable[[Settings], Agent] | None = None,
                 client_factory: Callable[[str, str], MarketClient] | None = None, autostart: bool = True):
        self.env_settings = settings
        self.settings_error = settings_error
        self.agent_factory = agent_factory or (lambda s: Agent(s))
        self.client_factory = client_factory or (lambda url, token: MarketClient(url, token,
                                                                                 timeout=PROBE_TIMEOUT))
        self.autostart = autostart
        self.store = ConnectionStore(settings.evidence_path) if settings is not None else None
        self.settings: Settings | None = settings
        self.agent: Agent | None = None
        self.source: str | None = None   # where the live connection came from: "env" or "saved"
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self.env_settings is None:
            return
        saved = self.store.load() if self.env_settings.is_replay else None
        self._launch(apply_saved(self.env_settings, saved), "saved" if saved else "env")

    def stop(self) -> None:
        if self.agent is not None:
            self.agent.stop()

    def _launch(self, settings: Settings, source: str) -> None:
        agent = self.agent_factory(settings)
        self.agent, self.settings, self.source = agent, settings, source
        if self.autostart:
            agent.start()

    def _swap(self, settings: Settings, source: str) -> None:
        old = self.agent
        if old is not None and not old.close():
            raise SetupError(409, "AGENT_BUSY", "The agent is still finishing its current step. "
                                                "Try again in a few seconds.")
        self._launch(settings, source)

    # ------------------------------------------------------------------ read side

    @property
    def roll_no(self) -> str | None:
        if self.env_settings is not None:
            return self.env_settings.roll_no
        return os.environ.get("ROLL_NO", "").strip() or None

    @property
    def replay(self) -> bool:
        return self.env_settings is not None and self.env_settings.is_replay

    def view(self) -> dict:
        """What the setup page shows. Never contains the token."""
        agent, s, env = self.agent, self.settings, self.env_settings
        state = agent.status_state if agent else "CONFIG_ERROR"
        error = self.settings_error or (agent.config_error or agent.last_error if agent else None)
        return {
            "roll_no": self.roll_no,
            "data_mode": env.data_mode if env else None,
            "state": state,
            "error": error,
            "setup_enabled": self.replay,
            "needs_setup": self.replay and state in NEEDS_SETUP,
            "source": self.source,
            "market_api_url": s.market_api_url if s else None,
            "session_id": s.session_id if s else None,
            "token_set": bool(s and s.market_api_token),
            "env_provides": {"market_api_url": bool(env and env.market_api_url),
                             "market_api_token": bool(env and env.market_api_token),
                             "session_id": bool(env and env.session_id)},
            "saved_connection": bool(self.store and self.store.load()),
        }

    # ------------------------------------------------------------------ write side

    def configure(self, url: str, token: str, session_id: str) -> dict:
        """Check the connection against the central API, save it and switch the agent to it."""
        if not self.replay:
            raise SetupError(409, "NOT_REPLAY", "The deployment runs with DATA_MODE=offline, which never contacts "
                                                "the central API. Set DATA_MODE=replay in .env and restart.")
        try:
            url = normalize_url(url)
        except ConfigError as exc:
            raise SetupError(422, "INVALID_URL", str(exc)) from exc
        token = (token or "").strip() or self.settings.market_api_token   # blank keeps the current token
        session_id = (session_id or "").strip() or self.settings.session_id
        if not token:
            raise SetupError(422, "TOKEN_REQUIRED", "The API token is required.")
        if not session_id:
            raise SetupError(422, "SESSION_REQUIRED", "The session ID is required.")

        try:
            info = self.client_factory(url, token).get_session()
        except AuthError as exc:
            raise SetupError(401, "TOKEN_REJECTED", f"The central API rejected the token ({exc.describe()}).") \
                from exc
        except ApiError as exc:
            raise SetupError(502, "UNREACHABLE", f"Could not reach the central API at {url}: {exc.describe()}") \
                from exc
        if info.session_id != session_id:
            raise SetupError(409, "SESSION_MISMATCH", f"The central API reports session {info.session_id!r}, "
                                                      f"not {session_id!r}. Check the session ID.")

        with self._lock:
            saved = self.store.save(url, token, session_id)
            self._swap(apply_saved(self.env_settings, saved), "saved")
        return {**self.view(), "checked": {"session_id": info.session_id, "phase": info.phase}}

    def reset(self) -> dict:
        """Forget the saved connection and go back to the .env values."""
        if not self.replay:
            raise SetupError(409, "NOT_REPLAY", "Nothing to reset: the deployment runs offline.")
        with self._lock:
            self._swap(self.env_settings, "env")
            self.store.clear()
        return self.view()
