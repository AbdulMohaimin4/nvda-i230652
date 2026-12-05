"""Central API connection given through the setup page instead of ``.env``.

The instructor may paste the connection (base URL, token, session ID) into the page served on port 8000.
The values are checked against the central API, then saved in ``<EVIDENCE_PATH>/connection.json``
(file mode 600, never committed, never exported as evidence, token never shown again). On restart the
saved values win over ``.env`` until the page's "use .env values" button deletes the file.

Only connection settings can be changed here. Decision criteria stay frozen in ``nvda.policy``.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

from nvda.config import ConfigError, Settings
from nvda.evidence import utcnow

FILE_NAME = "connection.json"
FIELDS = ("market_api_url", "market_api_token", "session_id")


def normalize_url(url: str) -> str:
    """Base URL as the contract wants it: http(s), no trailing slash, no ``/v1``."""
    url = (url or "").strip().rstrip("/")
    if not url:
        raise ConfigError("The API URL is required.")
    if not url.startswith(("http://", "https://")):
        raise ConfigError("The API URL must start with http:// or https://.")
    if url.endswith("/v1"):
        raise ConfigError("Give the base URL without /v1 (the agent adds /v1/... itself).")
    return url


class ConnectionStore:
    def __init__(self, evidence_path: Path):
        self.path = Path(evidence_path) / FILE_NAME

    def load(self) -> dict | None:
        """Saved values, or None if there are none or the file is unreadable (then .env applies)."""
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or not all(isinstance(data.get(k), str) and data[k] for k in FIELDS):
            return None
        return data

    def save(self, url: str, token: str, session_id: str) -> dict:
        data = {"market_api_url": url, "market_api_token": token, "session_id": session_id,
                "saved_at": utcnow()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh)
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.path)
        return data

    def clear(self) -> bool:
        try:
            self.path.unlink()
        except FileNotFoundError:
            return False
        return True


def apply_saved(settings: Settings, saved: dict | None) -> Settings:
    """Settings with the saved connection on top (replay mode only; offline never connects)."""
    if saved is None or not settings.is_replay:
        return settings
    return replace(settings, market_api_url=saved["market_api_url"],
                   market_api_token=saved["market_api_token"], session_id=saved["session_id"])
