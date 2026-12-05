"""Runtime configuration from environment variables.

Only connection/infrastructure settings live here. Decision criteria (validation, drift,
retraining, quality gate) are frozen in ``nvda.policy``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(RuntimeError):
    """Raised when the configuration cannot be used safely (e.g. replay without credentials)."""


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str = field(repr=False)
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    models_path: Path
    mlflow_tracking_uri: str
    slack_webhook_configured: bool
    raw_overrides: dict = field(default_factory=dict)
    dataset_fallback: Path | None = None   # copy baked into the image (same DVC md5), see Dockerfile

    @property
    def dataset_file(self) -> Path:
        """DATASET_PATH, or the image's packaged copy of the same DVC version if nothing is mounted there."""
        if not self.dataset_path.exists() and self.dataset_fallback is not None and self.dataset_fallback.exists():
            return self.dataset_fallback
        return self.dataset_path

    @property
    def is_replay(self) -> bool:
        return self.data_mode == "replay"

    @property
    def state_db(self) -> Path:
        return self.evidence_path / "state.db"

    def missing_replay_settings(self) -> list[str]:
        missing = []
        if not self.market_api_url:
            missing.append("MARKET_API_URL")
        if not self.market_api_token:
            missing.append("MARKET_API_TOKEN")
        if not self.session_id:
            missing.append("SESSION_ID")
        return missing


def load_settings() -> Settings:
    roll_no = _env("ROLL_NO")
    if not roll_no:
        raise ConfigError("ROLL_NO is required (string, leading zeros preserved).")

    data_mode = _env("DATA_MODE", "offline").lower()
    if data_mode not in {"offline", "replay"}:
        raise ConfigError(f"DATA_MODE must be 'offline' or 'replay', got {data_mode!r}.")

    try:
        poll_seconds = float(_env("POLL_SECONDS", "5") or "5")
    except ValueError as exc:
        raise ConfigError("POLL_SECONDS must be a positive number.") from exc
    if poll_seconds <= 0:
        raise ConfigError("POLL_SECONDS must be positive.")

    try:
        bars_limit = int(_env("BARS_LIMIT", "750") or "750")
    except ValueError as exc:
        raise ConfigError("BARS_LIMIT must be an integer in 1..1500.") from exc
    if not 1 <= bars_limit <= 1500:
        raise ConfigError("BARS_LIMIT must be an integer in 1..1500.")

    url = _env("MARKET_API_URL").rstrip("/")
    if url.endswith("/v1"):
        raise ConfigError("MARKET_API_URL must be the base URL without /v1.")

    overrides = {
        key: _env(key)
        for key in ("DRIFT_RECENT_WINDOW", "DRIFT_REFERENCE_WINDOW", "DRIFT_ALPHA", "PERF_WINDOW")
        if _env(key)
    }

    return Settings(
        roll_no=roll_no,
        data_mode=data_mode,
        dataset_path=Path(_env("DATASET_PATH", "/data/nvda.csv")),
        market_api_url=url,
        market_api_token=_env("MARKET_API_TOKEN"),
        session_id=_env("SESSION_ID"),
        poll_seconds=poll_seconds,
        bars_limit=bars_limit,
        evidence_path=Path(_env("EVIDENCE_PATH", "/evidence")),
        models_path=Path(_env("MODELS_PATH", "/models")),
        mlflow_tracking_uri=_env("MLFLOW_TRACKING_URI"),
        slack_webhook_configured=bool(_env("SLACK_WEBHOOK_URL")),
        raw_overrides=overrides,
        dataset_fallback=Path(_env("DATASET_FALLBACK")) if _env("DATASET_FALLBACK") else None,
    )
