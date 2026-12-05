"""MLflow logging that never blocks or breaks the agent if the tracking server is unavailable."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

log = logging.getLogger(__name__)

os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")

EXPERIMENT = "nvda-direction"


def log_training_run(tracking_uri: str, run_name: str, params: dict, metrics: dict, tags: dict,
                     artifact_path: Path | None, extra_json: dict) -> tuple[str | None, str | None]:
    """Return (run_id, error)."""
    try:
        import mlflow

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if isinstance(v, (int, float)) and v == v})
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "training_record.json"
                p.write_text(json.dumps(extra_json, indent=2, sort_keys=True, default=str))
                mlflow.log_artifact(str(p))
            if artifact_path is not None:
                mlflow.log_artifact(str(artifact_path), artifact_path="model")
            return run.info.run_id, None
    except Exception as exc:  # noqa: BLE001
        log.warning("MLflow logging failed: %s", exc)
        return None, f"{type(exc).__name__}: {exc}"[:300]
