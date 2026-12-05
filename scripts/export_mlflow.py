"""Export MLflow runs (params, metrics, tags, lineage) to a JSON file for the evidence folder.

Usage: python scripts/export_mlflow.py <tracking_uri> <out.json>
"""
from __future__ import annotations

import json
import sys

import mlflow
from mlflow import MlflowClient

from nvda.tracking import EXPERIMENT


def main(uri: str, out: str) -> None:
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    runs = [] if exp is None else client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
    export = {
        "tracking_uri": uri.split("@")[-1],
        "experiment": EXPERIMENT,
        "runs": [{
            "run_id": r.info.run_id,
            "run_name": r.info.run_name,
            "start_time_ms": r.info.start_time,
            "status": r.info.status,
            "params": r.data.params,
            "metrics": r.data.metrics,
            "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
            "artifacts": [a.path for a in client.list_artifacts(r.info.run_id)],
        } for r in runs],
    }
    with open(out, "w") as fh:
        json.dump(export, fh, indent=2, sort_keys=True)
    for r in export["runs"]:
        print(r["run_id"], r["run_name"], r["tags"].get("promotion_decision"),
              r["tags"].get("deployed_model_version"), r["metrics"].get("holdout_model_brier"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
