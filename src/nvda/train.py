"""`make train` entry point.

Offline: trains on the development CSV (DATASET_PATH, or --data).
Replay: trains on the currently visible validated history in the state store (falls back to the CSV
only if no replay history exists yet). Promotion goes through the same frozen quality gate as the agent.

Usage: python -m nvda.train [--data PATH] [--dvc-rev REV] [--source auto|csv|history]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from nvda.config import load_settings
from nvda.data.history import HistoryStore
from nvda.data.validate import read_csv_rows, validate_snapshot
from nvda.evidence import EvidenceLog
from nvda.features import bars_to_frame
from nvda.lifecycle import Registry
from nvda.pipeline import run_training_cycle, write_manifest
from nvda.policy import effective_policy


def dvc_md5_for(path: Path) -> str | None:
    dvc_file = path.with_name(path.name + ".dvc")
    if not dvc_file.exists():
        return None
    for line in dvc_file.read_text().splitlines():
        if line.strip().startswith("- md5:") or line.strip().startswith("md5:"):
            return line.split("md5:")[1].strip()
    return None


def load_csv_frame(path: Path):
    report = validate_snapshot(read_csv_rows(path))
    return bars_to_frame(report.valid), report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None)
    ap.add_argument("--dvc-rev", default=None, help="label of the DVC/Git revision of --data")
    ap.add_argument("--source", choices=["auto", "csv", "history"], default="auto")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    settings = load_settings()
    policy, override_report = effective_policy(settings.data_mode, settings.raw_overrides)
    evidence = EvidenceLog(settings.evidence_path, settings.roll_no,
                           settings.session_id if settings.is_replay else None)
    registry = Registry(settings.models_path, policy)

    source = args.source
    history = HistoryStore(settings.state_db) if settings.state_db.exists() else None
    if source == "auto":
        source = "history" if settings.is_replay and history is not None and history.count() else "csv"

    if source == "history":
        if history is None or not history.count():
            print("no visible replay history available", file=sys.stderr)
            return 2
        df = bars_to_frame(history.bars())
        data_source, dvc_md5 = f"state-store:{settings.state_db}", None
    else:
        path = args.data or settings.dataset_path
        df, report = load_csv_frame(path)
        if report.n_invalid:
            logging.warning("dataset has %d invalid rows (excluded): %s", report.n_invalid, report.invalid[:5])
        data_source, dvc_md5 = str(path), dvc_md5_for(path)

    as_of = str(df["date"].iloc[-1])
    result = run_training_cycle(df, as_of, registry, policy, evidence, settings.mlflow_tracking_uri,
                                trigger={"type": "manual", "command": "make train", "policy_overrides": override_report},
                                data_source=data_source, dvc_md5=dvc_md5, dvc_rev=args.dvc_rev)
    manifest = write_manifest(registry, settings.evidence_path)
    print(json.dumps({"result": result, "serving": manifest and {
        k: manifest[k] for k in ("model_version", "model_sha256", "trained_through", "mlflow_run_id")}},
        indent=2, default=str))
    return 0 if result["outcome"] in {"promoted", "rejected"} else 1


if __name__ == "__main__":
    sys.exit(main())
