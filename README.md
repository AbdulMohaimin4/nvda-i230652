# nvda-i230652

An end-to-end MLOps solution for predicting NVDA's next-session price direction.
Roll number: `23I-0652`.

**Live deployment:** http://nvda-i230652.westcentralus.cloudapp.azure.com:8000

## Quick start

```bash
cp .env.example .env          # edit SLACK_WEBHOOK_URL if you want Slack alerts
docker compose up --build -d  # starts app, mlflow, prometheus, alertmanager, grafana
```

The app boots in **offline mode** by default: it trains a model on the packaged dataset,
promotes it through the quality gate, and begins serving predictions at
<http://127.0.0.1:8000>.

### Replay mode (central API)

Set these in `.env` (or paste them into the setup page at <http://127.0.0.1:8000>):

```
DATA_MODE=replay
MARKET_API_URL=<base URL without /v1>
MARKET_API_TOKEN=<bearer token>
SESSION_ID=<session id>
```

Then `docker compose up -d` — the agent starts polling automatically.

### Local mock replay

```bash
docker compose --profile mock up --build -d
# then enter http://mock-market:8080, dev-token, mock-01 on the setup page
```

## Test

```bash
make test          # inside the deployed container (187 tests)
make test-local    # on the host with uv
```

## Train

```bash
make train         # inside the deployed container (quality gate, MLflow tracked)
make train-local   # on the host with uv
```

## Architecture

```
docker compose up
├── app          FastAPI :8000 + agent loop + background trainer
│   ├── GET /health, /ready, /prediction/latest, /agent/status, /metrics
│   ├── GET /         status page with connection setup modal (replay)
│   ├── agent loop    poll → fetch → validate → drift → predict → submit → evidence
│   ├── retrain       background thread, triggered by drift alerts
│   └── evidence      JSONL logs + central delivery via async outbox
├── mlflow       :5000  experiment tracking (SQLite + file artifacts)
├── prometheus   :9090  scrapes /metrics every 15 s, 4 alert rules
├── alertmanager :9093  routes alerts to Slack
└── grafana      :3000  provisioned dashboard (17 panels)
```

All state lives on named Docker volumes (`evidence`, `models`, `mlflow`, `prometheus`,
`alertmanager`, `grafana`). `docker compose down` preserves them;
`docker compose down -v` deletes them.

### Source layout (`src/nvda/`)

| Module | Purpose |
|---|---|
| `config.py` | Environment-driven settings; offline/replay mode switch |
| `policy.py` | Frozen thresholds for validation, drift, quality gate, retraining |
| `data/validate.py` | Row and snapshot validation (reject, never repair) |
| `data/canonical.py` | `data_sha256` per the shared integration contract |
| `data/history.py` | SQLite history store; merge policy (latest valid authoritative) |
| `features.py` | 15 causal features from OHLCV (no calendar arithmetic) |
| `evaluate.py` | Brier, log-loss, accuracy, baseline comparison |
| `model.py` | Recency-weighted L2 logistic regression; baseline fallback model |
| `lifecycle.py` | Quality gate, registry, promote/reject/rollback |
| `drift.py` | KS data drift + performance/bias drift on matured labels |
| `retrain.py` | Background retraining with blocking and cooldown |
| `pipeline.py` | Orchestrates train → gate → promote with MLflow |
| `evidence.py` | JSONL writers for predictions, agent events, receipts |
| `agent/loop.py` | Deterministic policy agent (no LLM); phase handling |
| `agent/client.py` | Central API client (httpx, retries, deadline-aware) |
| `agent/state.py` | SQLite persistence for submissions, labels, counters, outbox |
| `agent/outbox.py` | Async evidence delivery to the central API |
| `api/app.py` | FastAPI endpoints + agent lifecycle management |
| `api/supervisor.py` | Start/stop/switch agent; connection setup logic |
| `api/metrics.py` | Prometheus collector reading counters from SQLite |

### Data versioning

DVC with a packaged local remote (`dvc-storage/`). Two snapshots:

| Version | Rows | Through | DVC md5 |
|---|---|---|---|
| v1 | 1 007 | 2017-02-07 | `41d3fbba…` |
| v2 | 1 259 | 2018-02-07 | `42b76342…` |

A fresh clone needs no `dvc pull` — the image restores the dataset at build time from
the packaged remote.

### Model

Recency-weighted (half-life 250) L2 logistic regression (C=0.001) on 15 causal OHLCV
features. Walk-forward Brier skill vs the spec baseline: +1.26 %. The honest finding is
that most of the measurable skill comes from estimating the long-run UP rate more
smoothly than the 60-session baseline window; the features are retained because they add
no measurable cost and let retraining respond to genuine regime shifts.

### Quality gate (frozen)

Holdout ≥ 60 labels; finite probabilities; Brier ≤ baseline + 0.005;
|bias| ≤ 0.10; Brier ≤ incumbent + 0.005 on post-cutoff rows; trained_through ≤ as_of;
reload identical. Fail → REJECT, incumbent keeps serving.

### Drift detection

Two-sample KS on `ret_1`, `range`, `volume_z20` (recent 20 vs reference 250 at training
cutoff), α = 0.001. Performance drift: Brier excess > 0.02 or |bias| > 0.25 on ≥ 20
matured labels. Actionable alert → automatic retrain request.

### Monitoring

Prometheus alert rules: `DataValidationFailures`, `DriftDetected`, `SubmissionFailures`,
`AppDown`. Alertmanager delivers to Slack. Grafana dashboard covers data quality, drift,
submissions, latency, model lifecycle and evidence delivery.

### CI/CD

GitHub Actions (`.github/workflows/ci.yml`): on push to main/tags and PRs — restore
dataset, ruff lint, pytest, then Docker build and push to GHCR
(`ghcr.io/abdulmohaimin4/nvda-i230652`).

## Limitations and disclaimer

- Daily stock direction is close to unpredictable from OHLCV alone; the model's edge over
  the baseline is small (~1 % Brier improvement) and may not persist in a changed regime.
- Drift detection reacts within 9–13 events of a distributional shift; it cannot detect
  instantaneous jumps.
- The system is an academic exercise. **It is not investment advice.** Do not use its
  predictions for trading decisions.
- Uncertainty is inherent: all probabilities should be interpreted as rough estimates, not
  precise odds.
