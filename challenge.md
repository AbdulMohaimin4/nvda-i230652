# Challenge: drift detection diagnosis and verification

## Scenario

After the agent has been running in replay mode for several events, the Grafana dashboard
shows `nvda_drift_detected = 1` and an alert fires. The model continues to serve
predictions but the drift monitor has flagged a distributional shift. The task is to
diagnose whether this is a true regime change or a false alarm, verify the system's
response, and confirm the quality gate protects prediction quality.

## Diagnosis

### 1. What the drift detector measures

The drift monitor (`src/nvda/drift.py`) runs a two-sample Kolmogorov–Smirnov test on
three features — `ret_1` (1-day log return), `range` (intraday range), and `volume_z20`
(20-session volume z-score) — comparing the most recent 20 valid sessions against a
250-session reference window ending at the serving model's training cutoff.

The threshold is α = 0.001 per feature, chosen by calibration on the real 2013–2018
NVDA history (`evidence/drift_calibration.json`). A single feature exceeding the
critical value triggers the alert.

### 2. Identifying the trigger

To determine which feature caused the alert:

```bash
# From the agent's evidence log
docker compose exec app python -c "
import json, pathlib
events = pathlib.Path('/evidence/agent_events.jsonl')
for line in events.read_text().splitlines():
    e = json.loads(line)
    if e.get('action') == 'DRIFT_CHECK' and e.get('outcome') == 'drift_detected':
        d = e['details']
        print(f\"Event {e['event_id']}: actionable={d.get('actionable')}\")
        for f in d.get('data_drift', []):
            print(f\"  {f['feature']}: KS={f['statistic']:.4f}, p={f['p_value']:.6f}, drift={f['drift']}\")
"
```

The KS statistic and p-value for each feature show which distribution shifted. In the
mock's `vol_shift` scenario, the `range` feature triggers first (σ×3 widens the
high–low spread), while `volume_z20` triggers under `volume_shift` (×4 level change).

### 3. True positive vs false alarm

The 8.7 % alert rate on stable real history (calibration) means roughly 1 in 12 events
may fire without a genuine shift. To distinguish:

- **Check persistence:** a true shift fires on consecutive events; a single-event spike
  resolves on the next poll. The cooldown (10 events) prevents repeated retraining on a
  persistent signal.
- **Check performance drift:** `nvda_rolling_brier{predictor="model"}` on the Grafana
  dashboard. If the model's Brier exceeds the baseline's by > 0.02 on matured labels,
  the shift is harming predictions — this is the performance drift detector
  (`drift.performance_drift`).
- **Check the KS statistic magnitude:** a p-value of 10⁻⁶ vs 10⁻⁴ distinguishes a
  large shift from a marginal one.

### 4. System response verification

When drift is actionable the agent emits `RETRAIN_REQUESTED` and the retrain controller
(`src/nvda/retrain.py`) runs in a background thread:

1. **RETRAIN_REQUESTED** — logged with the triggering DRIFT_CHECK evidence ID.
2. **TRAIN** — blocked if < 310 labelled rows or < 5 labels since the incumbent's cutoff;
   otherwise trains a new candidate on all available labelled data.
3. **QUALITY_CHECK** — the frozen gate evaluates the candidate on a 120-row holdout.
4. **PROMOTE** or **REJECT** — the candidate either replaces the incumbent (atomic swap,
   hash-verified) or is discarded. The incumbent continues serving either way.

Verification commands:

```bash
# Check the retrain outcome in evidence
docker compose exec app python -c "
import json, pathlib
events = pathlib.Path('/evidence/agent_events.jsonl')
for line in events.read_text().splitlines():
    e = json.loads(line)
    if e.get('action') in ('RETRAIN_REQUESTED', 'TRAIN', 'QUALITY_CHECK', 'PROMOTE', 'REJECT'):
        print(f\"{e['action']}: {e.get('outcome', '')} {e.get('details', {}).get('reason', '')}\")
"

# Confirm the served model version
curl -s http://127.0.0.1:8000/agent/status | python3 -m json.tool

# Confirm predictions continued during retraining (no gap)
curl -s http://127.0.0.1:8000/prediction/latest | python3 -m json.tool
```

### 5. Quality gate as the safety net

Even if drift triggers a retrain, the quality gate prevents a worse model from being
promoted. The gate requires the candidate to beat the baseline on the holdout (Brier
≤ baseline + 0.005) and not regress vs the incumbent on post-cutoff rows. If the new
data regime is genuinely harder, the candidate is rejected and the incumbent (or the
baseline fallback) continues serving — the system never degrades its own predictions
through an automatic retrain.

## Evidence

- `evidence/drift_calibration.json` — calibration of threshold and feature selection
- `evidence/dev_training/agent_events.jsonl` — drift and retrain events from the dev run
- `evidence/dev_training/model_manifest.json` — promoted model metadata
- `evidence/slack/alert_proof.png` — Slack alert notification screenshot
- `src/nvda/drift.py` — drift detection implementation
- `src/nvda/retrain.py` — retrain controller
- `src/nvda/lifecycle.py` — quality gate and registry
- `tests/test_drift.py` — drift detection tests including false-alarm calibration
- `tests/test_retrain.py` — retrain lifecycle tests
