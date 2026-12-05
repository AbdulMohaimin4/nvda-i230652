# PLAN.md — NVDA Market Intelligence (individual MLOps solution)

Roll number: `23I-0652` · Spec: Student pack v2.0 · Status: **v1 — initial plan, clarifications resolved**

This file is the initial plan and is updated as the work evolves; Git history is the record of that evolution.
Rationale for every choice lives in `DECISIONS.md`; this file says *what* and *in what order*.

### Clarifications resolved (v0 → v1)
| Question | Decision |
|---|---|
| Repo name | Keep `nvda-i230652` (instructor-accepted equivalent of `nvda-23I-0652`); `ROLL_NO` stays `23I-0652`. |
| Time budget | 4-hour clock applies; `challenge.md` is self-authored (diagnosis + verification exercise). |
| Hosting for the replay week | Not blocking; stack uses `restart: unless-stopped` so any always-on Docker host works. |
| Registry | GHCR via `GITHUB_TOKEN`. |
| Slack | Student-owned workspace + `#nvda-alerts` incoming webhook; instructor invited; webhook only in `.env`. |
| Drift/gate settings | Frozen constants in `src/nvda/policy.py`; `.env.example` documents them; env overrides honoured in offline mode only, ignored + logged in replay. |
| Kubernetes bonus | Attempt after core is complete. |
| AI log | `prompts.jsonl` maintained per turn. |
| Dataset | Supplied file `all_stocks_5yr.csv` = multi-ticker (2013-02-08 → 2018-02-07, 619 040 rows, extra `Name` column). NVDA subset = 1 259 sessions. A DVC stage extracts NVDA to the spec's six-column `data/nvda.csv`. |
| DVC storage | NVDA snapshots are ~60 KB → packaged DVC cache committed under `dvc-storage/` (local remote), so `dvc pull` works from a fresh clone with no credentials. Raw multi-ticker file stays out of Git. |

---

## 1. Problem restated

At the close of trading session *t*, output `probability_up = P(close[t+1] > close[t] | data ≤ t)`.
Label: UP=1 iff next valid close > current close; ties DOWN. Direction = UP iff `probability_up > 0.5`.
Graded live skill = Brier score relative to a fixed causal baseline (historical UP fraction over ≤60 visible
labelled transitions, clipped to [0.05, 0.95]). Missing/abstained on a clean event = Brier 1. Therefore:

* **Never abstain on clean data** — when the model is untrustworthy, fall back to the baseline predictor
  (a valid `PREDICTED` record) rather than `ABSTAINED`.
* **Calibration matters more than accuracy** — optimise and gate on Brier / log-loss, not accuracy.
* Abstain only for genuinely unsafe input (`INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`, `DRIFT_UNSAFE`).

## 2. Architecture (proposed)

```
                     ┌───────────────────── docker compose (one network, named volumes) ─────────────────────┐
 instructor API ◄────┤ app (FastAPI :8000 + agent loop thread + background trainer)                           │
 (replay only,       │   ├─ agent: poll /v1/session → fetch → validate → drift → predict → submit → evidence │
  outbound HTTPS     │   ├─ SQLite state store (events, payloads, receipts, outbox)  → volume app_state      │
  polling)           │   ├─ model store + production pointer (atomic swap, hot reload) → volume models       │
                     │   └─ JSONL evidence (predictions / agent_events / agent_receipts) → volume evidence    │
                     │ mlflow   (tracking server, sqlite backend + artifacts)          → volume mlflow       │
                     │ prometheus (scrapes app:/metrics, alert rules)                  → volume prometheus   │
                     │ alertmanager (routes to Slack webhook from env, never committed)                      │
                     │ grafana  (provisioned datasource + dashboard)                   → volume grafana      │
                     │ mock-market  [profile: mock]  student-built mock of central API contract v1/v2        │
                     └─────────────────────────────────────────────────────────────────────────────────────────┘
```

Single `app` image, mode switched only by `DATA_MODE` (offline | replay). Same command for both:
`docker compose up --build -d`.

## 3. Repository scaffold (proposed)

```
nvda-23I-0652/
├── README.md               # start, test, train, architecture, limitations
├── PLAN.md                 # this file
├── DECISIONS.md            # alternatives, risks, debugging log, policy rationale
├── challenge.md            # individualised exercise + evidence (issued during lab)
├── prompts.jsonl           # AI interaction log (required keys)
├── submission.json         # identity + artifact locations
├── compose.yaml
├── Dockerfile              # app image (also used by CI)
├── Makefile                # make test | train | up | down | mock-replay | evidence
├── pyproject.toml          # pinned deps (CPU only: pandas, numpy, scikit-learn, fastapi, uvicorn,
│                           #  httpx, prometheus-client, mlflow, pydantic-settings, scipy, pytest)
├── .env.example            # all required keys, no secrets
├── .gitignore / .dockerignore
├── .dvc/  data/nvda.csv.dvc  dvc.yaml  dvc.lock
├── data/                   # nvda.csv (DVC-tracked, git-ignored), snapshots/
├── src/nvda/
│   ├── config.py           # env settings; replay refuses to start without URL/token/session
│   ├── policy.py           # FROZEN thresholds: validation, drift, retrain, quality gate
│   ├── data/  schema.py validate.py canonical.py history.py
│   ├── features.py  labels.py
│   ├── train.py            # `make train` entrypoint; walk-forward eval; MLflow logging
│   ├── evaluate.py         # Brier, log-loss, accuracy, balanced accuracy, coverage, baseline
│   ├── registry.py         # model store, manifest, promote / reject / rollback, hot reload
│   ├── drift.py            # data drift + performance (bias) drift on matured labels
│   ├── agent/  loop.py tools.py client.py outbox.py state.py
│   ├── api/    app.py metrics.py
│   └── evidence.py         # JSONL writers (UTF-8, one object per line, no secrets)
├── mock_server/            # FastAPI mock of central API with scenarios
├── tests/                  # pytest
├── monitoring/
│   ├── prometheus/prometheus.yml  alert_rules.yml
│   ├── alertmanager/alertmanager.yml.tmpl  entrypoint.sh
│   └── grafana/provisioning/{datasources,dashboards}/  dashboards/nvda.json
├── .github/workflows/ci.yml      # test + build on push; publish to GHCR on main / tags
├── evidence/               # exported manifests, MLflow run exports, Slack proof, receipts, traces
└── k8s/                    # bonus only (if time permits)
```

## 4. Step-by-step implementation plan

Ordering is chosen so that something deployable and graded exists as early as possible, then gets hardened.
Each step ends with a commit (incremental history is graded).

### Phase 0 — Repository, governance, access (≈15 min)
1. Fix repo name to `nvda-23I-0652` (spec mandates `nvda-<ROLL_NO>`). *(clarification pending)*
2. `.gitignore` (`.env`, `data/*.csv`, `mlruns/`, `__pycache__`, local evidence volumes), `.dockerignore`.
3. Complete `.env.example` with every required key and documented optional keys (no secrets).
4. Commit this `PLAN.md` **first** (3 marks for initial plan in history). Start `prompts.jsonl` and `DECISIONS.md`.
5. Add instructor as GitHub collaborator (read access minimum).
6. Slack: workspace + `#nvda-alerts` channel + Incoming Webhook; invite instructor. Webhook goes only into `.env`.

### Phase 1 — Data ingestion, validation, versioning (≈30 min)
1. Inspect the CSV: row count, date range, dtypes, anomalies, UP/DOWN balance.
2. `data/schema.py`: exact six columns; parse strictly (no silent coercion).
3. `data/validate.py` row rules from §4 of spec: valid ISO date, unique, ascending; finite positive OHLC;
   `low ≤ min(open, close)`, `high ≥ max(open, close)`, `low ≤ high`; volume non-negative integer.
   Snapshot rules: duplicate dates, non-monotonic order, latest bar (`as_of`) validity, minimum length.
   Output: valid rows + quarantined rows with reasons (never repaired/fabricated).
4. `data/canonical.py`: `data_sha256` = SHA-256 of
   `json.dumps(bars, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)` on the
   received bars sorted (stable) by date; `None` only when serialisation fails (INVALID_DATA abstention).
5. `data/history.py`: merge policy — current snapshot is authoritative for the dates it covers (accept
   corrections); keep earlier validated history separately; never blindly append the window; raw received
   snapshots archived immutably under `evidence/snapshots/<event_id>.json`.
6. DVC: `dvc init`; snapshot **v1** (initial training snapshot, e.g. CSV truncated at a documented cutoff) and
   **v2** (full CSV = "changed snapshot"); both hashes recorded in the manifest; remote = *(clarification pending)*.
   `dvc.yaml` stages: `prepare → train → evaluate` so `dvc repro` reproduces.

### Phase 2 — ML design and evaluation (≈40 min)
1. `labels.py`: label for row *t* uses close[*t*+1] of the **next valid row**; final visible row unlabelled.
2. `features.py` (all strictly from rows ≤ *t*): log-returns lags 1–5, rolling mean return 5/10/20,
   rolling volatility 5/20, intraday range `(high-low)/close`, body `(close-open)/open`,
   gap `open/close[t-1]-1`, log-volume z-score vs 20-day, volume change. No calendar-day arithmetic.
3. Evaluation: expanding-window walk-forward (`TimeSeriesSplit`-style, purge gap of 1 row so the label at a
   fold boundary never leaks) + final chronological holdout (last N labelled sessions). Metrics: Brier,
   log-loss, accuracy, balanced accuracy, coverage; always reported against the spec's baseline.
4. Candidates (CPU-cheap): (a) spec baseline, (b) L2 logistic regression on standardised features,
   (c) HistGradientBoosting + isotonic/sigmoid calibration. Select by mean walk-forward Brier; prefer the
   simpler model when within noise. Same family is reused for retraining.
5. MLflow: run per training (params, metrics, `data_sha256`, DVC rev, `trained_through`, feature list,
   model artifact, model SHA-256). Initial run on v1, subsequent run on v2.
6. `make train` → `python -m nvda.train` inside the container: uses CSV in offline mode, currently
   visible validated data in replay mode.

### Phase 3 — Model lifecycle: registry, promotion gate, fallback (≈25 min)
1. Model artifact = joblib file; `model_sha256` = SHA-256 of the file bytes; `model_version` = `nvda-vN`
   (stable until next promotion).
2. `evidence/model_manifest.json`: path, version, hash, `trained_through`, dataset hash, DVC rev,
   MLflow run ID, validation metrics.
3. Quality gate in `policy.py` (frozen; draft values — finalised in DECISIONS.md after Phase 2 numbers):
   * holdout ≥ 60 matured labels, all probabilities finite in [0,1], artifact reload round-trip identical;
   * candidate Brier ≤ baseline Brier on the same holdout;
   * candidate Brier ≤ incumbent Brier + small tolerance on the same holdout;
   * `trained_through ≤ as_of`.
4. Pass → atomic swap of production pointer, hot reload in the serving process, PROMOTE event with
   old/new version + hash + "now serving" proof. Fail → REJECT, incumbent keeps serving. Training error →
   `failed`. Previous models retained for rollback; baseline predictor is the last-resort fallback.

### Phase 4 — Drift and bias detection (≈25 min)
1. Data drift: two-sample KS (or PSI) of recent window (e.g. last 20 valid sessions) vs reference window
   (training tail) on return, volatility, log-volume, range. Threshold from KS critical value at fixed α.
2. Performance/bias drift: rolling Brier and mean signed error on **matured** labels only (min sample, e.g.
   20) vs baseline Brier on the same window.
3. Malformed data → validation failure, **not** drift (validated rows only feed drift).
4. "New actionable alert" = rising edge (not-drifted → drifted) or re-alert after a cooldown; each one
   emits RETRAIN_REQUESTED automatically.
5. Retraining runs in a background worker so polling never stops. Insufficient safe labelled data →
   record a blocked attempt and re-check on every subsequent event until satisfied.

### Phase 5 — Central API client + student mock server (≈30 min)
1. `agent/client.py` (httpx): bearer token on every call, JSON content type on POST, base URL without `/v1`,
   timeouts, retries only for transport/429/503 within the deadline honouring `Retry-After`;
   401/403 → configuration error, 422 → contract error, 409 → closed/stale/conflict (no blind retry).
2. `mock_server/`: implements `GET /v1/session`, `GET /v1/bars`, `POST /v1/predictions`,
   `POST /v1/agent-events` with idempotency (201 / 200 identical / 409 conflicting), deadlines, phases
   WAITING→OPEN→CLOSED→…→FINISHED, and scenario switches: clean, malformed rows (null close, duplicate date,
   negative volume, bad OHLC), later repair of a malformed bar, volatility/return/volume shift, 503/429 flakiness,
   event changing between session and bars request.

### Phase 6 — Operational agent (≈40 min)
1. Policy loop (no LLM; deterministic decision policy with real tool calls): tools
   FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT,
   ABSTAIN, ERROR.
2. Phase handling exactly as spec: WAITING (warm-up, load model), OPEN (identity check: session_id,
   event_id, as_of must match; mismatch → discard + re-poll), CLOSED (no new submission), FINISHED (settle
   delayed labels, flush, stop prediction polling, keep delivering evidence until `evidence_deadline_utc`).
3. Exactly-once per event: SQLite tables `events`, `submissions` (envelope persisted **before** sending,
   receipt attached after), `outbox` (agent-event envelopes). On restart: if an envelope exists for the
   event, resend the identical bytes; never regenerate a forecast.
4. Use server `next_session` as `target_date`; obey server `poll_seconds`; server time authoritative.
5. JSONL logs in `EVIDENCE_PATH`: `predictions.jsonl` (one line per attempt), `agent_events.jsonl`,
   `agent_receipts.jsonl`. Central `POST /v1/agent-events`: ≥ one DRIFT_CHECK per processed event plus all
   validation failures, alerts, retrain/quality/promote/reject outcomes; unique `evidence_id` ≤128 chars;
   body < 64 KiB; delivered asynchronously so it never delays a prediction.
6. Offline mode: never contacts the central API (enforced in code + tested).

### Phase 7 — Student REST API + metrics (≈20 min)
`/health`, `/ready` (503 until model loaded), `/prediction/latest` (404 before first attempt),
`/agent/status`, `/metrics` with required names:
`nvda_predictions_total{status}`, `nvda_data_validation_failures_total`, `nvda_drift_detected`,
`nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`
+ extras (model version info, drift statistic, rolling Brier, last event age, evidence outbox depth).

**Connection setup page (added 2026-12-05, instructor announcement).** The instructor may provide the
central API connection either through `.env` or through a page of the running deployment. We support both:
* `GET /` on port 8000 serves a small self-contained page. When the replay connection is missing or
  rejected (CONFIG_ERROR / AUTH_ERROR), a modal opens asking for the API URL (plus token and session ID,
  which the contract also requires; fields pre-filled from the environment, token never displayed).
* `POST /setup/connection` checks the values (base URL without `/v1`, a test `GET /v1/session` with the
  token, session ID match), stores them in `<EVIDENCE_PATH>/connection.json` (persistent volume, file mode
  600, never committed, token redacted everywhere), and switches the running agent to replay without a
  restart. Saved values survive restarts.
* `.env` stays the automatic path: complete credentials there start the listener with no clicks, as the
  spec requires. The page is a configuration-only switch; it cannot change any frozen decision criteria.

### Phase 8 — Containers and Compose (≈20 min)
Dockerfile (python:3.12-slim, non-root, healthcheck). `compose.yaml`: app, mlflow, prometheus,
alertmanager, grafana, mock-market (profile `mock`); named volumes for all state; `env_file: .env`;
`restart: unless-stopped`; port 8000 on host. `docker compose down` (without `-v`) must preserve state.

### Phase 9 — Monitoring and Slack (≈20 min)
Prometheus scrape + alert rules (data-validation failures increase, drift gauge = 1, submission failures,
app down). Alertmanager Slack receiver; webhook injected at container start from `SLACK_WEBHOOK_URL`
(Alertmanager does not expand env vars, so an entrypoint renders it to a file read via `api_url_file`).
Grafana dashboard panels: data quality, drift, submissions, latency, model lifecycle.
Trigger a real alert → capture redacted Slack screenshot → `evidence/slack/`.

### Phase 10 — Tests (continuous; finalised ≈20 min)
pytest: data-quality rules; date/label leakage (features at *t* unchanged when future rows are altered;
`trained_through ≤ as_of`); prediction contract (schema, direction rule, probability bounds, hashes,
abstention envelope); duplicates/idempotency (same event → one decision, identical retry, 409 handling,
restart recovery); promotion and fallback (passing candidate served, failing candidate rejected, incumbent
retained); drift trigger → retrain; offline mode makes no network calls. Agent end-to-end test against mock.
`make test` runs inside the deployment.

### Phase 11 — CI/CD (≈15 min)
`.github/workflows/ci.yml`: on push → install, pytest, docker build; on main/tag success → push to
`ghcr.io/<owner>/nvda-23i-0652:{sha,latest,semver}` using `GITHUB_TOKEN` (no secrets in source).

### Phase 12 — Documentation, evidence, freeze (≈20 min)
README (start/test/train/architecture/limitations incl. no investment advice, uncertainty, drift),
DECISIONS.md, `submission.json`, exported MLflow runs + manifest + DVC hashes into `evidence/`,
`prompts.jsonl` with reflection, `challenge.md`. Tag the final commit; submit URL + SHA.
**After freeze: no source/threshold changes — only `.env` connection settings.**

### Phase 13 — Keep it running + replay day
Stack stays up for 1 week (`restart: unless-stopped`) in offline mode; on replay day switch `.env` to
`DATA_MODE=replay` with instructor URL/token/session and `docker compose up -d`. Verify listener auto-start,
receipts, central evidence, Slack alert. Evidence stays on named volumes for collection.

### Bonus — Kubernetes (only if core is complete)
Minikube manifests with liveness/readiness probes and an HPA/scale demo (note: agent must stay single
replica to preserve exactly-once; scale the read-only API tier only).

## 5. Key risks (detailed in DECISIONS.md)
* Daily direction is near-random → modest skill; mitigate with calibration and baseline fallback.
* Leakage via feature windows or label alignment → dedicated tests.
* Duplicate/conflicting submissions after restart → persist-before-send + identical retry.
* Training blocking the poll loop → background worker.
* Secret leakage (token, webhook) → env only, redaction in logs, `.gitignore`, CI secret scan.
* Laptop sleep/WSL shutdown during the week → host choice (clarification pending).

## 6. Progress log (plan evolution)
| Step | Status | Notes / deviations from the plan |
|---|---|---|
| 0 Repo & governance | done | uv chosen as package manager (pyproject + uv.lock). |
| 1 Data & versioning | done | Dataset was multi-ticker → extraction script; packaged DVC remote; pathspec pinned for DVC. |
| 2 Model | done | Walk-forward selection chose C=0.001 + recency weighting (DECISIONS §2). Phase 3 (gate/registry) was built in the same step because `make train` needs it to promote. |
| 4 Drift & retraining | done | KS on returns/range/volume-z20 @ α=0.001 chosen by calibration on real history; performance check changed from absolute Brier to Brier excess vs baseline (absolute threshold could never fire). Branch-per-step + PR workflow adopted from this step. |
| 5 Central API client + mock | done | Mock is standalone (no agent imports) and injects every contract failure case; mock Dockerfile deferred to step 8 (Docker unavailable in WSL). Workflow back to committing straight to main. |
| 6 Agent loop | done | Live run against the mock exposed a SQLite locking bug (missed event) and outbox backoff falling behind; both fixed with regression tests. Agent state moved to its own `agent.db`. |
| Plan change (before 7) | planned | Instructor allows providing the API connection through a page of the deployment; we add a setup modal on port 8000 alongside `.env` (Phase 7). |
| 7 Student API + metrics + setup page | done | Metrics read from agent.db at scrape time (survive restarts). Setup modal: saved connection wins on restart, replay only. Connection switch replaces the agent instead of `Agent.reconfigure` (no thread races). |
| 8 Containers & Compose | done | Dataset restored into the images from the packaged DVC remote (fresh clone needs no `dvc pull`). Monitoring services moved to step 9 with their configs. Live runs found and fixed: comment parsed as env value, poll retry pacing (missed event), no reload of models promoted by `make train`. |
| 9 Monitoring & Slack | done | Prometheus (15 s scrape, 4 alert rules), Alertmanager (entrypoint renders webhook to /tmp file for api_url_file), Grafana (provisioned dashboard, 17 panels). All verified running and scraping. |
| 10 CI/CD | done | GitHub Actions: uv + restore dataset + ruff + pytest; Docker build + push to GHCR on main/tags using GITHUB_TOKEN. No DVC in CI. |
| 11 Kubernetes bonus | skipped | Dropped to save time. |
| 12 Docs/evidence/freeze | done | README, submission.json, challenge.md (drift diagnosis), evidence exports, prompts.jsonl reflection (P020), Slack alert proof captured. |
