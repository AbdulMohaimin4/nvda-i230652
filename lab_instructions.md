# NVDA Market Intelligence
## Student pack v2.0 | Four-hour individual MLOps engineering challenge

**Assessment:** 100 marks • **Deployment:** Docker Compose • **Stock:** NVIDIA (NVDA) only • **Submission:** individual GitHub repository and automated prediction API

### 1. Business brief

You are the ML engineer of a fintech startup launching a subscription-based market intelligence API for equity research teams. Customers want a daily, auditable estimate of whether NVDA will close higher on the next trading session. They value timely and reliable signals, reproducibility, transparency about uncertainty, and detection of degraded models. A commercially viable system must continue operating without an engineer manually running a notebook every day. This is a simulated research service, not an order execution or investment advice product; no real trading or money is involved.

Your mission is to plan, implement, test, deploy and monitor a self-operating machine-learning system. Deliver the service, not a notebook. During the later instructor-scheduled replay only, your system must retrieve completed daily bars through the supplied market API, produce a direction and probability, and automatically submit each prediction to the instructor's central API. The instructor controls market progression and may change input quality and market behavior. The application must handle those changes without being told the precise scenario. Future data and labels are not available at prediction time.

### 2. What you receive / what you own

At development start, the only instructor-provided implementation input is the complete NVDA historical CSV. This specification and its interface contracts describe the assignment, not starter code. Your roll number is your own institutional identifier. The instructor supplies the central URL, session ID and individual token only at the later live prediction session. No live API, private replay data, mock server or trained model is supplied during development. The development CSV contains all training/validation data, but no replay target outcomes. Use local files for development, including locally generated API test fixtures. You must create the repository, source, configuration, tests, workflows, containers and documentation yourself. No starter application or reference implementation is provided. Preinstalled Docker, Git and network access are assumed; report infrastructure issues immediately. Use CPU-friendly models; do not require GPUs or paid LLM keys.

You determine model family, features, architecture, data validation rules, experiment design, drift statistic, retraining policy, promotion criteria, failure handling and service boundaries. Justify these choices. The interface below is mandatory; internal architecture is not prescribed. AI assistance is unrestricted, including planning and coding agents. You are responsible for understanding, justifying and verifying all outputs. No separate planning deadline or interim submission is imposed.

### 3. Required capabilities and tools

| Area | Required minimum working behavior |
|---|---|
| Git/GitHub | Initial plan, meaningful incremental commits, traceable changes, reproducible final commit. |
| ML (Python/scikit-learn or equivalent CPU library) | Train a genuine supervised model; demonstrate justified predictive quality using past-only evaluation and probability output; choose the number of models and evaluation approach. |
| Data/DVC | Version an initial training snapshot and a changed snapshot; record hashes and make data retrieval reproducible via accessible DVC storage or packaged cache. |
| MLflow | Genuine initial and subsequent training runs (same model family permitted) with parameters, metrics, data version and artifacts; identify the deployed model and promotion record. |
| REST API (FastAPI/Flask or equivalent) | Implement shared health, readiness, latest prediction, metrics and agent status endpoints. |
| Docker and Compose | Build and run application and supporting services with persistent state, correct networking and environment-based configuration. |
| GitHub Actions | Automated tests and image build on push; publish a versioned image to GHCR or Docker Hub on successful main/release build. No registry secrets in source. |
| Operational AI agent | Observe events and monitoring, choose among tools (fetch/validate/predict/submit/drift/retrain), execute decisions, persist traces and handle rejected or failed candidates. LLM optional; a decision-making policy with actual tool calls is acceptable. |
| Prometheus/Grafana/Alertmanager | Scrape real metrics; operational dashboard with data quality, drift, submissions, latency and model lifecycle; Alertmanager routes a real alert to Slack; retain redacted delivery evidence. |
| Testing (pytest or equivalent) | Executable tests for data quality, date/label leakage, prediction contract, duplicates and model promotion/fallback. |
| Kubernetes/Minikube (bonus) | Working deployment with health probes and demonstrable scaling, optional. |

These technologies are mandatory. Airflow is not required; orchestration implementation is your choice. Kubernetes is optional bonus only. Slack delivery is mandatory. Equivalent substitutions for specifically named tools require instructor approval. Do not spend lab time on a customer UI; a working REST API is the commercial interface.

### 4. Understand the dataset and the prediction problem

NVDA is the ticker symbol for NVIDIA shares. You do not need finance expertise. A row is one completed US stock-exchange trading session, not a transaction, a minute or a calendar day. OHLCV means Open, High, Low, Close and Volume. Prices are USD per share on the adjustment basis supplied by the instructor. The dataset has exactly these required columns:

| Field | Type / unit | Meaning | Validation |
|---|---|---|---|
| date | ISO date YYYY-MM-DD | US exchange trading-session date (New York time) | Unique, chronological, valid date; gaps over holidays/weekends are normal |
| open | finite number, USD/share | Opening price of the session | Positive; within low and high |
| high | finite number, USD/share | Highest price during the session | At least open and close; at least low |
| low | finite number, USD/share | Lowest price during the session | At most open and close; at most high; positive |
| close | finite number, USD/share | Closing price of the session; reference for prediction target | Positive; within low and high |
| volume | nonnegative integer, shares | Total shares traded that session, not dollar turnover or number of orders | Zero is permitted by the API; negative or fractional values are invalid |

Illustrative fabricated rows (not actual NVDA prices or evaluation data):

```csv
date,open,high,low,close,volume
2025-03-06,120.00,124.00,119.00,123.00,210000000
2025-03-07,123.00,126.00,122.00,125.00,230000000
2025-03-10,125.00,126.00,120.00,121.00,250000000
```

The March 6 row becomes available after that day's close. Its label is UP because March 7 closes at 125, higher than 123. The March 7 row has label DOWN because March 10 closes at 121, lower than 125. March 10 has no label in this example because its next session is not shown. Saturday and Sunday are not missing rows. A stock split changes per-share prices and share counts mechanically; do not mix adjusted and unadjusted series. The instructor supplies a consistent price/volume adjustment basis; use the supplied close without performing a second adjustment. No separate target, ticker, timestamp, news or technical indicators are provided. All rows refer to NVDA.

**Prediction task:** binary supervised classification. At the close of session t, estimate P(close of next trading session > close of t | information available through t). Encode UP as 1 and DOWN as 0, including ties. Submit probability_up in [0,1], not a percentage, dollar price, return or confidence in the chosen class. Direction is UP if probability_up > 0.5; otherwise DOWN. For probability_up=0.30 the direction is DOWN and the estimated probability of UP is 30%. The system is not expected to predict the exact closing price or execute trades.

Select and justify your own features, model count, evaluation approach and metrics. All training and evaluation must respect the information available at the relevant trading date; the final visible row cannot have a known next-day target. Demonstrate measurable out-of-sample quality and reproducibility. No fixed model family, feature set, baseline implementation or minimum accuracy is prescribed. The instructor uses a common private scoring baseline during grading; students need not implement it.

### 5. Required unattended operation and adaptation

Your service must have two configurable modes: offline and replay. Offline uses the supplied CSV only; it must never contact the instructor API. Build and test your own simulated responses using the documented contract. Replay mode automatically starts an API listener when the deployed service starts. The instructor server does not push notifications or call your service: listening means repeated authenticated HTTP GET polling from your application. No public inbound connection to a student laptop is required. The student API is for local inspection; the instructor API is the source of market data and destination of predictions.

For every OPEN event, your application must fetch the authoritative visible snapshot, verify event identity, validate data, check drift, generate a decision and submit it before the server deadline. Handle exactly one accepted decision per event, preserve receipt and payload across restarts, and continue listening without manual commands. A repeated poll is not a new trading day. Reject unsafe data rather than fabricate observations. Update performance statistics only when labels mature. Preserve the original received snapshot even if a later API snapshot repairs a malformed record.

**Bias and drift:** here bias means systematic change in the data or systematic prediction error on matured outcomes, not social fairness bias. Detect meaningful changes in data distributions and prediction performance. Define and justify your own method, thresholds and sample requirements in your implementation. The instructor may change price behavior, volatility or volume; malformed data is a data-quality issue rather than proof of statistical drift.

**Mandatory response:** every new actionable drift/bias alert must automatically initiate retraining. If safe labeled data is insufficient, record the blocked attempt and resume automatically once sufficient data becomes available. A candidate must pass your own measurable, justified quality checks before deployment. Checks and thresholds must be fixed in the submitted implementation; no separate policy declaration is required. A passing candidate must automatically become the actual serving model; a failing candidate must not replace it. Record the trigger, training outcome, quality decision and actual deployment or rejection, and preserve provenance and fallback capability. Continue servicing events within deadlines or submit a justified abstention. Demonstrate both successful deployment and candidate rejection through your own development tests. You decide how to achieve these outcomes.

### 6. Four-hour development and later prediction session

You have 240 minutes to plan, build, test and submit. Organize your own time. There are no timed interim submissions. Retain your initial plan and its evolution in Git history; AI may help at every stage. One short individualized engineering exercise will be issued during the lab; everyone receives equivalent difficulty and the same core requirements, dataset and replay. It tests diagnosis and verification against your own work, not a new product requirement or technology. Save the response and supporting evidence in `challenge.md` by the final deadline.

At minute 240 submit repository URL and final commit SHA. The later replay date and number of events will be announced by the instructor. Source, thresholds and quality criteria are frozen; connection configuration and autonomous model/data state updates are permitted. No source changes, manual forecasts or policy tuning after freeze. Central API access is supplied only for replay. Academic grading is deferred.

## Shared integration contract (v1)

The instructor supplies the development CSV and later the service URL, per-student credentials and session ID; no student application skeleton. The complete instructor-provided development dataset is a local CSV. The instructor also arranges Slack test access before the lab; this is infrastructure, not solution code. The central API is used only during the later instructor-scheduled replay; test against local fixtures or a mock before that. All dates are ISO YYYY-MM-DD exchange trading dates (America/New_York); timestamps are UTC RFC 3339. Use consistently split/dividend-adjusted OHLC and split-adjusted volume from one provider, with adjustment policy documented by the instructor; no future-derived features. Close means the supplied adjusted close. One event per completed trading session, not calendar day. A new replay starts with a warm-up snapshot (WAITING phase); bars are available for training before the first scored OPEN event. The next session date is provided by the server. HTTPS on shared network; bearer token on every central request. Student roll number is a string, preserving leading zeroes. Example values below are illustrative, not assessment data.

### Instructor-hosted endpoints (base URL from MARKET_API_URL)

| Method / path | Contract |
|---|---|
| GET /v1/session | Returns `session_id`, `symbol`, `mode` (REPLAY only), `phase` (WAITING, OPEN, CLOSED or FINISHED), `as_of`, `next_session`, `event_id`, `deadline_utc`, `poll_seconds` (null event/date/deadline before start). |
| GET /v1/bars?limit=750 | Returns `{session_id, event_id, as_of, bars:[...]}` containing only data visible through current as_of; 1–1500 rows, ascending date. Each bar: `{date, open, high, low, close, volume}`; numbers, volume nonnegative integer. Malformed rows may deliberately violate this contract during assessment. Latest snapshot authoritative, including corrections. |
| POST /v1/predictions | Accepts the payload below; returns 201 with `{receipt_id, accepted_at, status:"ACCEPTED"}`. Identical retry returns 200 and original receipt. Conflicting second submission returns 409. |
| POST /v1/agent-events | Required new evidence endpoint; contract below. Existing prediction endpoint unchanged. |

All student-facing endpoints return JSON. The session response may contain additive fields, including nullable `evidence_deadline_utc`; ignore unknown response keys. Errors use `{error_code, message}`; 401 invalid credentials, 403 identity mismatch, 409 closed/stale event or conflicting duplicate, 422 invalid payload, 429 rate limited (respect Retry-After), 503 temporary unavailability. Client should retry transient errors within the event deadline, without inventing data. Server time is authoritative. Poll at the advertised interval, initially 5 seconds. The event window is instructor-configurable (server default 90 seconds). Submit by the advertised deadline. During development, use local CSV fixtures and a student-created mock of the contract; do not call the central API.

### Event release and listener protocol

Each central request carries `Authorization: Bearer <MARKET_API_TOKEN>`; POST also carries `Content-Type: application/json`. MARKET_API_URL is a base URL without `/v1`. The instructor releases a completed session manually, not according to real-world clock time. The next trading date is supplied; never compute it by adding one calendar day.

Example session response after release (illustrative dates and times):

```json
{"session_id":"demo-01","symbol":"NVDA","mode":"REPLAY","phase":"OPEN","as_of":"2025-03-06","next_session":"2025-03-07","event_id":"evt-0007","deadline_utc":"2026-12-05T10:01:30Z","poll_seconds":5}
```

Example GET /v1/bars?limit=750 response (only two rows illustrated):

```json
{"session_id":"demo-01","event_id":"evt-0007","as_of":"2025-03-06","bars":[{"date":"2025-03-05","open":119.0,"high":122.0,"low":118.0,"close":120.0,"volume":200000000},{"date":"2025-03-06","open":120.0,"high":124.0,"low":119.0,"close":123.0,"volume":210000000}]}
```

| Phase | What the listener must do |
|---|---|
| WAITING | No prediction. Optional warm-up GET /v1/bars returns development history, with null event_id and as_of. Load the offline trained model and prepare state. |
| OPEN | For a new event, fetch bars and verify session_id, event_id and as_of match the session response. If the event changed between requests, discard the mismatched response and re-poll. Process one decision, submit, persist receipt. For an already accepted event, do not make another decision. |
| CLOSED | No new submission for that event; wait for next OPEN. An identical retry of an accepted payload can recover the receipt. |
| FINISHED | No new forecast. The final target-day bar is now visible via GET /v1/bars; use it to settle local delayed-label metrics where valid, flush logs and stop prediction polling; continue outstanding evidence delivery until the evidence cutoff. |

A new OPEN event exposes the next completed daily bar and makes the preceding forecast outcome observable when valid. No future price is returned. A malformed observation may have a null close, duplicate date, negative volume or invalid OHLC. The snapshot may include a repaired earlier bar on the next release; do not blindly append the whole window. Use the current snapshot as authoritative for its covered dates. Keep sufficient earlier valid history separately if needed and never use external stock services or public replay outcomes. Poll even when training is running. The server does not provide a separate drift flag or truth endpoint. The final FINISHED response has null event_id, next_session and deadline_utc; as_of is the final released date.

### Prediction submission example

```json
{
  "schema_version": "1.0",
  "roll_no": "22I-0123",
  "session_id": "demo-01",
  "event_id": "evt-0007",
  "symbol": "NVDA",
  "as_of": "2025-03-06",
  "target_date": "2025-03-07",
  "status": "PREDICTED",
  "direction": "UP",
  "probability_up": 0.63,
  "model_version": "nvda-v2",
  "model_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  "trained_through": "2025-03-05",
  "data_sha256": "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
  "drift_detected": false,
  "reason_code": "OK"
}
```

`direction` = UP if probability_up > 0.5, DOWN otherwise. Ground truth UP iff next valid close > current valid close; ties DOWN. The training cutoff denotes the latest date of any observation used in fitting, including labels; must not exceed as_of. Hashes are lowercase SHA-256 hex of actual serialized model file and canonical input snapshot respectively. Canonical input: JSON array of received bars sorted by date (stable for duplicate dates), recursively sorted keys, UTF-8, compact separators, no NaN; use Python json.dumps(bars, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False) as the reference. If serialization fails, data_sha256 may be null only for INVALID_DATA abstentions. Archive raw snapshot, model artifact and provenance for verification. Probability must be finite and in [0,1]. Model version must identify the artifact and remain stable until a new model is promoted.

For an unsafe prediction use the same envelope with `status:"ABSTAINED"`, `direction:null`, `probability_up:null`, `reason_code` from INVALID_DATA, INSUFFICIENT_DATA, MODEL_UNAVAILABLE, DRIFT_UNSAFE. Model fields may be null if unavailable; drift_detected remains boolean. No abstention for ordinary uncertainty alone. One final accepted record per (session_id, authenticated roll_no, event_id); submit before deadline; retries must preserve exact payload. Never send subsequent revisions. Persist receipts locally. A stale event cannot create a new submission after close; an identical retry of an already accepted record may retrieve the original receipt. The server validates dates, identity, schema and deadline. The next released bar allows past outcomes to be inferred; no future price or private truth endpoint is exposed.

### Prediction logging and receipts (mandatory)

A local log is not a central submission. Send the exact JSON envelope above to POST /v1/predictions. The server returns HTTP 201 for a new accepted record or HTTP 200 for the identical retry, for example:

```json
{"receipt_id":"0123456789abcdef0123456789abcdef","accepted_at":"2026-12-05T10:00:12Z","status":"ACCEPTED"}
```

Persist the exact envelope before sending it, then attach the receipt on success. If a network timeout occurs, retry the same envelope (not a newly generated forecast). Do not submit a different payload for an accepted event. Handle 401/403 as configuration/authentication errors, 422 as a contract error and 409 as closed/stale/conflicting; log and avoid blind retry. Retry transient network/503/429 failures within the deadline, observing Retry-After when supplied. Never mark a prediction accepted without a receipt. The server independently records MISSED if none was accepted; students must not send MISSED. No manual curl/Postman prediction is allowed in evaluation (local mock testing is permitted).

Maintain persistent UTF-8 JSON Lines logs under the evidence directory (one JSON object per line). Required `predictions.jsonl` fields: `timestamp_utc`, `roll_no`, `session_id`, `event_id`, `attempt_no`, `payload` (exact POST object), `http_status` (integer or null for transport error), `receipt` (response object or null), `error` (string or null). Never include bearer tokens. Persist one record per attempted request, including failed attempts; maintain a durable pending payload/receipt store so restart does not change an accepted decision.

Required `agent_events.jsonl` fields: `timestamp_utc`, `roll_no`, `session_id`, `event_id` (nullable offline), `action` (FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN or ERROR), `outcome`, `model_version` (nullable), `details` (object containing relevant measured values, thresholds, candidate metrics, reason or artifact reference). Record trigger and gate results even if no candidate is promoted. Store actual received snapshot and model artifact or immutable accessible references. The instructor's central CSV joins each registered roll number and event with prediction, probability, truth, timing and provenance. It is the authoritative collection record; your local evidence supports later verification. Do not submit truth yourself.

### Central operational evidence contract (v2 addition; mandatory during replay)

`POST /v1/agent-events` uses the same base URL and bearer token as predictions. This endpoint collects operational evidence, not marks. Send at least DRIFT_CHECK for each processed event and all validation failures, actionable alerts, retraining requests/results, quality checks and deployment/rejection outcomes that occur. Keep local logs as well. No central calls in offline mode.

Exact JSON object (illustrative):

```json
{"schema_version":"1.0","roll_no":"22I-0123","session_id":"demo-01","event_id":"evt-0007","evidence_id":"e7-drift-01","timestamp_utc":"2026-12-05T10:00:15Z","action":"DRIFT_CHECK","outcome":"DETECTED","model_version":"nvda-v1","details":{"statistic":0.31,"threshold":0.2}}
```

All keys required. `schema_version` is `1.0`; identity and session match credentials/current session; `event_id` is the previously released triggering event (nullable only for session-level actions); `evidence_id` is a unique nonempty string of at most 128 characters within student/session; timestamp is RFC3339 UTC; `model_version` is string or null; `action` uses the local agent action enum above; `outcome` is a nonempty string; `details` is a JSON object with relevant measured values, actual policy criteria, outcome and artifact references. For drift checks include statistic/threshold/window or equivalent decision inputs and result. For retraining include trigger evidence ID, data version and label cutoff; for quality checks include candidate/incumbent evaluation where applicable, gate criteria and pass/fail; for promotion include old/new model version and hash and evidence that the new model is serving. Use actual values, not fabricated examples. Do not send secrets or binary artifacts. Maximum request size 64 KiB.

New accepted evidence returns HTTP 201 with `{receipt_id,accepted_at,status:"ACCEPTED"}`. Identical retry by (session_id,roll_no,evidence_id) returns HTTP 200 and original receipt; conflicting reuse returns 409. Invalid identity/session/event/schema rejected (401/403/409/422; oversized body 413). Unlike predictions, evidence may arrive after its event closes and through a separate evidence cutoff, at least 10 minutes after FINISHED, to accommodate retraining. The instructor announces that cutoff; the extended session response also provides `evidence_deadline_utc`. Never delay an on-time prediction to upload logs. Persist exact envelope and receipt; retry transient failures before cutoff. No evidence receipt implies proof of correctness. `agent_events.jsonl` retains the local trace; additionally persist central evidence receipts in `agent_receipts.jsonl` with `payload`, `http_status`, `receipt`, `timestamp_utc`, `error`.

### Student-hosted endpoints (host port 8000)

| Endpoint | Minimum response |
|---|---|
| GET /health | HTTP 200 if process alive; `{status:"ok",roll_no}`. |
| GET /ready | HTTP 200 if model and local dependencies ready, otherwise 503; `{ready,model_version}`. |
| GET /prediction/latest | Last attempted prediction envelope or 404 before first attempt; no instructor secret. |
| GET /metrics | Prometheus text exposition. Required metric names below. |
| GET /agent/status | `{roll_no,last_event_id,state,last_action,model_version,drift_detected,last_receipt_id}`; fields nullable before first event. State/action strings documented by student. |

Minimum metrics: `nvda_predictions_total{status="PREDICTED"|"ABSTAINED"}` counter of accepted records, `nvda_data_validation_failures_total` counter, `nvda_drift_detected` gauge (0/1), `nvda_model_retrains_total{outcome="promoted"|"rejected"|"failed"}` counter, `nvda_prediction_latency_seconds` histogram (event processing duration excluding polling), `nvda_submission_failures_total` counter. Expose useful monitoring even before first event. Student chooses additional metrics and thresholds; include a configured alert on data-quality or drift and demonstrate actual Alertmanager-to-Slack delivery. Use the instructor-approved Slack destination or your own test workspace; keep webhook credentials private.

### Deployment and configuration

Run `docker compose up --build -d` from repo root with instructor-supplied `.env` containing `ROLL_NO`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`; optional student settings documented in `.env.example`. Use DATA_MODE=offline and DATASET_PATH for development; DATA_MODE=replay enables central API polling and submissions. The replay agent starts automatically, no manual clicks or shell intervention. Market data and submission APIs share base URL. Use configurable poll and drift settings; do not hardcode dates, credentials or roll number. The evaluator can inspect logs and mounted artifacts and run `docker compose ps`, `docker compose logs`, and `docker compose down` without deleting named volumes. Provide `make test` (or equivalent documented single command) and `make train` (or equivalent) that work inside the deployment using the local development CSV in development and currently visible data during replay. Use no direct external market-data requests during graded replay. Keep secrets out of Git, traces and dashboards.
### Required runtime configuration (environment variables)

Provide `.env.example` with all keys below; actual `.env` is private and ignored by Git. Paths refer to locations inside the running container where applicable. The instructor may change URL, token, session and poll settings without source changes.

| Variable | Offline example | Replay example / rule |
|---|---|---|
| ROLL_NO | 22I-0123 | Actual roll number, string; preserve leading zeros |
| DATA_MODE | offline | replay |
| DATASET_PATH | /data/nvda.csv | Same mounted development file |
| MARKET_API_TOKEN | empty | Individual private token |
| SESSION_ID | empty | Instructor-provided exact session ID |
| POLL_SECONDS | 5 | Positive fallback interval; obey server poll_seconds when available |
| BARS_LIMIT | 750 | Integer 1–1500 |
| EVIDENCE_PATH | /evidence | Persistent writable directory |
| SLACK_WEBHOOK_URL | private runtime secret | Approved Slack incoming webhook; never commit actual value |

Your drift and quality criteria must be inspectable in the frozen implementation and justified in DECISIONS.md. No separate machine-readable policy file is required. Runtime settings must not override frozen decision criteria during replay. Offline mode must start without central credentials; replay must reject missing credentials clearly. Start using the same Compose command in either mode, with a configuration-only switch. Demonstrate automatic listener start, persistence, and model reload. Do not confuse the local port 8000 with the instructor URL. The instructor will provide connection details later, not during development.

## Evaluation rubric (100 marks + up to 5 bonus)

Each subcriterion receives its stated maximum only when demonstrated; partial credit follows the checks in the instructor pack. Missing evidence is not assumed to exist. All tools count for actual working behavior, not merely file presence.

| Criterion | Marks | Observable evidence / subcriteria |
|---|---:|---|
| Planning and engineering process | 10 | Initial plan in Git history (3); justified decisions/risks (3); incremental development and debugging (2); individualized engineering exercise (2). |
| Data pipeline and versioning | 10 | Correct ingestion/normalization (3); validation (4); reproducible DVC versions (3). |
| ML design and evaluation | 15 | Chronological leakage-safe design (5); justified model selection and out-of-sample evaluation (4); valid predictions and held-out replay skill (6). |
| Experiment/model lifecycle | 10 | MLflow real runs and lineage (4); reloadable versioned model (3); explicit promotion/rollback gate (3). |
| DevOps and deployment | 15 | Compose boot/network/persistence (6); GitHub Actions tests + build (5); successful versioned image publication (2); config/secret hygiene (2). |
| AI agent and orchestration | 15 | Autonomous event/tool decisions with traces (6); reliable authenticated submissions and idempotence (5); central lifecycle evidence delivery and reliable replay completion (4). |
| Monitoring and adaptation | 15 | Prometheus metrics and Grafana panel queries (4); Alertmanager-to-Slack delivery (3); measured drift detection and automatic trigger (4); automatic retraining, quality gate, deployment and fallback (4). |
| Testing | 5 | Executable, meaningful tests for required cases (4); passing suite on fresh build (1). |
| AI prompt quality and verification | 5 | Specific, decomposed requests (1); constraints/context (1); iterative debugging (1); verification of AI suggestions (1); traceability and reflection (1). |
| Total | 100 | Bonus: up to 5 for working Kubernetes deployment (3) and demonstrated scaling (2); final recorded grade capped at 100 unless instructor policy allows otherwise. |

Within ML's 6 live-replay marks: 4 for valid, timely predictions on clean eligible events, proportional to coverage, and 2 for probability skill relative to a fixed causal baseline. Invalid-data events do not penalize predictive skill; incorrect predictions are not equivalent to implementation failures. The instructor will disclose the common baseline/scoring rule: baseline probability is the historical UP fraction over up to 60 valid canonical visible labeled transitions, clipped to [0.05,0.95]. On clean scored events, missing or abstained forecasts get Brier loss 1. Score 2 × clamp(1 − model mean Brier / baseline mean Brier, 0, 1); if baseline loss is zero, award 2 only if model loss is zero. Report raw accuracy, balanced accuracy where both classes exist, coverage and Brier score. Exact hidden dates and labels remain private until replay closes. Grading is performed later from the archived evidence.
## Submission and AI usage evidence

Submit repository URL and final commit SHA using the instructor's designated channel before the deadline. Repository name `nvda-<ROLL_NO>`. Ensure instructor has read access. The API predictions are a separate automatic operational submission; a GitHub URL alone is not a prediction. All evidence is tied to your roll number.

Required logical files (additional files/layout are your choice):

```
README.md                 # start, test, train, architecture, limitations
PLAN.md                   # initial plan and its evolution
DECISIONS.md              # alternatives, risks, debugging, policy rationale
compose.yaml              # or docker-compose.yml
.env.example              # no real credentials
Dockerfile                # one or more build definitions
.github/workflows/        # CI/CD
.dvc/ and *.dvc or dvc.yaml
src/ and tests/
challenge.md              # individualized exercise and evidence
monitoring/               # Prometheus, Grafana, Alertmanager configs
evidence/                 # run exports, model/data manifest, receipts, traces
prompts.jsonl             # AI interaction log
submission.json           # identity and artifact locations
```

The `submission.json` object must contain `challenge_path` (normally `challenge.md`), and `roll_no`, `repo_url`, `plan_path`, `compose_path`, `test_command`, `train_command`, `evidence_path`, `prompt_log_path`, `model_manifest_path`, `ci_workflow_path`. The final SHA is submitted outside the file (a commit cannot contain its own SHA). Model manifest identifies model path/version/hash, training cutoff, dataset hash/DVC revision, MLflow run ID and validation metrics. If evidence is stored outside Git, supply authenticated read access or export it into the repository; never expose keys. Keep raw snapshots and local replay logs on persistent volumes; evaluator collects them after replay.

### Prompt submission format

Log substantive AI interactions as JSON Lines, one object per turn or tool-assisted coding request. Include actual prompts and responses (or redacted raw transcripts linked by path), including unsuccessful attempts and follow-ups. Redact API tokens, personal secrets and unrelated personal information. Do not submit hidden model chain-of-thought. Required keys:

```json
{"id":"P007","timestamp_utc":"2026-01-01T10:00:00Z","tool":"AI coding assistant","task":"data validation","prompt":"<actual prompt>","response":"<actual response or transcript path>","parent_id":"P006","decision":"<accepted/rejected/modified and why>","verification":"<test or command and observed result>","evidence_ref":"<commit, file or test log>"}
```

Record no-AI usage explicitly if you choose to work unaided; the instructor's prompt-quality criterion can then be met with an equivalent documented set of engineering queries/hypotheses and verification steps (no fabricated prompts). Quantity, verbosity and choice of vendor are not scoring criteria. A single large generated solution without evidence of verification is not strong evidence of prompt quality. Keep the log updated during the lab; include a brief reflection identifying what AI got wrong and how you tested or corrected it.

### Final checklist

- Final commit pushed and repository accessible; Compose boots with the documented configuration.
- Predictions sent automatically with roll number and correct event identity; no manual per-day action.
- Tests, CI run, DVC snapshots, MLflow artifacts, monitoring and alert evidence accessible.
- Data and model lineage, decision traces, prompt history and receipt records recoverable.
- No secret leakage, future data, hardcoded answers, or external market access during replay.
- Commercial limitations documented: uncertainty, data availability, drift and no guarantee of returns.

Your grade is based on executed behavior and evidence, not on claims in documentation. The feedback report will identify strengths, deductions, test failures, unsupported claims and practical next steps.

### Replay data and recording
The full development CSV has columns `date,open,high,low,close,volume`. The private replay continues after its final date. The instructor may introduce valid price-return, volatility or volume shifts and malformed records. During replay the API snapshot is authoritative; process its latest version rather than blindly appending duplicates. Submit a prediction or explicit abstention for every event via the authenticated API. A missed event is recorded as MISSED by the instructor, not submitted by students. The instructor will export one row per enrolled roll number and event, with the actual next-session direction, prediction, probability, status and provenance. Ground truth is computed by the instructor, never submitted by the student. Synthetic or invalid events are flagged and may be excluded from forecasting-skill marks; operational behavior remains assessable. No grading feedback is required before the lab ends. Live prediction collection takes place later at the announced session, not within the four-hour development period.