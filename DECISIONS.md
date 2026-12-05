# DECISIONS.md — alternatives, risks, debugging and policy rationale

Each section records what was chosen, what was rejected, and why. Updated as the work progresses.

## 1. Data pipeline and versioning

### 1.1 Dataset extraction
* **Finding:** the supplied file `all_stocks_5yr.csv` contains 505 tickers and a seventh column `Name`;
  the spec requires exactly `date,open,high,low,close,volume` for NVDA only.
* **Decision:** `scripts/extract_nvda.py` (stdlib only) filters `Name == NVDA`, sorts by date and copies
  values verbatim. No second price adjustment (spec: use the supplied close as-is).
* **Facts:** 1 259 sessions, 2013-02-08 → 2018-02-07, no blanks, no invalid rows, no duplicate dates.

### 1.2 Validation rules (`src/nvda/data/validate.py`)
| Rule | Why |
|---|---|
| Date must be `YYYY-MM-DD` and a real calendar date | spec field contract |
| OHLC finite and > 0; `low ≤ open,close ≤ high`; `low ≤ high` | spec field contract |
| Volume: non-negative, integer-valued (`210000000.0` accepted, `10.5` rejected, booleans rejected) | JSON numbers may arrive as floats; only fractional values are invalid |
| Identical duplicate rows collapse to one (flagged) | harmless repetition, no information conflict |
| Conflicting duplicates, or a valid row plus a malformed copy for the same date → the date is rejected | we cannot know which observation is real; picking one would be fabrication |
| Out-of-order rows are flagged and sorted, not rejected | order is a transport property; the date identifies the session |

Alternative rejected: repairing rows (e.g. clipping close into [low, high]) — the spec says reject unsafe
data rather than fabricate observations.

### 1.3 History merge (`src/nvda/data/history.py`)
* A valid bar in the newest snapshot is authoritative for its date (new date → added; different values →
  correction recorded).
* A malformed bar never overwrites a stored valid bar and is never stored; if the date had no valid
  version it stays absent until a later snapshot repairs it.
* Dates outside the current window are kept (separate earlier valid history, as the spec allows).
* Raw responses are archived byte-for-byte and never overwritten (`evidence/snapshots/<session>/<event>.json`),
  so the original received snapshot survives later repairs.
* Storage: SQLite (WAL) on the persistent evidence volume — transactional, survives restarts, no extra service.

### 1.4 Canonical data hash
`data_sha256` follows the contract reference exactly (stable sort by date, sorted keys, compact separators,
`allow_nan=False`); `None` only when serialisation fails (NaN), which only happens on INVALID_DATA events.

### 1.5 DVC storage
* **Options considered:** DagsHub/Google Drive remote (needs accounts and credentials for the evaluator),
  committing the CSV to Git (no versioned hashes), packaged DVC remote inside the repo.
* **Decision:** packaged remote `dvc-storage/` committed to Git. Snapshots are ~44–55 KB, so the cost is
  negligible, and `uv run dvc pull` works from any fresh clone without credentials.
* **Versions:** v1 = sessions to 2017-02-07 (initial training snapshot), v2 = full history to 2018-02-07
  (changed snapshot). Hashes in `evidence/data_versions.json`.

### 1.6 Debugging log
| Problem | Cause | Fix / verification |
|---|---|---|
| `dvc init` crashed: `cannot import name '_DIR_MARK'` | dvc 3.58 imports a private symbol removed in pathspec 1.x | pinned `pathspec==0.12.1` in dev dependencies; `dvc init` succeeds |
| First push went to `../../dvc-storage` (outside the repo) | `dvc remote add` stores paths relative to `.dvc/`, so `../dvc-storage` was rewritten | `dvc remote modify packaged url dvc-storage` (stored as `../dvc-storage`), moved the pushed object, `dvc status -c` in sync |
| Verified reproducible retrieval | deleted `.dvc/cache` and `data/nvda.csv`, ran `dvc pull` | restored file sha256 `4f32dd79…` identical to the original |

## 2. ML design and evaluation

### 2.1 Problem framing
Binary label per session t: UP (1) iff the next **valid** close > close_t, ties DOWN; the final visible row
has no label. Output is `probability_up`; direction is derived (UP iff p > 0.5). Grading uses Brier skill
against the spec baseline, and abstaining on a clean event costs Brier 1, so the design optimises
**calibrated probabilities**, not accuracy.

### 2.2 Features (all from rows ≤ t; `src/nvda/features.py`)
Log returns lag 1–5, mean return over 5/10/20 sessions, return volatility over 5/20, intraday range
`log(high/low)`, body `log(close/open)`, overnight gap `log(open_t/close_{t-1})`, log-volume z-score vs. 20
sessions, log-volume change. All are scale-free, so they behave the same across price regimes and splits.
Calendar arithmetic is never used (the server supplies the next session date).

### 2.3 Evaluation design
Expanding-window walk-forward: first fold after 250 labelled sessions, 60-session test blocks, 1-row purge
between train and test; 16 folds / 960 out-of-sample predictions on the v2 data. Every candidate is scored
on identical rows against the spec baseline (UP fraction of up to 60 visible labels, clipped to [0.05, 0.95]).
Reproduce with `make select-model` → `evidence/model_selection.json`.

| Model (walk-forward, 960 rows) | Brier | Log-loss | Acc. | Skill vs baseline | Folds beating baseline |
|---|---|---|---|---|---|
| spec baseline (60-session UP fraction) | 0.2517 | 0.6967 | 0.503 | 0 | – |
| constant 0.5 | 0.2500 | 0.6931 | 0.452 | – | – |
| expanding prior (no features, control) | 0.2483 | 0.6898 | 0.548 | +1.32 % | 15/16 |
| logreg C=0.001 | 0.2482 | 0.6897 | 0.541 | +1.36 % | 14/16 |
| **logreg C=0.001, recency half-life 250 (chosen)** | **0.2485** | **0.6902** | 0.539 | **+1.26 %** | 14/16 |
| logreg C=0.01 / 0.05 / 0.2 / 1.0 | 0.2508 / 0.2547 / 0.2572 / 0.2584 | | | +0.4 % … −2.7 % | ≤10/16 |
| calibrated gradient boosting (depth 3 / depth 2) | 0.2495 / 0.2499 | | | +0.9 % / +0.7 % | 10–11/16 |

### 2.4 Model choice and honest interpretation
* Next-day direction of a large-cap stock is close to unpredictable from its own OHLCV history. Weakly
  regularised models (C ≥ 0.05) and boosting **overfit** and lose to the long-run prior.
* The intercept-only control matches the best logistic regression, so most of the measurable skill comes
  from estimating the UP rate over a long window rather than the noisy 60-session baseline window. The
  features are kept because they cost nothing measurable and let retraining pick up a genuine regime
  signal (e.g. sustained trend) if the replay introduces one.
* **Recency weighting (half-life 250 sessions)** costs 0.0003 Brier on stable history but lets a retrained
  model adapt to a changed regime much faster than an equally weighted long-run prior. That robustness to
  instructor-introduced shifts is worth more than 0.0003 Brier.
* Alternatives rejected: gradient boosting (worse Brier, less stable, harder to justify), deep/sequence
  models (CPU constraint, tiny dataset, no evidence of signal), price-level regression (the task is a
  calibrated probability).

### 2.5 Results of the real training runs (MLflow, `evidence/dev_training/`)
| Run | Data | Trained through | Holdout (120) Brier model / baseline | Decision |
|---|---|---|---|---|
| `4c55ae34…` | DVC v1 (`c2d75b0`, md5 41d3fbba…) | 2017-02-07 | 0.2488 / 0.2557 | PROMOTED → nvda-v1 |
| `4102db46…` | DVC v2 (`5dcfca1`, md5 42b76342…) | 2018-02-07 | 0.2432 / 0.2483 | PROMOTED → nvda-v2 (beat v1 on 120 unseen rows: 0.2432 vs 0.2445) |

Training is deterministic: rerunning `make train-v1-local && make train-local` from an empty state reproduces
the nvda-v2 artifact byte-for-byte (sha256 `35e4501f…`).

## 3. Model lifecycle: quality gate, promotion, fallback

### 3.1 Quality gate (frozen in `src/nvda/policy.py`, applied in `lifecycle.quality_gate`)
| Check | Threshold | Why |
|---|---|---|
| Holdout size | ≥ 60 of the latest 120 labelled sessions | below ~60 the Brier difference is pure noise |
| Probabilities finite and in [0, 1] | – | contract requirement |
| Candidate Brier ≤ baseline Brier + 0.005 on holdout | 0.005 ≈ one standard error of a 120-row Brier difference (per-row sd ≈ 0.06) | must not be clearly worse than the graded baseline; does not reject on noise |
| Calibration bias \|mean p − mean y\| | ≤ 0.10 | catches systematically shifted probabilities |
| Candidate Brier ≤ incumbent Brier + 0.005 | only on holdout rows **after** the incumbent's training cutoff, ≥ 20 rows | comparing on rows the incumbent trained on would favour it unfairly; skipped and recorded when not fair |
| `trained_through ≤ as_of` | – | no future data in fitting |
| Artifact reload gives identical predictions | – | the file that is promoted is the model that was evaluated |

The evaluated model is fitted on data before the holdout; the deployed artifact is refitted on all
labelled data with the same frozen hyperparameters, so the most recent sessions are not wasted.

### 3.2 Promotion, rejection, fallback
* Pass → artifact copied to `versions/nvda-vN/`, hash re-verified, production pointer replaced atomically
  (`os.replace`), model reloaded and the serving hash recorded in the PROMOTE event.
* Fail → REJECT event with the failed checks; the incumbent keeps serving; rejection recorded in
  `lifecycle.jsonl` and tagged on the MLflow run.
* The production artifact is hash-checked on every load; on mismatch or absence the service falls back to
  the spec baseline predictor (`nvda-baseline-v1`, its own hashed artifact) instead of abstaining, because
  an abstention on a clean event scores Brier 1. `Registry.rollback()` restores the previous version.
* Tests demonstrate promotion, rejection (impossible gate), blocked training, fair incumbent comparison,
  tamper fallback, rollback and restart persistence (`tests/test_promotion.py`).

## 4. Drift and bias detection, automatic retraining

### 4.1 Data drift
* **Statistic:** two-sample Kolmogorov–Smirnov test per monitored feature. It is distribution-free, works
  with small windows and reacts to changes in location, scale and shape.
* **Windows:** recent = last 20 valid sessions; reference = 250 sessions ending at the serving model's
  training cutoff (the data the model learned from). If the reference would overlap the recent window, it
  ends where the recent window starts. At least 30 reference rows are required, otherwise the check is
  reported as `sufficient: false`, not as drift.
* **Features and threshold chosen by measurement** (`scripts/drift_calibration.py` →
  `evidence/drift_calibration.json`). The alert rate on the real 2014–2018 history is an upper bound
  on false alarms (that history contains real regime changes, e.g. the Feb 2018 volatility spike). Shift
  scenarios bootstrap 40 sessions from the last real year and inject the change; 5 seeds each:

| Feature set @ α | Alert rate on real history | Vol ×2 detected after | Volume ×3 detected after | No-shift continuation alerts |
|---|---|---|---|---|
| ret+range+log-volume @ 0.001 | 25.2 % | 9–13 | 9–10 | 0/5 |
| ret+range+volume-z60 @ 0.001 | 16.5 % | 6–13 | 6 | 3/5 |
| ret+range+volume-z60 @ 0.0001 | 7.1 % | 11–15 | 10–11 | 1/5 |
| **ret+range+volume-z20 @ 0.001 (chosen)** | **8.7 %** | **9–13** | **9–12** | **0/5** |
| ret+range @ 0.001 | 6.5 % | 9–13 | never | 0/5 |

  Raw log-volume alarms constantly because NVDA's volume trends naturally; a 20-session volume z-score
  removes the slow trend and still catches level shifts. Return trends (±1 %/day) are only partly caught by
  data drift — the performance/bias check below is the detector for that.
* Malformed rows are removed by validation before drift is computed, so bad data is reported as a
  data-quality failure and never as statistical drift (test: `test_malformed_rows_are_quality_issue_not_drift`).

### 4.2 Performance / bias drift (matured labels only)
* Window: last 20 matured predictions; nothing is judged with fewer than 20 labels.
* **Brier excess:** model rolling Brier − spec-baseline Brier on the same events > 0.02. With per-row
  Brier differences of sd ≈ 0.03, 0.02 over 20 events is ≈ 3 standard errors: the model is clearly worse
  than the graded baseline.
* **Systematic bias:** |mean(p − y)| > 0.25. A model predicting ~0.54 triggers this only if the UP rate over
  20 sessions falls below ~0.29 (probability ≈ 0.4 % under the historical regime), i.e. a real trend change.
* The initial idea (absolute rolling Brier > 0.30) was dropped: a model that predicts close to 0.5 can
  never exceed 0.29, so it could never fire.

### 4.3 Alert → retraining
* An alert is **new and actionable** on its rising edge, or again after 10 further events if it persists
  (cooldown stops a persisting alert retraining on every event).
* Every actionable alert emits RETRAIN_REQUESTED with the triggering DRIFT_CHECK evidence ID.
* Retraining needs ≥ 310 labelled rows (250 to train + at least 60 to hold out) **and** ≥ 5
  labels matured after the incumbent's cutoff; otherwise TRAIN/BLOCKED is recorded and the request stays
  pending (persisted to disk, survives restarts) and is retried on every following event.
* Training runs in a background thread; the agent keeps polling and predicting meanwhile.
* The outcome goes through the same frozen quality gate (§3); the TRAIN evidence carries trigger evidence ID,
  data hash and label cutoff; PROMOTE/REJECT carry old/new versions and hashes.

### 4.4 Debugging log
| Problem | Cause | Fix |
|---|---|---|
| Synthetic volume-shift test did not detect a 6× shift | the synthetic fixture draws volumes uniformly at random (far noisier than real volume), and a 20-session z-score absorbs a level shift within ~20 sessions | probed a 60-session z-score: stronger on synthetic data but 16.5 % alert rate on real history → kept z20; moved the test to real history + bootstrapped continuation, matching the calibration |
| Retrain test setup was "rejected" | the gate correctly rejected a synthetic model (holdout UP rate 0.60 vs mean p 0.47 → bias −0.13 > 0.10) | test setup relaxes the gate only to create an incumbent; the gate itself is unchanged |

## 5. Central API client and local mock server

### 5.1 Client (`src/nvda/agent/client.py`)
* One small class wraps every central call. Base URL is configured without `/v1`; every request carries
  `Authorization: Bearer …`; POST bodies carry `Content-Type: application/json`. The token never appears in
  `repr`, logs or attempt records.
* **Offline isolation by construction:** `MarketClient.from_settings` refuses offline mode, so no offline
  code path can obtain an object able to reach a central URL. Replay without URL/token/session fails with
  a `ConfigError` naming the missing variables.
* `GET /v1/bars` keeps the **raw response bytes** so the agent can archive the snapshot exactly as
  received; bars are passed on untouched (validation is the agent's job, malformed rows included).
  Unknown response keys are ignored; only documented fields are read.
* **Error classes follow the contract:** 401/403 `AuthError` (configuration, never retried),
  409 `ConflictError` (closed/stale/conflict, never retried), 413/422/other 4xx `ContractError` (our bug,
  never retried), 429/503/5xx/transport/non-JSON `TransientError` (retried).
* **Retries send identical bytes.** The envelope is serialised once (`allow_nan=False`, so a NaN can never
  leave the process) and the same bytes are re-sent. Retries back off 0.5 s → 8 s, use `Retry-After` when
  given (seconds or HTTP-date), and stop when the next attempt could not finish 1 s before the deadline.
  A 2xx without a `receipt_id` is never counted as accepted. 200 (identical retry) is accepted and flagged
  `replayed`.
* **Server time is authoritative:** the offset to the server `Date` header is tracked (only if > 1 s,
  the header's resolution) and deadlines are compared with estimated server time.
* Every attempt is reported through an `on_attempt` callback with the fields `predictions.jsonl` /
  `agent_receipts.jsonl` need (attempt_no, timestamp, http_status or null, receipt, error).
* Evidence envelopes over 64 KiB are refused locally instead of spending a request on a 413.
* GETs are single attempts: the poll loop simply polls again at the advertised interval, which is the
  retry for reads.

### 5.2 Mock server (`mock_server/`)
* Standalone FastAPI app (standard library + FastAPI only; it does not import the agent) so it tests the
  contract, not our own assumptions shared through code.
* Phase machine WAITING → (OPEN i → CLOSED i)×N → FINISHED, on the clock (`MOCK_AUTO_ADVANCE=1`) or by
  `POST /admin/advance`. WAITING serves the development CSV with null event fields; FINISHED returns null
  event/next_session/deadline, the final target-day bar and an `evidence_deadline_utc`.
* Replay bars continue after 2018-02-07 as a seeded random walk with drift, volatility and volume taken
  from the last 250 real rows, on business days; `next_session` comes from the server.
* Server-side checks mirror the contract: bearer token (401), roll/session identity (403), event must be
  OPEN and before its deadline (409), idempotency on (session, roll, event) and (session, roll,
  evidence_id) → 201 / 200 original receipt / 409, full schema validation (422: probability range,
  direction consistency, null data hash only for INVALID_DATA, trained_through ≤ as_of …), 413 above
  64 KiB, evidence after its cutoff → 409.
* **Scenarios** (`MOCK_SCENARIOS="3:null_close,5:vol_shift+volume_shift"`): malformed newest bar
  (`null_close`, `string_close`, `negative_volume`, `bad_ohlc`, `duplicate_date`, `missing_field`) repaired
  on the next release; `vol_shift` (σ×3), `volume_shift` (×4), `trend_shift` (+1 %/day) from an event
  onwards; `stale_bars` (first `/v1/bars` of an event returns the previous event, i.e. the event changed
  between `/session` and `/bars`). Transient failures: random (`MOCK_FLAKY="503:0.1,429:0.05"`) or
  deterministic (`POST /admin/fail-next`); 429 carries `Retry-After: 1`.
* `GET /admin/state` reports accepted records, truth for matured events, missed events and evidence by
  action, which is useful for the end-to-end demo later.
* Rejected alternative: generating replay bars by resampling real history. A seeded parametric walk makes
  the shift scenarios exact and reproducible, and the drift calibration already used real-history
  bootstraps.

### 5.3 Debugging log
| Problem | Cause | Fix |
|---|---|---|
| Event deadline wrong after a manual advance (found in review before tests) | deadline was reconstructed from the CLOSED step's start minus the window, which only holds when phases advance on the clock | store the OPEN time explicitly and derive the deadline from it |
| Mock Dockerfile not built | Docker Desktop WSL integration still off (`docker` not reachable from WSL) | Dockerfile written; built and committed in step 8 when Docker is available |

## 6. The agent loop

### 6.1 Exactly one decision per event
* The envelope is **persisted before it is sent** (`agent.db`, table `submissions`, key session+event).
  An event that already has a row is never decided again: a pending row is re-sent byte-for-byte, an
  accepted one is left alone, a rejected one (409/422/401/403) is not retried. A restart therefore
  cannot change an accepted decision, and a lost receipt is recovered by an identical retry (200).
* Pending envelopes of earlier events get one identical retry per poll, including in CLOSED/FINISHED,
  purely to recover a receipt; no new decision is ever made outside OPEN.
* `predictions.jsonl` gets one line per HTTP attempt; `attempt_no` is counted in the database, so it keeps
  increasing across restarts.

### 6.2 Order of work for an OPEN event
FETCH → verify (session, event, as_of) of the bars response against the session response (mismatch: the
snapshot is archived as `<event>-discarded.json`, not used, and the agent re-polls after 0.5 s) → archive
raw bytes → `data_sha256` of the received bars → VALIDATE → merge into history → settle labels →
DRIFT_CHECK (always, also sent centrally) → RETRAIN_REQUESTED if actionable → retrain controller (background)
→ PREDICT / ABSTAIN → persist → SUBMIT. Latency (`latency_seconds`) runs from the start of processing to the
end of submission; polling time is excluded.

### 6.3 What is served
* Production model, unless performance drift is active **for that model version**: then the spec baseline
  (`nvda-baseline-v1`) is served, still as PREDICTED/OK, because the drift check has just shown the
  baseline is better on matured labels. The production probability is still logged for monitoring.
* Matured labels are attributed to the production version that made them, and performance drift is judged
  per version, so a newly promoted model starts with a clean record and is judged after 20 of its own
  matured predictions.
* A model whose `trained_through` is after the event's `as_of` is never served nor cited in the envelope
  (found by a test: the mock rejected such an envelope with 422).
* Abstain only when needed: as_of bar missing/invalid or snapshot not hashable → INVALID_DATA (the only case
  in which `data_sha256` may be null); fewer than 22 valid rows or features not computable →
  INSUFFICIENT_DATA; no model and no baseline → MODEL_UNAVAILABLE. Ordinary uncertainty never abstains.
* `target_date` is always the server's `next_session`.

### 6.4 Labels
A prediction's label is settled when both the as_of bar and the target_date bar are valid in history
(using repaired values if a bar was corrected). A target bar that stays malformed leaves the label
unsettled; it is never guessed from a later date.

### 6.5 Evidence delivery
Every agent event is queued as its central envelope in `agent.db/outbox` and sent by a separate thread,
so predictions are never delayed by evidence. Transient failures stay queued; the outbox backs off only while
nothing gets through (1 s doubling to 10 s, reset by any delivery). After `evidence_deadline_utc` the rest is
marked EXPIRED. Every attempt is written to `agent_receipts.jsonl`. Envelopes over 64 KiB keep their small
fields and point to the full local record. Numpy values and NaN are converted to plain JSON first.

### 6.6 Startup, offline mode, errors
* Bootstrap: if there is no production model, train on DATASET_PATH through the quality gate; if that is
  rejected, the baseline serves (never abstain on clean data).
* Offline mode never builds a central client. It makes one local prediction for the last CSV date
  (shown by the API, never submitted, not written to `predictions.jsonl`).
* Replay without URL/token/session → CONFIG_ERROR, `ready()` false, no polling.
* 401/403 on polling → AUTH_ERROR, re-checked every 30 s; transient poll errors → retry at the poll
  interval. Errors are logged once per distinct condition, not on every poll.

### 6.7 Debugging log
| Problem | Cause | Fix |
|---|---|---|
| Live run: `evt-0001` missed, every attempt crashed with `database is locked` | history store and agent state shared `state.db`; the history merge used a deferred `BEGIN`, read, then tried to write while the outbox thread had written; SQLite fails such an upgrade at once instead of waiting | history merge uses `BEGIN IMMEDIATE`; agent state moved to its own `agent.db`; explicit 30 s busy timeout; regression test with two concurrent writers (fails on the old code) |
| Live run: 18 of 45 evidence envelopes expired at a short cutoff | any transient failure made the outbox back off exponentially even when the same pass delivered other envelopes | back off only when nothing got through; cap 10 s. Re-run: 37/37 delivered under 20 % injected failures |
| Test: abstention rejected with 422 | abstention cited the production model, trained after the event's as_of | models trained after as_of are neither served nor cited |
| Mock reported a missed event only after the next bar was released | report used released bars instead of the event window | an event counts as missed once its OPEN window has ended |

## 7. Student API, metrics and the connection setup page

### 7.1 Endpoints (port 8000)
`/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/metrics` as the contract lists them (module
docstring of `nvda/api/app.py`). The agent runs as a thread started by the FastAPI lifespan, so
`docker compose up` alone starts the listener. `/ready` is 200 when a model can serve (production, or the
baseline fallback) and the configuration is usable; replay without a connection is 503. `/health` answers
even when the settings cannot be loaded at all (roll_no from the raw environment, or null).
`/prediction/latest` returns the last attempted envelope (in offline mode the local prediction), 404 before
the first. `state`/`last_action` strings are documented in `nvda/agent/loop.py`.

### 7.2 Metrics come from the database, not from process memory
A custom Prometheus collector reads `agent.db` (counters, submissions, labels, outbox) and the registry at
scrape time. Counters survive container restarts with no restore step, and the API cannot disagree with what
the agent recorded. Every series is exposed (as 0) before the first event. The latency histogram is rebuilt
from each submission's persisted `latency_seconds`; buckets 0.05 s to 120 s (processing normally takes
0.1 to 0.3 s; the deadline is minutes away).
Extras: `nvda_agent_state{state}`, `nvda_ready`, `nvda_model_info{version,kind,trained_through}`,
`nvda_drift_ks_statistic`, `nvda_drift_min_p_value`, `nvda_rolling_brier{predictor}`, `nvda_matured_labels`,
`nvda_last_event_age_seconds`, `nvda_evidence_outbox{status}`, `nvda_poll_failures_total`,
`nvda_fetch_mismatches_total`, `nvda_drift_alerts_total`, `nvda_evidence_accepted_total`,
`nvda_evidence_failures_total`. Values that do not exist yet are NaN, not 0, so a dashboard does not
show a fake Brier of 0.
Rejected: prometheus_client counters incremented in the loop (lost on restart, needs a restore step and
can double-count).

### 7.3 Connection setup page (user decisions, 2026-12-05)
* `GET /` shows the status and, in replay mode, a modal for **API URL, token and session ID**. It opens by
  itself in CONFIG_ERROR, AUTH_ERROR and SESSION_MISMATCH; "Change connection" opens it any time.
  Values from `.env` are pre-filled; the token is never sent back (a blank token keeps the current one).
* `POST /setup/connection` checks the URL format (http(s), no `/v1`), calls `GET /v1/session` with the token
  (401/403 → "token rejected", transport/5xx → "unreachable") and requires the server's session ID to equal
  the one given. Only then is it saved to `<EVIDENCE_PATH>/connection.json` (mode 600) and used.
* **Saved values win over `.env` on restart** (user's choice). "Use .env values" (`DELETE
  /setup/connection`) deletes the file and goes back to `.env`. `connection.json` is gitignored and must be
  left out of any evidence export.
* Only active with `DATA_MODE=replay`. An offline deployment answers 409 and keeps running offline (user:
  default; an offline→replay switch from the page can be added later).
* Port 8000 is published on `127.0.0.1` by default (compose, step 8) because the page is unauthenticated;
  `API_BIND=0.0.0.0` in `.env` only if the instructor must open it from another machine (user accepted).
* `.env` remains the automatic path: complete credentials start the listener with no clicks.
* The page changes connection settings only; the frozen policy is not reachable from it.

### 7.4 Switching connection: replace the agent, do not mutate it
The plan said `Agent.reconfigure(...)`. Built instead: `AgentSupervisor` stops the old agent completely
(`Agent.close()`: poll thread, outbox thread, background retrain, then closes its SQLite handles) and starts
a new `Agent` on the same EVIDENCE_PATH/MODELS_PATH. All state is on disk, so the new agent continues from
the same submissions, labels, counters, outbox and history. Reason: an in-place change would have to swap
the client under a running poll loop, outbox and retrain thread; replacing the object has no such races.
If the old agent cannot stop within 60 s (e.g. a submission still retrying), the switch answers 409
"try again", because two agents must never decide the same event.

### 7.5 Debugging log
| Problem | Cause | Fix |
|---|---|---|
| Test could not find `nvda_prediction_latency_seconds_bucket` | histogram buckets always carry an `le` label | test looks for the `le="+Inf"` series |
| Ruff F811 in `tests/test_api.py` | helper parameters named `world` shadowed the imported fixture | renamed the helper parameters |

Live check (real uvicorn mock + `python -m nvda.api`, replay with an empty `.env`): CONFIG_ERROR and
`/ready` 503 → wrong token rejected (401, nothing saved) → correct values saved (mode 600) → 3 events,
0 missed, the null-close event abstained as INVALID_DATA, 16/16 evidence accepted → API restarted with the
same empty `.env`: the saved connection was used, counters unchanged. The token appeared in no log or
evidence file except `connection.json`.

## 8. Containers and Compose

### 8.1 Services and state
`compose.yaml`: `app` (agent + API, port 8000), `mlflow` (ghcr.io/mlflow/mlflow:v2.19.0, SQLite backend,
artifacts served by the tracking server so the app needs no shared artifact folder) and `mock-market` (profile
`mock`, development only). Prometheus, Alertmanager and Grafana join in step 9 together with their
configuration. Named volumes `evidence`, `models`, `mlflow` hold all state; `docker compose down` keeps them
(checked: after down/up the agent served `nvda-v2` with its history, counters and submissions intact).
`restart: unless-stopped` everywhere; the app waits for MLflow to be healthy so the bootstrap run is tracked
(tracking never blocks or fails the agent if MLflow is down later).
Ports: app on `${API_BIND:-127.0.0.1}:8000` (decision 7.3), MLflow UI on `127.0.0.1:${MLFLOW_PORT:-5000}`,
mock on `127.0.0.1:8080`. Containers talk over the Compose network (`http://mlflow:5000`,
`http://mock-market:8080`).

### 8.2 Image
`python:3.12-slim` + uv (same version as the lock file's), `uv sync --locked --no-dev --group test`: runtime
dependencies plus pytest so `make test` runs inside the deployment, but no DVC (a new `test` dependency
group; `dev` includes it and adds DVC for the host). Runs as non-root `app` (uid 10001), including
`docker compose exec`, so `make train` never leaves root-owned files in the volumes. Health check on `/health`.
`.dockerignore` keeps `.env`, `.git`, local state, the raw multi-ticker CSV and the docs out of the build
context.

### 8.3 Dataset in a fresh clone
`data/nvda.csv` is DVC-tracked, so a fresh clone does not have it and `docker compose up` must still work.
Both images restore it at build time from the packaged DVC remote (`scripts/restore_dataset.py`, standard
library only: md5 from `data/nvda.csv.dvc`, copy from `dvc-storage/`, md5 checked, build fails on mismatch).
`./data` is mounted read-only at `/data` (DATASET_PATH=/data/nvda.csv); only if nothing is there does the
app use the packaged copy (`DATASET_FALLBACK=/app/data/nvda.csv`, `Settings.dataset_file`), which is the
same DVC version. Rejected: restoring into the bind mount at start (needs root to write to the host
folder) and requiring `dvc pull` before `docker compose up` (a manual step the spec does not allow).

### 8.4 Model reload across processes
`make train` runs `python -m nvda.train` in a second process next to the agent. The agent's registry cached
its production model and never looked at the pointer again, so the new model would only be served after a
restart. `Registry.current()` now re-reads the small `production.json` on every call and loads (and
hash-checks) the artifact only when the pointer changed. The comparison uses version **and** sha256: training
twice on the same data gives byte-identical artifacts, and comparing the hash alone kept reporting the old
version (found by the regression test).

### 8.5 Debugging log
| Problem | Cause | Fix |
|---|---|---|
| `SLACK_WEBHOOK_URL` inside the container was the text of a comment | `.env.example` had `KEY=   # comment`; Compose takes the comment as the value when the value is empty | every comment on its own line, with a warning at the top of `.env.example` |
| Containerised mock session: `evt-0001` missed | after a failed session poll the agent waited POLL_SECONDS (5 s) instead of the server's `poll_seconds` (1 s); three injected 503s outlasted the 8 s window | the server's interval is remembered and paces retries too (Retry-After still wins if longer); regression test. Re-run: 4/4 events, 0 missed with 5 poll failures |
| `make train` promoted `nvda-v2`, but the API kept showing `nvda-v1` | registry cached the production handle (8.4) | pointer re-read on every call; test fails on the old code |
| Regression test for 8.4 passed on the old code at first | the agent's registry had no model loaded yet, so it re-read the pointer anyway | test now loads v1 first, then promotes v2 from another registry |
| Log noise: MLflow git warning, one httpx line per request | no git in the image; httpx logs at INFO | `GIT_PYTHON_REFRESH=quiet`; httpx logger at WARNING |

Checks run: image build; offline boot (bootstrap trained and promoted, run with 30 metrics + artifacts in
the MLflow server); `make test` in the container (186 passed); `make train` in the container (promoted,
served live without restart); `docker compose down` + `up` (state kept); replay against the containerised
mock in a separate Compose project with its own volumes (removed afterwards, so no mock submissions are
in the real evidence volume).

## 9. Monitoring: Prometheus, Alertmanager, Grafana

### 9.1 Prometheus
* Scrapes `app:8000/metrics` every 15 s (evaluation interval also 15 s). The app's custom collector reads
  all counters from `agent.db` at scrape time (§7.2), so there is no extra `/metrics` instrumentation.
* Alert rules file with four rules: `DataValidationFailures` (rate > 0 over 5 m), `DriftDetected`
  (gauge = 1), `SubmissionFailures` (rate > 0 over 5 m, severity critical), `AppDown` (target down for 1 m,
  severity critical). Alerts route to Alertmanager.
* Data retained 30 d (`--storage.tsdb.retention.time`); named volume `prometheus`.

### 9.2 Alertmanager and Slack
* Alertmanager cannot expand environment variables in its YAML config. The solution is an entrypoint
  shell script (`monitoring/alertmanager/entrypoint.sh`) that writes `$SLACK_WEBHOOK_URL` from the
  container environment to `/tmp/slack_webhook_url`, which the config reads via `api_url_file`.
* The alertmanager image runs as nobody; `/tmp` is writable without privilege.
* If `SLACK_WEBHOOK_URL` is unset, a placeholder URL is written and a warning logged — Alertmanager starts
  but Slack delivery silently fails. This avoids a crash when no webhook is configured.
* Route: group by alertname, 10 s group wait, 1 m group interval, 4 h repeat.
* Rejected: templating the YAML with `envsubst` (requires installing `gettext` in the image; the
  `api_url_file` approach is a first-class Alertmanager feature).

### 9.3 Grafana
* Provisioned datasource (Prometheus at `http://prometheus:9090`) and dashboard provider pointing at
  `/var/lib/grafana/dashboards`. The dashboard JSON (`monitoring/grafana/dashboards/nvda.json`) has 17
  panels covering: agent state, model served, ready/drift status tiles, predictions accepted, submission
  failures, poll/fetch errors, data validation failures, drift KS statistic, drift alerts, prediction
  latency percentiles, rolling Brier (model vs baseline), matured labels, last event age, model retrains
  by outcome, evidence outbox by status, evidence delivery.
* Default admin credentials `admin:admin` (local-only deployment, port 3000 on 127.0.0.1).
* Named volume `grafana` persists user changes (annotations, etc.) across restarts.

### 9.4 Compose integration
All three services are added without a profile (they start with `docker compose up`). The mock-market
service retains its `mock` profile. New named volumes: `prometheus`, `alertmanager`, `grafana`.
Alertmanager receives `.env` via `env_file` to get `SLACK_WEBHOOK_URL`.

## 10. CI/CD

### 10.1 GitHub Actions workflow (`.github/workflows/ci.yml`)
* Triggers: push to `main` or `v*` tags, and pull requests to `main`.
* **Test job:** `ubuntu-latest`, `astral-sh/setup-uv@v4` (pinned to 0.12.22 to match the lock file),
  `uv sync --locked --group test`, dataset restored via `scripts/restore_dataset.py` (no DVC binary
  needed in CI — the packaged remote is in the repo), `ruff check --select F`, `pytest -q`.
* **Build-and-push job:** runs only on push (not PRs), after test passes. Logs into
  `ghcr.io` with `GITHUB_TOKEN` (no extra secrets). Uses `docker/metadata-action` for tags:
  short SHA, `latest` on the default branch, semver on `v*` tags. `docker/build-push-action` builds
  and pushes.
* Rejected: DVC in CI (adds a large dependency for a 55 KB file already packaged in the repo);
  caching Docker layers (adds complexity, not needed for a small image); multi-platform builds
  (only amd64 is needed).

## 12. Documentation, evidence and freeze

### 12.1 README
Covers quick start (offline and replay), test/train commands, architecture diagram,
source-module table, data versioning, model description with honest interpretation,
quality gate, drift detection, monitoring, CI/CD, and a limitations/disclaimer section
(not investment advice, small edge, inherent uncertainty).

### 12.2 submission.json
All keys from the spec: `roll_no`, `repo_url`, `plan_path`, `compose_path`,
`test_command`, `train_command`, `evidence_path`, `prompt_log_path`,
`model_manifest_path`, `ci_workflow_path`, `challenge_path`. The final commit SHA is
submitted outside the file.

### 12.3 challenge.md
Drift diagnosis and verification exercise: explains what the detector measures, how to
identify the triggering feature, how to distinguish true positives from false alarms,
how the retrain pipeline responds, and how the quality gate prevents regression. Includes
verification commands and evidence references.

### 12.4 Evidence
* `evidence/dev_training/` — MLflow run exports, model manifest, agent events, lifecycle
* `evidence/data_versions.json` — DVC snapshot metadata
* `evidence/drift_calibration.json` — drift threshold calibration
* `evidence/model_selection.json` — walk-forward model comparison
* `evidence/slack/alert_proof.png` — Slack alert screenshot (AppDown)
* `connection.json` excluded from evidence (contains redacted token, file mode 600)

### 12.5 Prompt log reflection (P020)
Seven issues caught during development, all by tests or live runs rather than
proactively by the AI. The SQLite locking bug (step 6) and the registry caching
oversight (step 8) were the most consequential — both required design changes rather
than simple fixes. See DECISIONS.md debugging logs in sections 1.6, 6.7, 8.5.
