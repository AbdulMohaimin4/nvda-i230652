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
