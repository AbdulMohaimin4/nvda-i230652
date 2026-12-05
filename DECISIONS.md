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
