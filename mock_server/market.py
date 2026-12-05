"""Synthetic replay market for the local mock of the central API (development only).

Pure standard library so the mock image stays tiny and independent of the agent's code.

The replay continues after the last row of the development CSV with a seeded random walk whose
volatility, drift and volume are estimated from the last 250 real rows. Scenarios change the
behaviour from a given event onwards (shifts) or damage the newly released bar of one event
(malformed rows, repaired on the next release), so the agent can be exercised against every case
the contract warns about.
"""
from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

SHIFTS = {"vol_shift", "volume_shift", "trend_shift"}
MALFORMED = {"null_close", "negative_volume", "bad_ohlc", "duplicate_date", "string_close",
             "missing_field"}
ONCE = {"stale_bars"}  # first GET /v1/bars of the event returns the previous event's snapshot
SCENARIOS = SHIFTS | MALFORMED | ONCE


def read_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append({"date": r["date"], "open": float(r["open"]), "high": float(r["high"]),
                         "low": float(r["low"]), "close": float(r["close"]),
                         "volume": int(float(r["volume"]))})
    return rows


def parse_scenarios(spec: str) -> dict[int, set[str]]:
    """``"3:null_close,5:vol_shift+volume_shift"`` -> {3: {"null_close"}, 5: {...}} (1-based events)."""
    out: dict[int, set[str]] = {}
    for part in filter(None, (p.strip() for p in (spec or "").split(","))):
        idx, _, names = part.partition(":")
        event = int(idx)
        if event < 1:
            raise ValueError(f"scenario event index must be >= 1: {part!r}")
        for name in filter(None, names.split("+")):
            if name not in SCENARIOS:
                raise ValueError(f"unknown scenario {name!r}; known: {sorted(SCENARIOS)}")
            out.setdefault(event, set()).add(name)
    return out


def next_business_day(d: date) -> date:
    d += timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


@dataclass
class Market:
    """History (warm-up) + ``n_events + 1`` synthetic bars; event i (1-based) releases bar i."""
    history: list[dict]
    n_events: int
    seed: int = 7
    scenarios: dict[int, set[str]] = field(default_factory=dict)
    replay: list[dict] = field(init=False)

    def __post_init__(self):
        if len(self.history) < 30:
            raise ValueError("warm-up history needs at least 30 rows")
        if self.n_events < 1:
            raise ValueError("need at least one event")
        self.replay = self._generate()

    # ------------------------------------------------------------------ generation

    def _active_shifts(self, event: int) -> set[str]:
        return {s for e, names in self.scenarios.items() if e <= event for s in names & SHIFTS}

    def _generate(self) -> list[dict]:
        rng = random.Random(self.seed)
        tail = self.history[-250:]
        rets = [math.log(b["close"] / a["close"]) for a, b in zip(tail, tail[1:])]
        mu, sigma = statistics.fmean(rets), statistics.pstdev(rets)
        log_vol = [math.log(max(r["volume"], 1)) for r in tail]
        v_mu, v_sigma = statistics.fmean(log_vol), statistics.pstdev(log_vol)

        out, prev_close = [], self.history[-1]["close"]
        day = date.fromisoformat(self.history[-1]["date"])
        for i in range(1, self.n_events + 2):
            shifts = self._active_shifts(i)
            s = sigma * (3.0 if "vol_shift" in shifts else 1.0)
            m = mu + (0.01 if "trend_shift" in shifts else 0.0)
            vol_mult = 4.0 if "volume_shift" in shifts else 1.0
            day = next_business_day(day)
            open_ = prev_close * math.exp(rng.gauss(0, s / 3))
            close = prev_close * math.exp(rng.gauss(m, s))
            high = max(open_, close) * (1 + abs(rng.gauss(0, s / 2)))
            low = min(open_, close) * (1 - abs(rng.gauss(0, s / 2)))
            volume = int(math.exp(rng.gauss(v_mu, v_sigma)) * vol_mult)
            out.append({"date": day.isoformat(), "open": round(open_, 4), "high": round(high, 4),
                        "low": round(low, 4), "close": round(close, 4), "volume": volume})
            prev_close = close
        return out

    # ------------------------------------------------------------------ views

    def as_of(self, event: int) -> str:
        return self.replay[event - 1]["date"]

    def next_session(self, event: int) -> str:
        return self.replay[event]["date"]

    def final_date(self) -> str:
        return self.replay[-1]["date"]

    def snapshot(self, released: int, limit: int) -> list[dict]:
        """Bars visible after ``released`` replay bars (0 = warm-up only), last ``limit`` rows.

        Only the newest bar of an event can be damaged; the next release shows it repaired.
        """
        rows = [dict(r) for r in self.history] + [dict(r) for r in self.replay[:released]]
        if 1 <= released <= self.n_events:
            rows = self._damage(rows, self.scenarios.get(released, set()) & MALFORMED)
        return rows[-limit:]

    @staticmethod
    def _damage(rows: list[dict], kinds: set[str]) -> list[dict]:
        last = rows[-1]
        if "null_close" in kinds:
            last["close"] = None
        if "string_close" in kinds:
            last["close"] = "n/a"
        if "negative_volume" in kinds:
            last["volume"] = -abs(last["volume"]) or -1
        if "bad_ohlc" in kinds:
            last["high"], last["low"] = last["low"] * 0.9, last["high"] * 1.1
        if "missing_field" in kinds:
            last.pop("open", None)
        if "duplicate_date" in kinds:
            twin = dict(last)
            twin["close"] = (twin["close"] if isinstance(twin["close"], (int, float)) else 1.0) * 1.05
            rows.append(twin)
        return rows

    def truth(self, event: int) -> str | None:
        """Direction of next_session close vs as_of close (ties DOWN); for the mock's report only."""
        if event < 1 or event > self.n_events:
            return None
        return "UP" if self.replay[event]["close"] > self.replay[event - 1]["close"] else "DOWN"
