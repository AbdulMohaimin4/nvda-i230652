"""Prometheus metrics, computed from the agent's durable state at scrape time.

Nothing is counted in process memory: every value is read from ``agent.db`` (counters, submissions,
labels, outbox) or the model registry when Prometheus scrapes. Restarting the container therefore never
resets a counter, and the API process cannot drift from what the agent actually recorded. Every series is
exposed (as 0) before the first event.

Required names (lab contract): nvda_predictions_total{status}, nvda_data_validation_failures_total,
nvda_drift_detected, nvda_model_retrains_total{outcome}, nvda_prediction_latency_seconds,
nvda_submission_failures_total. Everything else is an extra.
"""
from __future__ import annotations

import math
import time
from datetime import datetime

from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, HistogramMetricFamily

from nvda.agent.loop import STATES

# event processing (fetch -> receipt) is normally well under a second; the deadline is minutes away
LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)

# extra counters kept in agent.db: (counter name in state, metric name, help)
EXTRA_COUNTERS = (
    ("poll_failures_total", "nvda_poll_failures", "Failed GET /v1/session polls (transport, 429/5xx)."),
    ("fetch_mismatches_total", "nvda_fetch_mismatches",
     "Bars snapshots discarded because session/event/as_of differed from the session poll."),
    ("drift_alerts_total", "nvda_drift_alerts", "Actionable drift alerts (each one requests a retrain)."),
    ("evidence_accepted_total", "nvda_evidence_accepted", "Agent-event envelopes accepted centrally."),
    ("evidence_failures_total", "nvda_evidence_failures", "Failed agent-event deliveries (any reason)."),
)


def _num(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x


def histogram_buckets(values: list[float], bounds=LATENCY_BUCKETS) -> list[tuple[str, float]]:
    out = [(repr(float(b)), float(sum(v <= b for v in values))) for b in bounds]
    return out + [("+Inf", float(len(values)))]


class AgentCollector:
    def __init__(self, supervisor):
        self.supervisor = supervisor

    def collect(self):
        agent = self.supervisor.agent
        state = agent.state if agent is not None else None
        counters = state.counters() if state is not None else {}

        def counter(name: str, metric: str, help_text: str):
            c = CounterMetricFamily(metric, help_text)
            c.add_metric([], counters.get(name, 0.0))
            return c

        # ---------------------------------------------------------------- required
        accepted = state.accepted_counts() if state is not None else {"PREDICTED": 0, "ABSTAINED": 0}
        c = CounterMetricFamily("nvda_predictions", "Prediction records accepted by the central API, by status.",
                                labels=["status"])
        for status in ("PREDICTED", "ABSTAINED"):
            c.add_metric([status], float(accepted.get(status, 0)))
        yield c

        yield counter("validation_failures_total", "nvda_data_validation_failures",
                      "Snapshots that contained at least one invalid bar (rejected, never repaired).")

        g = GaugeMetricFamily("nvda_drift_detected", "1 if the latest drift check detected data or performance "
                                                     "drift, else 0.")
        g.add_metric([], 1.0 if state is not None and state.get("drift_detected") else 0.0)
        yield g

        c = CounterMetricFamily("nvda_model_retrains", "Retraining cycles by quality-gate outcome.",
                                labels=["outcome"])
        for outcome in ("promoted", "rejected", "failed"):
            c.add_metric([outcome], counters.get(f"retrains_{outcome}_total", 0.0))
        yield c

        lat = state.latencies() if state is not None else []
        h = HistogramMetricFamily("nvda_prediction_latency_seconds",
                                  "Event processing time from bars fetch to submission result (excludes polling).")
        h.add_metric([], histogram_buckets(lat), sum_value=float(sum(lat)))
        yield h

        yield counter("submission_failures_total", "nvda_submission_failures",
                      "Prediction submissions that ended without a receipt (retried or rejected).")

        # ---------------------------------------------------------------- extras
        for name, metric, help_text in EXTRA_COUNTERS:
            yield counter(name, metric, help_text)

        g = GaugeMetricFamily("nvda_agent_state", "Current agent state (1 for the active state).", labels=["state"])
        current = agent.status_state if agent is not None else "CONFIG_ERROR"
        for s in STATES:
            g.add_metric([s], 1.0 if s == current else 0.0)
        yield g

        g = GaugeMetricFamily("nvda_ready", "1 if /ready reports ready.")
        g.add_metric([], 1.0 if agent is not None and agent.ready() else 0.0)
        yield g

        g = GaugeMetricFamily("nvda_model_info", "Model currently served (production, else baseline fallback).",
                              labels=["version", "kind", "trained_through"])
        handle = agent.serving() if agent is not None else None
        if handle is not None:
            g.add_metric([handle.version, handle.kind, handle.trained_through or ""], 1.0)
        yield g

        drift = (state.get("last_drift") if state is not None else None) or {}
        g = GaugeMetricFamily("nvda_drift_ks_statistic", "Largest KS statistic of the latest drift check.")
        g.add_metric([], _num(drift.get("statistic")))
        yield g
        g = GaugeMetricFamily("nvda_drift_min_p_value", "Smallest KS p-value of the latest drift check.")
        g.add_metric([], _num(drift.get("min_p_value")))
        yield g
        g = GaugeMetricFamily("nvda_rolling_brier", "Brier score on the latest matured labels (performance "
                                                    "window), production model vs baseline.", labels=["predictor"])
        g.add_metric(["model"], _num(drift.get("model_brier")))
        g.add_metric(["baseline"], _num(drift.get("baseline_brier")))
        yield g
        g = GaugeMetricFamily("nvda_matured_labels", "Settled labels in the latest performance window.")
        g.add_metric([], _num(drift.get("perf_labels") or 0))
        yield g

        g = GaugeMetricFamily("nvda_last_event_age_seconds", "Seconds since the latest decided event "
                                                             "(NaN before the first event).")
        latest = state.latest_submission() if state is not None else None
        age = math.nan
        if latest and latest.get("created_at"):
            try:
                age = time.time() - datetime.fromisoformat(latest["created_at"].replace("Z", "+00:00")).timestamp()
            except ValueError:
                pass
        g.add_metric([], age)
        yield g

        g = GaugeMetricFamily("nvda_evidence_outbox", "Agent-event envelopes in the outbox by status.",
                              labels=["status"])
        outbox = state.outbox_counts() if state is not None else {}
        for status in ("PENDING", "ACCEPTED", "FAILED", "EXPIRED"):
            g.add_metric([status], float(outbox.get(status, 0)))
        yield g


def build_registry(supervisor) -> CollectorRegistry:
    registry = CollectorRegistry(auto_describe=False)
    registry.register(AgentCollector(supervisor))
    return registry


def render(registry: CollectorRegistry) -> bytes:
    return generate_latest(registry)
