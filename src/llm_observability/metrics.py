"""Prometheus metrics for LLM calls (prometheus_client).

Metrics exposed (all under a per-instance Registry so tests stay isolated):

* ``llm_requests_total{model, status}`` -- Counter, calls by outcome.
* ``llm_request_latency_seconds{model}`` -- Histogram of call latency.
* ``llm_errors_total{model, error_type}`` -- Counter of failed calls.
* ``llm_tokens_total{model, direction}`` -- Counter of input/output tokens.
* ``llm_judge_score{model}`` -- Histogram of LLM-as-a-judge scores (0/1).
* ``llm_drift_psi{feature}`` -- Gauge, last computed PSI per drift feature.

``start_metrics_server`` serves ``/metrics`` over HTTP; ``render_metrics``
returns the same exposition text without a server (used for snapshots).
"""

from __future__ import annotations

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    start_http_server,
)

LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300)


class Metrics:
    """Prometheus metrics for one run, backed by its own Registry."""

    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        self.requests_total = Counter(
            "llm_requests_total",
            "Total LLM calls by model and status.",
            ["model", "status"],
            registry=self.registry,
        )
        self.latency_seconds = Histogram(
            "llm_request_latency_seconds",
            "LLM call latency in seconds.",
            ["model"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.errors_total = Counter(
            "llm_errors_total",
            "Failed LLM calls by model and error type.",
            ["model", "error_type"],
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "llm_tokens_total",
            "Tokens processed by model and direction (input/output).",
            ["model", "direction"],
            registry=self.registry,
        )
        self.judge_score = Histogram(
            "llm_judge_score",
            "LLM-as-a-judge scores (0 = wrong, 1 = right).",
            ["model"],
            buckets=(0.25, 0.5, 0.75, 1.0),
            registry=self.registry,
        )
        self.drift_psi = Gauge(
            "llm_drift_psi",
            "Population Stability Index between baseline and current windows.",
            ["feature"],
            registry=self.registry,
        )

    def record_call(
        self,
        model: str,
        latency_seconds: float,
        input_tokens: int,
        output_tokens: int,
        status: str = "ok",
    ) -> None:
        """Record one completed LLM call."""
        self.requests_total.labels(model=model, status=status).inc()
        self.latency_seconds.labels(model=model).observe(latency_seconds)
        self.tokens_total.labels(model=model, direction="input").inc(input_tokens)
        self.tokens_total.labels(model=model, direction="output").inc(output_tokens)

    def record_error(self, model: str, error_type: str = "exception") -> None:
        """Record one failed LLM call."""
        self.errors_total.labels(model=model, error_type=error_type).inc()
        self.requests_total.labels(model=model, status="error").inc()

    def record_judge_score(self, model: str, score: float) -> None:
        """Record one LLM-as-a-judge score (0.0 or 1.0)."""
        self.judge_score.labels(model=model).observe(score)

    def record_drift_psi(self, feature: str, psi: float) -> None:
        """Record the latest PSI value for a drift feature."""
        self.drift_psi.labels(feature=feature).set(psi)

    def render(self) -> str:
        """Prometheus exposition text for this registry."""
        return generate_latest(self.registry).decode("utf-8")

    def start_server(self, port: int = 8000) -> None:
        """Serve /metrics on ``port`` (background thread)."""
        start_http_server(port, registry=self.registry)
