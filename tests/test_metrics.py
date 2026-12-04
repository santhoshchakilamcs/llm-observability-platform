"""Tests for Prometheus metrics (no model needed)."""

import re

from llm_observability.metrics import Metrics


def test_record_call_updates_counters_and_histogram():
    m = Metrics()
    m.record_call("model-a", 0.5, 100, 20, status="ok")
    m.record_call("model-a", 1.5, 50, 10, status="ok")
    text = m.render()
    assert "llm_requests_total" in text
    assert re.search(r'llm_requests_total\{model="model-a",status="ok"\} 2\.0', text)
    assert re.search(r'llm_tokens_total\{direction="input",model="model-a"\} 150\.0', text)
    assert re.search(r'llm_tokens_total\{direction="output",model="model-a"\} 30\.0', text)
    assert "llm_request_latency_seconds_count" in text


def test_record_error_counts():
    m = Metrics()
    m.record_error("model-a", "ValueError")
    text = m.render()
    assert re.search(r'llm_errors_total\{error_type="ValueError",model="model-a"\} 1\.0', text)
    assert re.search(r'llm_requests_total\{model="model-a",status="error"\} 1\.0', text)


def test_judge_score_and_drift_gauge():
    m = Metrics()
    m.record_judge_score("model-a", 1.0)
    m.record_judge_score("model-a", 0.0)
    m.record_drift_psi("prompt_tokens", 0.42)
    text = m.render()
    assert "llm_judge_score" in text
    assert re.search(r'llm_drift_psi\{feature="prompt_tokens"\} 0\.42', text)


def test_metrics_instances_are_isolated():
    m1 = Metrics()
    m2 = Metrics()
    m1.record_call("model-a", 0.5, 10, 5)
    # HELP/TYPE lines exist in every registry; isolation means no *samples*.
    assert re.search(r'llm_requests_total\{', m2.render()) is None
    assert re.search(r'llm_requests_total\{', m1.render()) is not None
