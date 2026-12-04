"""Tests for the Grafana dashboard JSON."""

import json
import re
from pathlib import Path

DASHBOARD = Path(__file__).parent.parent / "dashboard" / "grafana-dashboard.json"

# Metric names the package actually exposes (metrics.py).
KNOWN_METRICS = {
    "llm_requests_total",
    "llm_request_latency_seconds",
    "llm_errors_total",
    "llm_tokens_total",
    "llm_judge_score",
    "llm_drift_psi",
}


def test_dashboard_is_valid_json_with_panels():
    data = json.loads(DASHBOARD.read_text())
    assert data["title"] == "LLM Observability Platform"
    assert len(data["panels"]) >= 6
    ids = [p["id"] for p in data["panels"]]
    assert len(ids) == len(set(ids)), "panel ids must be unique"


def test_dashboard_queries_reference_real_metrics_only():
    data = json.loads(DASHBOARD.read_text())
    exprs = []
    for panel in data["panels"]:
        for target in panel.get("targets", []):
            exprs.append(target["expr"])
    assert exprs, "dashboard must have at least one query"
    for expr in exprs:
        # Every llm_* token in a query must be a metric this package emits
        # (or a derived _bucket/_sum/_count series of one).
        for token in set(re.findall(r"llm_[a-z_]+", expr)):
            base = re.sub(r"_(bucket|sum|count)$", "", token)
            assert base in KNOWN_METRICS, f"query references unknown metric {token}: {expr}"
        assert "datadog" not in expr.lower()
        assert "arize" not in expr.lower()
