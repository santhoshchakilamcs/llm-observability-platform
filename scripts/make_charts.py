"""Generate charts from the demo run results (real logged data only).

Reads results/calls.jsonl, results/drift_report.json and
results/eval_results.json and writes SVG charts to results/charts/:

* latency_by_call.svg -- latency per call, coloured by window.
* tokens_by_call.svg -- stacked input/output tokens per call.
* drift_psi.svg -- PSI per feature with the 0.10 / 0.25 thresholds.
* eval_outcome.svg -- per-question rule check vs judge score.

Usage::

    .venv/bin/python scripts/make_charts.py [--results results]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"baseline": "#2c7fb8", "current": "#fdae61", "judge": "#9e9e9e"}


def load_results(results_dir: Path) -> tuple[list[dict], dict, dict]:
    calls = [
        json.loads(line)
        for line in (results_dir / "calls.jsonl").read_text().splitlines()
        if line.strip()
    ]
    drift = json.loads((results_dir / "drift_report.json").read_text())
    evals = json.loads((results_dir / "eval_results.json").read_text())
    return calls, drift, evals


def chart_latency(calls: list[dict], out: Path) -> None:
    rows = [c for c in calls if c["window"] in ("baseline", "current")]
    labels = [f"{c['window'][:1]}-{c['question_id']}" for c in rows]
    values = [c["latency_ms"] / 1000 for c in rows]
    colors = [COLORS[c["window"]] for c in rows]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Latency (seconds)")
    ax.set_title("LLM call latency by call (b = baseline, c = current window)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "latency_by_call.svg")
    plt.close(fig)


def chart_tokens(calls: list[dict], out: Path) -> None:
    rows = [c for c in calls if c["window"] in ("baseline", "current")]
    labels = [f"{c['window'][:1]}-{c['question_id']}" for c in rows]
    inputs = [c["input_tokens"] for c in rows]
    outputs = [c["output_tokens"] for c in rows]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(labels, inputs, label="input tokens", color="#2c7fb8")
    ax.bar(labels, outputs, bottom=inputs, label="output tokens", color="#41b6c4")
    ax.set_ylabel("Tokens")
    ax.set_title("Tokens per call (input + output)")
    ax.legend()
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout()
    fig.savefig(out / "tokens_by_call.svg")
    plt.close(fig)


def chart_drift_psi(drift: dict, out: Path) -> None:
    features, values = [], []
    for key, section in drift.items():
        if isinstance(section, dict) and "psi" in section:
            features.append(key.replace("_", " "))
            values.append(section["psi"]["psi"])
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(features, values, color="#7fcdbb")
    ax.axhline(0.10, color="#fdae61", linestyle="--", label="0.10 (moderate)")
    ax.axhline(0.25, color="#d73027", linestyle="--", label="0.25 (significant)")
    ax.set_ylabel("PSI")
    ax.set_title("Drift: Population Stability Index by feature")
    ax.legend()
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{value:.2f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "drift_psi.svg")
    plt.close(fig)


def chart_eval_outcome(evals: dict, out: Path) -> None:
    records = evals["records"]
    labels = [r["id"] for r in records]
    rule = [1 if r["rule_correct"] else 0 for r in records]
    judge = [r["judge_score"] if r["judge_score"] is not None else -0.25 for r in records]
    x = range(len(records))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([i - 0.2 for i in x], rule, width=0.4, label="rule check (ground truth)",
           color="#2c7fb8")
    ax.bar([i + 0.2 for i in x], judge, width=0.4,
           label="judge score (-0.25 = judge could not score)", color="#fdae61")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_ylabel("Correct (1) / incorrect (0)")
    ax.set_title("Eval outcome per question: rule check vs LLM-as-a-judge")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "eval_outcome.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build charts from demo results.")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results_dir = Path(args.results)
    charts_dir = results_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    calls, drift, evals = load_results(results_dir)
    chart_latency(calls, charts_dir)
    chart_tokens(calls, charts_dir)
    chart_drift_psi(drift, charts_dir)
    chart_eval_outcome(evals, charts_dir)
    print(f"wrote charts to {charts_dir}/")


if __name__ == "__main__":
    main()
