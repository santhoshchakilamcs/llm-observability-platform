# LLM Observability Platform

A local, runnable observability + evaluation platform for LLM calls: OpenTelemetry tracing, Prometheus metrics, drift detection, and LLM-as-a-judge evaluation with a human-in-the-loop review queue. Everything runs against a real local model (Qwen2.5-0.5B-Instruct on CPU). No hosted model provider is involved.

## Problem

When an LLM is part of a product, three questions come up on every incident and every review:

1. **What exactly happened on a given call?** Which prompt, which completion, how many tokens, how long did it take, what did it cost?
2. **Has the traffic changed?** Are prompts getting longer, are completions drifting, is the model behaving differently than it did last week?
3. **Is the model still answering correctly?** Who checks the checker, and what happens when the automated judge is wrong?

This project answers all three with one pipeline: every call is traced and metered, windows of real traffic are compared with statistical tests, and a small-model judge scores answers against ground truth — with a human review queue catching the cases where the judge itself is wrong.

## What was built

- **OpenTelemetry instrumentation** (`src/llm_observability/tracing.py`) — every LLM call becomes a span (`llm.generate`) with prompt, completion, token counts, latency, model name, and a cost estimate. Console exporter is always on; an OTLP exporter is added when `OTEL_EXPORTER_OTLP_ENDPOINT` is set, so the same code runs with no collector or with a real one.
- **Prometheus metrics** (`src/llm_observability/metrics.py`) — request count, latency histogram, error rate, token usage by direction, judge-score histogram, and drift PSI gauges. Served on `/metrics` (default port 8000) by the demo.
- **Drift detection** (`src/llm_observability/drift.py`) — PSI (Population Stability Index) and the two-sample Kolmogorov–Smirnov test on prompt-token and completion-token distributions, plus embedding-centroid distance (all-MiniLM-L6-v2) between a baseline window and a current window.
- **Evaluation framework** (`src/llm_observability/evals.py`) — LLM-as-a-judge scoring (the same local model, strict rubric, `SCORE: 0/1` + reason) compared against a deterministic rule-based check (does the answer contain the expected answer). Judge–rule agreement is reported, so the judge is itself measured.
- **Human-in-the-loop review queue** (`src/llm_observability/review_queue.py`) — eval items the judge could not score, or where judge and rule disagree, land in a JSONL queue. A CLI lists pending items and records `approve` / `reject` / `override` decisions with a reviewer note and timestamp.
- **Grafana dashboard** (`dashboard/grafana-dashboard.json`) — importable dashboard: request rate, latency p50/p95, error rate, token throughput, judge-score distribution, drift PSI. It queries only the metrics this package emits.
- **Demo** (`demo/run_demo.py`) — runs the model over a fixed 12-question eval set (baseline window) and 12 longer production-style prompts (current window), then drift + evals. All outputs land in `results/`.

## How to run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Demo (loads Qwen2.5-0.5B-Instruct on CPU, ~6 minutes, serves /metrics on :8000)
PYTHONPATH=src .venv/bin/python demo/run_demo.py --out results

# Tests (no model needed)
.venv/bin/python -m pytest tests/ -q

# Charts from the run
.venv/bin/python scripts/make_charts.py --results results

# Human review queue
PYTHONPATH=src .venv/bin/python -m llm_observability.review_queue list --queue results/review_queue.jsonl
PYTHONPATH=src .venv/bin/python -m llm_observability.review_queue decide --queue results/review_queue.jsonl \
    --id q07 --decision override --score 1 --note "Answer is correct; the judge misread it."
```

Import `dashboard/grafana-dashboard.json` into Grafana and point the Prometheus data source at the demo's `/metrics` endpoint.

## Verified results

Demo run: 2026-12-04 07:06:00–07:11:37 UTC, Qwen/Qwen2.5-0.5B-Instruct on CPU, greedy decoding, seed 0. Full numbers in [`RUN_REPORT.md`](RUN_REPORT.md) and `results/demo_run.json`.

| What | Result |
| --- | --- |
| LLM calls (24 answers + 12 judge calls) | 36, 0 errors |
| Tokens | 3,326 input / 1,478 output / 4,804 total |
| Latency (all calls) | mean 8,669 ms, min 2,021 ms, max 18,130 ms |
| Cost estimate | $0.001389 at example rates ($0.15/1M input, $0.60/1M output tokens; local inference itself costs $0) |
| Rule-check accuracy | 11/12 (91.7%) |
| Judge agreement with rule check | 11/12 (91.7%), judge scored 12/12 |
| Items sent to human review | 1 (q07) |

### Latency: short baseline prompts vs long current-window prompts

![LLM call latency by call](results/charts/latency_by_call.svg)

Baseline answers took 2–6 s; the longer current-window prompts mostly took 10–18 s (one short completion took 2.5 s). The slowest baseline call (q12, a two-step arithmetic question) took ~15.7 s.

### Drift: the current window is a real shift, and the tests caught it

| Feature | PSI | Verdict | KS statistic | KS p-value | Mean baseline → current |
| --- | --- | --- | --- | --- | --- |
| Prompt tokens | 7.7588 | significant shift | 1.0 | 0.000001 | 34.42 → 112.42 |
| Completion tokens | 5.9307 | significant shift | 0.8333 | 0.000204 | 21.92 → 70.5 |
| Embedding centroid | cosine distance 0.6718 (similarity 0.3282) | — | — | — | — |

![Drift PSI by feature](results/charts/drift_psi.svg)

PSI above 0.25 counts as a significant shift; both features are far above it. The KS test agrees (p ≪ 0.05). The embedding centroid moved too: the current window's prompts are semantically as well as structurally different from the baseline.

### Evals: the judge is measured, and it makes mistakes

![Eval outcome per question](results/charts/eval_outcome.svg)

- **q11 (model wrong, judge right):** "How many continents are there on Earth?" — the model answered 5; the expected answer is 7. The judge scored 0 and agreed with the rule check.
- **q07 (model right, judge wrong):** "How many days are in a leap year?" — the model answered 366 days (correct). The judge scored 0 with a self-contradictory reason ("A leap year has 366 days, not 366"). That item went to the human review queue, which is exactly what the queue is for: a 0.5B-parameter judge is not reliable enough to have the last word.

### Tokens per call

![Tokens per call](results/charts/tokens_by_call.svg)

## Limits (honest)

- **Local small model, CPU, single node, demo scale.** 36 calls, 12 + 12 prompts. Nothing here is production traffic, and latency numbers are CPU-bound, not serving-system numbers.
- **The judge is a 0.5B-parameter local model.** It scored 12/12 calls but agreed with the deterministic check only 11/12 times, and one of its reasons was self-contradictory. Treat judge scores as a signal, not ground truth — that is why the review queue exists.
- **Cost is an estimate, not a bill.** Local inference costs $0; the `$0.001389` figure applies example hosted-model rates to the real token counts so the field is exercised end to end.
- **Drift windows are small (n = 12 each).** PSI and KS are computed correctly, but with 12 samples per window the tests are illustrative, not a production drift monitor.
- **Tooling claimed is only what is used:** OpenTelemetry, Prometheus (`prometheus_client`), Grafana (dashboard JSON), and the local model. No Datadog, Arize, Braintrust, LangFuse, Weights & Biases, Galileo, Vertex AI, or SageMaker anywhere in this project.
