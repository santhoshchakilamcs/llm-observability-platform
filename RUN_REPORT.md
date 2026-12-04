# Run Report — LLM Observability Platform demo

## Run

- **When:** 2026-12-04 07:06:00–07:11:37 UTC (~5 min 38 s)
- **Model:** Qwen/Qwen2.5-0.5B-Instruct, CPU, bfloat16, greedy decoding, seed 0
- **Command:** `PYTHONPATH=src .venv/bin/python demo/run_demo.py --out results --metrics-port 8000`
- **Outputs:** `results/calls.jsonl`, `results/drift_report.json`, `results/eval_results.json`, `results/review_queue.jsonl`, `results/metrics_snapshot.txt`, `results/demo_run.json`, `results/charts/*.svg`

## Verified numbers (from `results/demo_run.json`)

- LLM calls: **36** (24 answer calls + 12 judge calls), **0 errors**
- Tokens: **3,326 input / 1,478 output / 4,804 total**
- Cost estimate: **$0.001389** at example rates ($0.15/1M input, $0.60/1M output tokens; local inference itself costs $0)
- Latency, all calls: **mean 8,669.2 ms, min 2,020.6 ms, max 18,129.9 ms**
- Prometheus snapshot confirms: `llm_requests_total{status="ok"} 36.0`, `llm_tokens_total` 3326.0 in / 1478.0 out, `llm_judge_score_count 12.0`, `llm_judge_score_sum 10.0`

## Drift (baseline n = 12 vs current n = 12, real logged calls)

| Feature | PSI | Verdict | KS statistic | KS p-value | Mean baseline → current |
| --- | --- | --- | --- | --- | --- |
| Prompt tokens | 7.7588 | significant shift | 1.0 | 0.000001 | 34.42 → 112.42 |
| Completion tokens | 5.9307 | significant shift | 0.8333 | 0.000204 | 21.92 → 70.5 |

- Embedding centroid: cosine similarity **0.3282**, cosine distance **0.6718** (all-MiniLM-L6-v2).
- Prometheus gauges confirm: `llm_drift_psi{feature="prompt_tokens"} 7.7588`, `llm_drift_psi{feature="completion_tokens"} 5.9307`.

## Evals (12 fixed questions, ground truth in `demo/questions.json`)

- Rule-check accuracy: **11/12 (0.9167)**
- Judge scored: **12/12**, unparseable: **0**
- Judge agreement with rule check: **11/12 (0.9167)**
- Needs human review: **1** — q07 is pending in `results/review_queue.jsonl`
- q11: model answered "5 continents" (expected 7) — wrong; judge scored 0, agreed with rule.
- q07: model answered "A leap year has 366 days" (correct); judge scored 0 with a self-contradictory reason ("A leap year has 366 days, not 366") — judge error, caught by the review queue.

## Tests

- `pytest tests/ -q`: **27 passed** (tracing, metrics, drift, evals, review queue, store, Grafana dashboard JSON). No model needed for tests.

## Bugs found during development (fixed, not hidden)

1. **First demo run (07:00 UTC run, discarded):** all 24 answer calls recorded `KeyError: 'trace_id'` — the span's trace/span ids were only set after the `llm_span` context exited, but `llm_client` reads them inside the block. The generations themselves had succeeded (2–21 s latencies); the error was in bookkeeping. Fixed by setting the ids before `yield` in `tracing.py`, with a regression test (`test_llm_span_ids_available_inside_context`). The broken run's outputs were overwritten by the clean re-run.
2. **Stale review queue:** the first (broken) run left 12 items in `review_queue.jsonl`, and the second run appended to them (13 pending). Fixed by clearing the queue file at demo start, then re-ran the demo cleanly. The numbers in this report are from the clean third run only.
