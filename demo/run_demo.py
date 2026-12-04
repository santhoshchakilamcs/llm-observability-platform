"""Demo run: real local model, traced + metered, drift + evals.

Runs Qwen2.5-0.5B-Instruct (CPU) over the fixed question set:

1. Baseline window -- 12 short eval questions, each answered and judged.
2. Current window -- 12 longer production-style prompts (real
   distributional shift: longer prompts, different tasks).
3. Drift detection between the two windows (PSI, KS test, embedding
   centroid distance) on the real logged calls.
4. LLM-as-a-judge evals on the baseline answers, compared against the
   deterministic rule check; disagreements go to the human review queue.

Every call is logged to ``results/calls.jsonl`` with its trace id,
and all outputs land in ``results/``. Nothing here is simulated:
every number in the outputs comes from this run.

Usage::

    PYTHONPATH=src .venv/bin/python demo/run_demo.py [--out results] [--metrics-port 8000]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from llm_observability import drift as drift_mod
from llm_observability import evals as evals_mod
from llm_observability import store
from llm_observability.llm_client import MODEL_NAME, LocalLLM
from llm_observability.metrics import Metrics
from llm_observability.review_queue import ReviewQueue
from llm_observability.tracing import setup_tracing


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the observability demo.")
    parser.add_argument("--out", default="results", help="Output directory.")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--metrics-port", type=int, default=8000,
                        help="Port for /metrics (0 = do not serve).")
    parser.add_argument("--no-embeddings", action="store_true",
                        help="Skip the embedding-centroid drift check.")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    calls_path = out / "calls.jsonl"
    if calls_path.exists():
        calls_path.unlink()
    queue_path = out / "review_queue.jsonl"
    if queue_path.exists():
        queue_path.unlink()

    started = _utcnow()
    tracer = setup_tracing()
    metrics = Metrics()
    if args.metrics_port:
        try:
            metrics.start_server(args.metrics_port)
            print(f"/metrics serving on http://localhost:{args.metrics_port}/metrics")
        except Exception as e:  # noqa: BLE001 - port may be taken; demo continues
            print(f"could not start /metrics server on port {args.metrics_port}: {e}")

    questions = json.loads((Path(__file__).parent / "questions.json").read_text())
    print(f"loading model {args.model} (CPU, first load downloads ~1GB once)...")
    t0 = time.perf_counter()
    llm = LocalLLM(model_name=args.model, metrics=metrics, tracer=tracer)
    print(f"model loaded in {time.perf_counter() - t0:.1f}s")

    # ---- Baseline window: answer + judge each eval question. ----
    eval_records: list[dict] = []
    for q in questions["baseline"]:
        gen = llm.generate(q["question"], max_new_tokens=80)
        record = {
            "window": "baseline",
            "question_id": q["id"],
            "prompt": q["question"],
            "completion": gen.completion,
            "input_tokens": gen.input_tokens,
            "output_tokens": gen.output_tokens,
            "latency_ms": round(gen.latency_ms, 1),
            "cost_usd_estimate": round(gen.cost_usd_estimate, 6),
            "trace_id": gen.trace_id,
            "span_id": gen.span_id,
            "error": gen.error,
            "ts": _utcnow(),
        }
        store.append_call(calls_path, record)
        ev = evals_mod.evaluate_answer(llm, q["question"], q["expected"], gen.completion)
        # The judge call is itself a real LLM call: log it too (window="judge").
        from llm_observability.tracing import estimate_cost_usd

        store.append_call(calls_path, {
            "window": "judge",
            "question_id": q["id"],
            "prompt": ev["judge_prompt"],
            "completion": ev["judge_raw"],
            "input_tokens": ev["judge_input_tokens"],
            "output_tokens": ev["judge_output_tokens"],
            "latency_ms": ev["judge_latency_ms"],
            "cost_usd_estimate": round(estimate_cost_usd(
                ev["judge_input_tokens"], ev["judge_output_tokens"]), 6),
            "trace_id": ev["judge_trace_id"],
            "span_id": ev["judge_span_id"],
            "error": None,
            "ts": _utcnow(),
        })
        if ev["judge_score"] is not None:
            metrics.record_judge_score(args.model, float(ev["judge_score"]))
        eval_records.append({
            "id": q["id"],
            "question": q["question"],
            "expected": q["expected"],
            "answer": gen.completion,
            "latency_ms": record["latency_ms"],
            "input_tokens": gen.input_tokens,
            "output_tokens": gen.output_tokens,
            "trace_id": gen.trace_id,
            **ev,
        })
        print(f"[{q['id']}] rule_correct={ev['rule_correct']} "
              f"judge={ev['judge_score']} agree={ev['judge_agrees_with_rule']} "
              f"latency={record['latency_ms']}ms")

    # ---- Current window: longer production-style prompts. ----
    for item in questions["current"]:
        gen = llm.generate(item["prompt"], max_new_tokens=80)
        record = {
            "window": "current",
            "question_id": item["id"],
            "prompt": item["prompt"],
            "completion": gen.completion,
            "input_tokens": gen.input_tokens,
            "output_tokens": gen.output_tokens,
            "latency_ms": round(gen.latency_ms, 1),
            "cost_usd_estimate": round(gen.cost_usd_estimate, 6),
            "trace_id": gen.trace_id,
            "span_id": gen.span_id,
            "error": gen.error,
            "ts": _utcnow(),
        }
        store.append_call(calls_path, record)
        print(f"[{item['id']}] current-window call: {gen.input_tokens} in / "
              f"{gen.output_tokens} out tokens, {record['latency_ms']}ms")

    # ---- Drift detection on the real logged calls. ----
    all_calls = store.read_calls(calls_path)
    baseline_calls = store.calls_in_window(all_calls, "baseline")
    current_calls = store.calls_in_window(all_calls, "current")
    drift_report = drift_mod.detect_drift(
        baseline_calls, current_calls, compute_embeddings=not args.no_embeddings
    )
    for feature, section in drift_report.items():
        if isinstance(section, dict) and "psi" in section:
            metrics.record_drift_psi(feature, section["psi"]["psi"])
    (out / "drift_report.json").write_text(json.dumps(drift_report, indent=2))
    print("drift:", json.dumps(drift_report, indent=2))

    # ---- Eval summary + human review queue. ----
    queue = ReviewQueue(out / "review_queue.jsonl")
    for rec in eval_records:
        if rec["needs_human_review"]:
            queue.add({
                "id": rec["id"],
                "question": rec["question"],
                "expected": rec["expected"],
                "answer": rec["answer"],
                "judge_score": rec["judge_score"],
                "judge_reason": rec["judge_reason"],
                "rule_correct": rec["rule_correct"],
            })
    n = len(eval_records)
    judged = [r for r in eval_records if r["judge_score"] is not None]
    eval_summary = {
        "n_questions": n,
        "rule_correct_count": sum(1 for r in eval_records if r["rule_correct"]),
        "rule_accuracy": round(sum(1 for r in eval_records if r["rule_correct"]) / n, 4),
        "judge_scored_count": len(judged),
        "judge_unparseable_count": n - len(judged),
        "judge_agreement_with_rule": (
            round(sum(1 for r in judged if r["judge_agrees_with_rule"]) / len(judged), 4)
            if judged else None
        ),
        "judge_correct_vs_rule": sum(
            1 for r in judged if r["judge_score"] == int(r["rule_correct"])
        ),
        "needs_human_review_count": sum(1 for r in eval_records if r["needs_human_review"]),
        "records": eval_records,
    }
    (out / "eval_results.json").write_text(json.dumps(eval_summary, indent=2))

    # ---- Metrics snapshot + run summary. ----
    (out / "metrics_snapshot.txt").write_text(metrics.render())
    answer_calls = [c for c in all_calls if c["window"] in ("baseline", "current")]
    total_tokens = sum(c["input_tokens"] + c["output_tokens"] for c in all_calls)
    latencies = [c["latency_ms"] for c in all_calls]
    run_summary = {
        "model": args.model,
        "started_utc": started,
        "finished_utc": _utcnow(),
        "total_llm_calls": len(all_calls),
        "answer_calls": len(answer_calls),
        "judge_calls": len(all_calls) - len(answer_calls),
        "errors": sum(1 for c in all_calls if c.get("error")),
        "total_input_tokens": sum(c["input_tokens"] for c in all_calls),
        "total_output_tokens": sum(c["output_tokens"] for c in all_calls),
        "total_tokens": total_tokens,
        "total_cost_usd_estimate": round(
            sum(c["cost_usd_estimate"] for c in all_calls), 6
        ),
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "min": round(min(latencies), 1) if latencies else None,
            "max": round(max(latencies), 1) if latencies else None,
        },
        "drift": drift_report,
        "eval_summary": {k: v for k, v in eval_summary.items() if k != "records"},
        "review_queue": queue.summary(),
    }
    (out / "demo_run.json").write_text(json.dumps(run_summary, indent=2))
    print("\n=== DEMO RUN SUMMARY ===")
    print(json.dumps(run_summary, indent=2))
    print(f"\noutputs in {out}/ : calls.jsonl, drift_report.json, eval_results.json, "
          f"review_queue.jsonl, metrics_snapshot.txt, demo_run.json")


if __name__ == "__main__":
    main()
