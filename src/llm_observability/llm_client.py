"""Local LLM client: Qwen2.5-0.5B-Instruct on CPU, traced + metered.

Load pattern follows the proven one from earlier work with this model:
chat template, bfloat16 weights, greedy decoding, fixed seed. Every
``generate`` call is wrapped in an OpenTelemetry span and recorded in
the Prometheus metrics, and returns a :class:`Generation` with the
completion, token counts, latency, and cost estimate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .metrics import Metrics
from .tracing import estimate_cost_usd, llm_span

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class Generation:
    """Result of one traced LLM call."""

    prompt: str
    completion: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd_estimate: float
    trace_id: str
    span_id: str
    error: str | None = None


class LocalLLM:
    """Qwen2.5-0.5B-Instruct, loaded once, greedy decoding (deterministic)."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_new_tokens: int = 120,
        metrics: Metrics | None = None,
        tracer=None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(0)
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.metrics = metrics
        self.tracer = tracer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16
        )
        self.model.eval()

    def _generate_raw(self, system: str, user: str, max_new_tokens: int) -> tuple[str, int, int]:
        import torch

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt")
        input_tokens = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        completion = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return completion, input_tokens, int(generated.shape[0])

    def generate(
        self,
        prompt: str,
        system: str = "You are a helpful assistant. Answer concisely.",
        max_new_tokens: int | None = None,
    ) -> Generation:
        """Generate a completion for ``prompt``, traced and metered."""
        max_tokens = max_new_tokens or self.max_new_tokens
        start = time.perf_counter()
        error: str | None = None
        try:
            if self.tracer is not None:
                with llm_span(self.tracer, self.model_name, prompt) as span_result:
                    completion, in_tok, out_tok = self._generate_raw(
                        system, prompt, max_tokens
                    )
                    latency_ms = (time.perf_counter() - start) * 1000
                    span_result["completion"] = completion
                    span_result["input_tokens"] = in_tok
                    span_result["output_tokens"] = out_tok
                    span_result["latency_ms"] = latency_ms
                    span_result["cost_usd_estimate"] = estimate_cost_usd(in_tok, out_tok)
                    trace_id = span_result["trace_id"]
                    span_id = span_result["span_id"]
            else:
                completion, in_tok, out_tok = self._generate_raw(
                    system, prompt, max_tokens
                )
                latency_ms = (time.perf_counter() - start) * 1000
                trace_id, span_id = "", ""
        except Exception as e:  # noqa: BLE001 - surface as a failed generation
            error = f"{type(e).__name__}: {e}"
            latency_ms = (time.perf_counter() - start) * 1000
            if self.metrics is not None:
                self.metrics.record_error(self.model_name, type(e).__name__)
            return Generation(
                prompt=prompt,
                completion="",
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
                cost_usd_estimate=0.0,
                trace_id="",
                span_id="",
                error=error,
            )
        if self.metrics is not None:
            self.metrics.record_call(
                self.model_name, latency_ms / 1000, in_tok, out_tok, status="ok"
            )
        return Generation(
            prompt=prompt,
            completion=completion,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd_estimate=estimate_cost_usd(in_tok, out_tok),
            trace_id=trace_id,
            span_id=span_id,
        )
