"""OpenTelemetry tracing for LLM calls.

Every LLM call becomes one span (``llm.generate``) carrying the prompt,
completion, token counts, latency, model name, and a cost estimate.
Two exporters are wired:

* Console exporter -- always on, so spans are visible in the demo log.
* OTLP exporter -- added only when ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set
  (e.g. ``http://localhost:4318`` for an OTLP/HTTP collector), so the same
  code runs with no collector at all or with a real one.

Cost estimate: local inference costs $0. The ``cost_usd_estimate`` span
attribute is computed from a configurable price table so the same field
works for hosted models. The default rates are example hosted-model
rates and are labelled as such wherever they are reported; they are not
a measured cost.
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

# Example hosted-model rates (USD per 1M tokens), used ONLY for the
# cost-estimate field. Local Qwen inference itself costs $0.
DEFAULT_PRICE_PER_1M_INPUT_USD = 0.15
DEFAULT_PRICE_PER_1M_OUTPUT_USD = 0.60

MAX_ATTR_CHARS = 500


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    price_per_1m_input: float = DEFAULT_PRICE_PER_1M_INPUT_USD,
    price_per_1m_output: float = DEFAULT_PRICE_PER_1M_OUTPUT_USD,
) -> float:
    """Cost estimate in USD at the given per-1M-token rates."""
    return (
        input_tokens * price_per_1m_input / 1_000_000
        + output_tokens * price_per_1m_output / 1_000_000
    )


def setup_tracing(
    service_name: str = "llm-observability-platform",
    otlp_endpoint: str | None = None,
) -> trace.Tracer:
    """Configure a TracerProvider with console (+ optional OTLP) export.

    The OTLP endpoint defaults to the ``OTEL_EXPORTER_OTLP_ENDPOINT``
    environment variable when no explicit value is passed. Returns a
    tracer for ``service_name``.
    """
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    endpoint = otlp_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint))
        )
    trace.set_tracer_provider(provider)
    return trace.get_tracer(service_name)


def _truncate(text: str, limit: int = MAX_ATTR_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated, {len(text)} chars total]"


@contextmanager
def llm_span(
    tracer: trace.Tracer,
    model: str,
    prompt: str,
    operation: str = "llm.generate",
):
    """Yield a span for one LLM call; fill result attributes on exit.

    The caller sets ``span_attributes`` on the yielded dict, or uses
    :func:`record_llm_result` after generation. The span records the
    prompt up front and the completion / usage once known.
    """
    attributes = {
        "gen_ai.system": "qwen",
        "gen_ai.request.model": model,
        "gen_ai.prompt.0.role": "user",
        "gen_ai.prompt.0.content": _truncate(prompt),
    }
    with tracer.start_as_current_span(operation, attributes=attributes) as span:
        ctx = span.get_span_context()
        result: dict = {
            "span": span,
            "trace_id": format(ctx.trace_id, "032x"),
            "span_id": format(ctx.span_id, "016x"),
        }
        yield result
        if "completion" in result:
            span.set_attribute(
                "gen_ai.completion.0.content", _truncate(result["completion"])
            )
        if "input_tokens" in result:
            span.set_attribute(
                "gen_ai.usage.input_tokens", int(result["input_tokens"])
            )
        if "output_tokens" in result:
            span.set_attribute(
                "gen_ai.usage.output_tokens", int(result["output_tokens"])
            )
        if "latency_ms" in result:
            span.set_attribute("llm.latency_ms", float(result["latency_ms"]))
        if "cost_usd_estimate" in result:
            span.set_attribute(
                "llm.cost_usd_estimate", float(result["cost_usd_estimate"])
            )
        if result.get("error"):
            span.set_attribute("error", True)
            span.set_attribute("error.message", str(result["error"])[:500])
