"""Tests for tracing helpers (no model needed)."""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from llm_observability.tracing import estimate_cost_usd, llm_span


def test_estimate_cost_usd():
    # 1M input tokens at $0.15 + 1M output at $0.60 = $0.75.
    assert estimate_cost_usd(1_000_000, 1_000_000) == 0.75
    assert estimate_cost_usd(0, 0) == 0.0
    assert estimate_cost_usd(1000, 500) == 1000 * 0.15 / 1e6 + 500 * 0.60 / 1e6


def _tracer_with_memory():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("test"), exporter


def test_llm_span_records_attributes_and_ids():
    tracer, exporter = _tracer_with_memory()
    with llm_span(tracer, "Qwen/Qwen2.5-0.5B-Instruct", "hello world") as result:
        result["completion"] = "hi there"
        result["input_tokens"] = 10
        result["output_tokens"] = 4
        result["latency_ms"] = 123.4
        result["cost_usd_estimate"] = 0.000003
    assert result["trace_id"] and len(result["trace_id"]) == 32
    assert result["span_id"] and len(result["span_id"]) == 16
    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    attrs = spans[0].attributes
    assert attrs["gen_ai.request.model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert attrs["gen_ai.prompt.0.content"] == "hello world"
    assert attrs["gen_ai.completion.0.content"] == "hi there"
    assert attrs["gen_ai.usage.input_tokens"] == 10
    assert attrs["gen_ai.usage.output_tokens"] == 4
    assert attrs["llm.latency_ms"] == 123.4


def test_llm_span_ids_available_inside_context():
    """Regression: trace/span ids must be readable inside the `with` block
    (llm_client reads them there before the span closes)."""
    tracer, exporter = _tracer_with_memory()
    with llm_span(tracer, "m", "prompt") as result:
        assert result["trace_id"] and len(result["trace_id"]) == 32
        assert result["span_id"] and len(result["span_id"]) == 16


def test_llm_span_truncates_long_prompt():
    tracer, exporter = _tracer_with_memory()
    long_prompt = "x" * 2000
    with llm_span(tracer, "m", long_prompt):
        pass
    span = exporter.get_finished_spans()[0]
    content = span.attributes["gen_ai.prompt.0.content"]
    assert len(content) < 2000
    assert "truncated" in content
