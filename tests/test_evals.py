"""Tests for the evaluation framework (fake LLM, no model load)."""

from llm_observability.evals import (
    evaluate_answer,
    judge_answer,
    normalize,
    parse_judge_output,
    rule_check,
)
from llm_observability.llm_client import Generation


class FakeLLM:
    """Stub LLM returning a canned completion for judge calls."""

    def __init__(self, completion: str):
        self.completion = completion

    def generate(self, prompt, system="", max_new_tokens=None):
        return Generation(
            prompt=prompt,
            completion=self.completion,
            input_tokens=10,
            output_tokens=5,
            latency_ms=100.0,
            cost_usd_estimate=0.0,
            trace_id="0" * 32,
            span_id="0" * 16,
        )


def test_normalize():
    assert normalize("  Paris, France! ") == "paris france"
    assert normalize("H2O") == "h2o"


def test_rule_check_contains_expected():
    assert rule_check("Paris", "The capital of France is Paris.") is True
    assert rule_check("Paris", "The capital is London.") is False
    assert rule_check("42", "17 + 25 = 42") is True
    assert rule_check("42", "17 + 25 = 43") is False
    assert rule_check("H2O", "The chemical symbol for water is H2O.") is True
    assert rule_check("Paris", "") is False


def test_parse_judge_output():
    score, reason = parse_judge_output("SCORE: 1 The answer matches the expected value.")
    assert score == 1
    assert "matches" in reason
    score, _ = parse_judge_output("Some rambling without a score.")
    assert score is None
    score, _ = parse_judge_output("SCORE: 0 Wrong city.")
    assert score == 0


def test_judge_answer_parses_score():
    llm = FakeLLM("SCORE: 1 Correct, the answer is Paris.")
    result = judge_answer(llm, "What is the capital of France?", "Paris", "Paris.")
    assert result["judge_score"] == 1
    assert result["judge_input_tokens"] == 10


def test_evaluate_answer_agreement_and_review_flag():
    # Judge agrees with the rule check -> no human review needed.
    llm = FakeLLM("SCORE: 1 Correct.")
    result = evaluate_answer(llm, "What is the capital of France?", "Paris", "Paris.")
    assert result["rule_correct"] is True
    assert result["judge_score"] == 1
    assert result["judge_agrees_with_rule"] is True
    assert result["needs_human_review"] is False

    # Judge disagrees with the rule check -> human review needed.
    llm = FakeLLM("SCORE: 0 Wrong.")
    result = evaluate_answer(llm, "What is the capital of France?", "Paris", "Paris.")
    assert result["rule_correct"] is True
    assert result["judge_score"] == 0
    assert result["judge_agrees_with_rule"] is False
    assert result["needs_human_review"] is True

    # Judge output unparseable -> human review needed.
    llm = FakeLLM("I cannot decide.")
    result = evaluate_answer(llm, "What is the capital of France?", "Paris", "Paris.")
    assert result["judge_score"] is None
    assert result["judge_agrees_with_rule"] is None
    assert result["needs_human_review"] is True
