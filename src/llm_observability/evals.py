"""Evaluation framework: LLM-as-a-judge scoring + rule-based check.

The judge is the same local Qwen2.5-0.5B model, prompted with a strict
rubric: given the question, the expected answer, and the model's
answer, it must reply ``SCORE: 1`` (correct) or ``SCORE: 0`` (wrong)
plus one short reason. The judge is a small local model, so it is
itself evaluated: every judgement is compared against a deterministic
rule-based check (does the model answer contain the expected answer,
normalised), and the agreement rate between judge and rule is
reported. Anything the judge cannot score, or where judge and rule
disagree, goes to the human-in-the-loop review queue.
"""

from __future__ import annotations

import re

JUDGE_SYSTEM = (
    "You are a strict grading judge. Decide whether the model's answer "
    "is correct for the question, using only the expected answer as "
    "ground truth. Reply with exactly one line starting SCORE: 1 or "
    "SCORE: 0, then a short reason."
)

JUDGE_USER_TEMPLATE = (
    "Question: {question}\n"
    "Expected answer: {expected}\n"
    "Model answer: {answer}\n"
    "Is the model answer correct? Reply SCORE: 1 if correct, SCORE: 0 if wrong, then a short reason."
)


def normalize(text: str) -> str:
    """Lowercase, strip punctuation/whitespace, collapse spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def rule_check(expected: str, answer: str) -> bool:
    """Deterministic check: does the answer contain the expected answer?

    Normalised phrase containment (word-boundary aware for short
    numeric answers). This is the ground-truth check the judge is
    measured against.
    """
    expected_n = normalize(expected)
    answer_n = normalize(answer)
    if not expected_n or not answer_n:
        return False
    if expected_n == answer_n:
        return True
    pattern = r"(?<![a-z0-9])" + re.escape(expected_n) + r"(?![a-z0-9])"
    return re.search(pattern, answer_n) is not None


def parse_judge_output(raw: str) -> tuple[int | None, str]:
    """Parse ``SCORE: 0/1`` plus reason from judge output.

    Returns (score, reason); score is None when no valid score is found.
    """
    match = re.search(r"SCORE:\s*([01])\b", raw)
    if not match:
        return None, raw.strip()
    score = int(match.group(1))
    reason = re.sub(r"SCORE:\s*[01]\b", "", raw, count=1).strip(" -:\n")
    return score, reason


def judge_answer(llm, question: str, expected: str, answer: str) -> dict:
    """Ask the local model to judge one answer. Returns score + reason."""
    from .llm_client import Generation  # noqa: F401  (type hint only)

    judge_prompt = JUDGE_USER_TEMPLATE.format(
        question=question, expected=expected, answer=answer
    )
    gen = llm.generate(judge_prompt, system=JUDGE_SYSTEM, max_new_tokens=60)
    base = {
        "judge_prompt": judge_prompt,
        "judge_latency_ms": round(gen.latency_ms, 1),
        "judge_input_tokens": gen.input_tokens,
        "judge_output_tokens": gen.output_tokens,
        "judge_trace_id": gen.trace_id,
        "judge_span_id": gen.span_id,
    }
    if gen.error:
        return {**base, "judge_score": None,
                "judge_reason": f"judge call failed: {gen.error}", "judge_raw": ""}
    score, reason = parse_judge_output(gen.completion)
    return {**base, "judge_score": score, "judge_reason": reason, "judge_raw": gen.completion}


def evaluate_answer(llm, question: str, expected: str, answer: str) -> dict:
    """Judge one answer and compare the judge against the rule check."""
    rule = rule_check(expected, answer)
    judged = judge_answer(llm, question, expected, answer)
    score = judged["judge_score"]
    return {
        **judged,
        "rule_correct": rule,
        "judge_agrees_with_rule": (score == int(rule)) if score is not None else None,
        "needs_human_review": score is None or score != int(rule),
    }
