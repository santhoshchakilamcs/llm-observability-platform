"""Tests for the human-in-the-loop review queue and the call store."""

import json

import pytest

from llm_observability.review_queue import ReviewQueue
from llm_observability.store import append_call, calls_in_window, read_calls


def _item(item_id="q01"):
    return {
        "id": item_id,
        "question": "What is the capital of France?",
        "expected": "Paris",
        "answer": "Paris.",
        "judge_score": 1,
        "judge_reason": "Correct.",
        "rule_correct": True,
    }


def test_queue_add_list_decide(tmp_path):
    q = ReviewQueue(tmp_path / "queue.jsonl")
    q.add(_item())
    q.add(_item("q02"))
    assert len(q.list_pending()) == 2
    decided = q.decide("q01", "approve", note="Judge is right.")
    assert decided["status"] == "reviewed"
    assert decided["decision"] == "approve"
    assert decided["final_score"] == 1
    assert decided["reviewer_note"] == "Judge is right."
    assert decided["reviewed_at"] is not None
    assert len(q.list_pending()) == 1
    summary = q.summary()
    assert summary == {"total": 2, "pending": 1, "reviewed": 1,
                       "final_correct": 1, "final_incorrect": 0}


def test_queue_override_sets_explicit_score(tmp_path):
    q = ReviewQueue(tmp_path / "queue.jsonl")
    q.add({**_item(), "judge_score": 0, "rule_correct": True})
    decided = q.decide("q01", "override", score=1, note="Judge misread; answer is right.")
    assert decided["final_score"] == 1


def test_queue_reject_flips_judge_score(tmp_path):
    q = ReviewQueue(tmp_path / "queue.jsonl")
    q.add(_item())
    decided = q.decide("q01", "reject")
    assert decided["final_score"] == 0


def test_queue_errors(tmp_path):
    q = ReviewQueue(tmp_path / "queue.jsonl")
    q.add(_item())
    with pytest.raises(ValueError):
        q.decide("q01", "override")  # override needs a score
    with pytest.raises(KeyError):
        q.decide("missing", "approve")
    q.decide("q01", "approve")
    with pytest.raises(ValueError):
        q.decide("q01", "approve")  # already reviewed


def test_queue_persists_across_instances(tmp_path):
    path = tmp_path / "queue.jsonl"
    q1 = ReviewQueue(path)
    q1.add(_item())
    q2 = ReviewQueue(path)
    assert len(q2.list_pending()) == 1
    assert q2.items[0]["question"].startswith("What is the capital")


def test_store_append_read_and_window_filter(tmp_path):
    path = tmp_path / "calls.jsonl"
    append_call(path, {"window": "baseline", "input_tokens": 10})
    append_call(path, {"window": "current", "input_tokens": 50})
    append_call(path, {"window": "baseline", "input_tokens": 12})
    records = read_calls(path)
    assert len(records) == 3
    assert len(calls_in_window(records, "baseline")) == 2
    assert len(calls_in_window(records, "current")) == 1
    assert read_calls(tmp_path / "missing.jsonl") == []
