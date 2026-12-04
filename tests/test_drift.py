"""Tests for drift detection (PSI, KS, centroid-free path)."""

import numpy as np
import pytest

from llm_observability.drift import detect_drift, ks_test, psi, psi_verdict


def test_psi_identical_distributions_is_zero():
    rng = np.random.default_rng(0)
    sample = rng.normal(50, 10, size=200)
    result = psi(sample, sample)
    assert result["psi"] == pytest.approx(0.0, abs=1e-6)
    assert result["verdict"] == "stable"


def test_psi_shifted_distribution_is_significant():
    rng = np.random.default_rng(0)
    baseline = rng.normal(50, 10, size=500)
    current = rng.normal(150, 10, size=500)
    result = psi(baseline, current)
    assert result["psi"] > 0.25
    assert result["verdict"] == "significant shift"


def test_psi_empty_raises():
    with pytest.raises(ValueError):
        psi([], [1, 2, 3])


def test_psi_verdict_thresholds():
    assert psi_verdict(0.0) == "stable"
    assert psi_verdict(0.09) == "stable"
    assert psi_verdict(0.10) == "moderate shift"
    assert psi_verdict(0.24) == "moderate shift"
    assert psi_verdict(0.25) == "significant shift"


def test_ks_detects_shift_and_agrees_on_identical():
    rng = np.random.default_rng(1)
    baseline = rng.normal(0, 1, size=200)
    same = rng.normal(0, 1, size=200)
    shifted = rng.normal(2, 1, size=200)
    assert ks_test(baseline, same)["significant"] is False
    shifted_result = ks_test(baseline, shifted)
    assert shifted_result["significant"] is True
    assert shifted_result["statistic"] > 0.5


def _records(window, in_tokens, out_tokens):
    return [
        {"window": window, "input_tokens": i, "output_tokens": o, "prompt": f"prompt {i}"}
        for i, o in zip(in_tokens, out_tokens)
    ]


def test_detect_drift_end_to_end_without_embeddings():
    rng = np.random.default_rng(2)
    baseline = _records("baseline", rng.normal(50, 5, 100).round().astype(int),
                        rng.normal(20, 3, 100).round().astype(int))
    current = _records("current", rng.normal(200, 10, 100).round().astype(int),
                       rng.normal(25, 3, 100).round().astype(int))
    report = detect_drift(baseline, current, compute_embeddings=False)
    assert report["baseline_n"] == 100
    assert report["current_n"] == 100
    assert report["prompt_tokens"]["psi"]["verdict"] == "significant shift"
    assert report["prompt_tokens"]["ks"]["significant"] is True
    assert report["prompt_tokens"]["current_mean"] > report["prompt_tokens"]["baseline_mean"]
    assert "embedding_centroid" not in report
