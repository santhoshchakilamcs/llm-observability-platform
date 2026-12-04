"""Drift detection between a baseline window and a current window.

Three signals, all computed from real logged calls:

* PSI (Population Stability Index) on prompt token lengths and on
  completion token counts. Thresholds (standard): < 0.10 stable,
  0.10-0.25 moderate shift, > 0.25 significant shift.
* Two-sample Kolmogorov-Smirnov test on the same distributions
  (scipy); reports the statistic and p-value.
* Embedding-centroid distance: mean sentence embedding per window
  (all-MiniLM-L6-v2) and the cosine distance between the centroids.
  A larger distance means the current window's prompts are
  semantically further from the baseline.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def psi(expected: list[float] | np.ndarray, actual: list[float] | np.ndarray, bins: int = 10) -> dict:
    """Population Stability Index between two samples.

    Quantile bins are cut from ``expected``; both samples are counted
    into those bins with epsilon smoothing. Returns the PSI value, the
    verdict, and the per-bin table.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("PSI needs non-empty expected and actual samples")
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:  # degenerate distribution (e.g. all equal)
        return {"psi": 0.0, "verdict": "stable", "bins": []}
    edges[0] = -np.inf
    edges[-1] = np.inf
    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_perc = np.maximum(e_counts / len(expected), 1e-4)
    a_perc = np.maximum(a_counts / len(actual), 1e-4)
    values = (a_perc - e_perc) * np.log(a_perc / e_perc)
    table = [
        {
            "bin": i,
            "expected_pct": round(float(e), 4),
            "actual_pct": round(float(a), 4),
            "psi_contribution": round(float(v), 4),
        }
        for i, (e, a, v) in enumerate(zip(e_perc, a_perc, values))
    ]
    total = float(values.sum())
    return {"psi": round(total, 4), "verdict": psi_verdict(total), "bins": table}


def psi_verdict(value: float) -> str:
    """Standard PSI interpretation."""
    if value < 0.10:
        return "stable"
    if value < 0.25:
        return "moderate shift"
    return "significant shift"


def ks_test(baseline: list[float] | np.ndarray, current: list[float] | np.ndarray) -> dict:
    """Two-sample Kolmogorov-Smirnov test; returns statistic and p-value."""
    result = stats.ks_2samp(
        np.asarray(baseline, dtype=float), np.asarray(current, dtype=float)
    )
    return {
        "statistic": round(float(result.statistic), 4),
        "p_value": round(float(result.pvalue), 6),
        "significant": bool(result.pvalue < 0.05),
    }


def centroid_distance(
    baseline_texts: list[str], current_texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> dict:
    """Cosine distance between the mean-embedding centroids of two windows.

    Embeddings are L2-normalised per text, averaged per window, and the
    cosine distance (1 - cosine similarity) between the two centroids
    is reported. 0 means identical direction, 2 means opposite.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    base = model.encode(baseline_texts, normalize_embeddings=True)
    curr = model.encode(current_texts, normalize_embeddings=True)
    base_centroid = np.mean(base, axis=0)
    curr_centroid = np.mean(curr, axis=0)
    base_centroid = base_centroid / np.linalg.norm(base_centroid)
    curr_centroid = curr_centroid / np.linalg.norm(curr_centroid)
    similarity = float(np.dot(base_centroid, curr_centroid))
    return {
        "cosine_similarity": round(similarity, 4),
        "cosine_distance": round(1 - similarity, 4),
        "baseline_n": len(baseline_texts),
        "current_n": len(current_texts),
    }


def detect_drift(
    baseline_records: list[dict],
    current_records: list[dict],
    compute_embeddings: bool = True,
) -> dict:
    """Run all drift checks between two windows of logged calls.

    ``baseline_records`` / ``current_records`` are call records as
    written by :mod:`llm_observability.store` (fields
    ``input_tokens``, ``output_tokens``, ``prompt``).
    """
    base_in = [r["input_tokens"] for r in baseline_records]
    curr_in = [r["input_tokens"] for r in current_records]
    base_out = [r["output_tokens"] for r in baseline_records]
    curr_out = [r["output_tokens"] for r in current_records]
    report: dict = {
        "baseline_n": len(baseline_records),
        "current_n": len(current_records),
        "prompt_tokens": {
            "psi": psi(base_in, curr_in),
            "ks": ks_test(base_in, curr_in),
            "baseline_mean": round(float(np.mean(base_in)), 2),
            "current_mean": round(float(np.mean(curr_in)), 2),
        },
        "completion_tokens": {
            "psi": psi(base_out, curr_out),
            "ks": ks_test(base_out, curr_out),
            "baseline_mean": round(float(np.mean(base_out)), 2),
            "current_mean": round(float(np.mean(curr_out)), 2),
        },
    }
    if compute_embeddings:
        report["embedding_centroid"] = centroid_distance(
            [r["prompt"] for r in baseline_records],
            [r["prompt"] for r in current_records],
        )
    return report
