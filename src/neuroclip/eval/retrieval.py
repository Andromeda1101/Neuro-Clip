"""Retrieval metrics on cosine similarity.

Predictions and gallery rows are aligned: row ``i`` is the same image.
Similarities use both vector norms, so ridge outputs do not need to be
unit-length beforehand.
"""

from __future__ import annotations

import numpy as np

from neuroclip.features.clip_extract import l2_normalize

_TIE_TOL = 1e-6


def cosine_matrix(pred: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    left = l2_normalize(pred)
    right = l2_normalize(gallery)
    if left.shape[1] != right.shape[1]:
        raise ValueError(f"embedding dims differ: {left.shape[1]} vs {right.shape[1]}")
    return left @ right.T


def score_retrieval(pred: np.ndarray, gallery: np.ndarray) -> dict:
    """Score identity retrieval of ``pred[i]`` against ``gallery``."""
    predicted = np.asarray(pred, dtype=np.float32)
    candidates = np.asarray(gallery, dtype=np.float32)
    if predicted.shape != candidates.shape or predicted.ndim != 2:
        raise ValueError(
            f"pred and gallery must share shape (n, d), got {predicted.shape} and {candidates.shape}"
        )
    n_images = predicted.shape[0]
    if n_images < 2:
        raise ValueError("retrieval needs at least 2 images")

    sims = cosine_matrix(predicted, candidates)
    order = np.argsort(-sims, axis=1, kind="mergesort")
    ranks = np.argmax(order == np.arange(n_images)[:, None], axis=1)
    diagonal = np.diag(sims)
    difference = diagonal[:, None] - sims
    n_better = (difference > _TIE_TOL).sum(axis=1)
    n_ties = (np.abs(difference) <= _TIE_TOL).sum(axis=1) - 1
    pairwise_each = (n_better + 0.5 * n_ties) / (n_images - 1)

    return {
        "acc@1": float(np.mean(ranks == 0)),
        "acc@5": float(np.mean(ranks < 5)),
        "acc@10": float(np.mean(ranks < 10)),
        "pairwise": float(np.mean(pairwise_each)),
        "cosine_mean": float(diagonal.mean()),
        "mse": float(np.mean((predicted - candidates) ** 2)),
        "n": int(n_images),
        "chance_at_1": 1.0 / n_images,
        "chance_at_5": min(5.0, float(n_images)) / n_images,
        "chance_at_10": min(10.0, float(n_images)) / n_images,
        "ranks": ranks.astype(np.int64, copy=False),
        "pairwise_each": pairwise_each.astype(np.float64, copy=False),
        "cosine_each": diagonal.astype(np.float64, copy=False),
    }


def metric_summary(metrics: dict) -> dict:
    """Drop per-image arrays before writing JSON."""
    skip = {"ranks", "pairwise_each", "cosine_each"}
    return {key: value for key, value in metrics.items() if key not in skip}
