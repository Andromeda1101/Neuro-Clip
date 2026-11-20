"""Split-half reliability on repeated training presentations."""

from __future__ import annotations

import numpy as np


def _groups(image_ids: np.ndarray) -> dict[int, list[int]]:
    grouped: dict[int, list[int]] = {}
    for row, image_id in enumerate(np.asarray(image_ids).reshape(-1).tolist()):
        grouped.setdefault(int(image_id), []).append(row)
    return grouped


def split_half_reliability(
    responses: np.ndarray,
    image_ids: np.ndarray,
    seed: int = 0,
) -> dict:
    """Pearson r across images between two random halves of each image's repeats.

    Images with fewer than two repeats are skipped. The correlation is computed
    per voxel, across images. Only pass training trials into this function.
    """
    values = np.asarray(responses, dtype=np.float32)
    grouped = _groups(image_ids)
    usable = {image_id: rows for image_id, rows in grouped.items() if len(rows) >= 2}
    if len(usable) < 3:
        return {
            "n_images": int(len(usable)),
            "mean_r": None,
            "median_r": None,
            "per_voxel_r": np.full(values.shape[1], np.nan, dtype=np.float32),
        }

    rng = np.random.default_rng(seed)
    half_a = []
    half_b = []
    for image_id in sorted(usable):
        rows = np.asarray(usable[image_id], dtype=np.int64)
        rng.shuffle(rows)
        midpoint = max(1, len(rows) // 2)
        if midpoint >= len(rows):
            midpoint = len(rows) - 1
        half_a.append(values[rows[:midpoint]].mean(axis=0))
        half_b.append(values[rows[midpoint:]].mean(axis=0))
    left = np.stack(half_a, axis=0)
    right = np.stack(half_b, axis=0)
    left_centered = left - left.mean(axis=0)
    right_centered = right - right.mean(axis=0)
    numerator = (left_centered * right_centered).sum(axis=0)
    denominator = np.sqrt((left_centered**2).sum(axis=0) * (right_centered**2).sum(axis=0))
    correlation = numerator / np.maximum(denominator, 1e-8)
    return {
        "n_images": int(len(usable)),
        "mean_r": float(np.mean(correlation)),
        "median_r": float(np.median(correlation)),
        "per_voxel_r": correlation.astype(np.float32, copy=False),
    }


def select_voxels_by_reliability(
    responses: np.ndarray,
    image_ids: np.ndarray,
    top_fraction: float,
    seed: int = 0,
) -> tuple[np.ndarray, dict]:
    """Keep the most reliable training voxels. ``top_fraction`` is in (0, 1]."""
    if top_fraction <= 0 or top_fraction > 1:
        raise ValueError(f"top_fraction must be in (0, 1], got {top_fraction}")
    reliability = split_half_reliability(responses, image_ids, seed=seed)
    scores = reliability["per_voxel_r"]
    n_keep = int(np.floor(scores.size * top_fraction + 0.5))
    n_keep = max(1, min(n_keep, scores.size))
    order = np.argsort(np.nan_to_num(scores, nan=-np.inf))
    chosen = np.sort(order[-n_keep:].astype(np.int64, copy=False))
    summary = {
        "n_images": reliability["n_images"],
        "mean_r": reliability["mean_r"],
        "median_r": reliability["median_r"],
        "n_voxels_kept": int(chosen.size),
        "top_fraction": float(top_fraction),
    }
    return chosen, summary
