"""Caption retrieval, zero-shot categories, and the stage-2 decision rules."""

from __future__ import annotations

import numpy as np

from neuroclip.eval.retrieval import score_retrieval
from neuroclip.eval.stats import bootstrap_ci
from neuroclip.features.clip_extract import l2_normalize

TAU = 0.01
PAIRS = (
    ("early_v1v3", "ventral"),
    ("early_v1v3", "nsdgeneral"),
    ("ventral", "nsdgeneral"),
)


def class_probabilities(embeddings: np.ndarray, prompts: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Softmax over cosine / tau. Rows of both arguments are L2-normalized here."""
    images = l2_normalize(embeddings)
    texts = l2_normalize(prompts)
    logits = (images @ texts.T) / float(tau)
    logits = logits - logits.max(axis=1, keepdims=True)
    weights = np.exp(logits.astype(np.float64))
    return (weights / weights.sum(axis=1, keepdims=True)).astype(np.float64)


def _binary_f1(pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    pred_bool = np.asarray(pred, dtype=bool)
    label_bool = np.asarray(labels, dtype=bool)
    tp = np.logical_and(pred_bool, label_bool).sum(axis=1).astype(np.float64)
    fp = np.logical_and(pred_bool, ~label_bool).sum(axis=1).astype(np.float64)
    fn = np.logical_and(~pred_bool, label_bool).sum(axis=1).astype(np.float64)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )


def per_image_f1(probs: np.ndarray, labels: np.ndarray, threshold: float) -> np.ndarray:
    """Example-wise F1. Images with no positive class are NaN."""
    labels = np.asarray(labels, dtype=bool)
    scores = np.full(labels.shape[0], np.nan, dtype=np.float64)
    keep = labels.sum(axis=1) > 0
    if not np.any(keep):
        return scores
    scores[keep] = _binary_f1(np.asarray(probs)[keep] >= float(threshold), labels[keep])
    return scores


def per_image_ap(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Average precision of the class ranking on each image. Empty images are NaN."""
    labels = np.asarray(labels, dtype=bool)
    probabilities = np.asarray(probs, dtype=np.float64)
    scores = np.full(labels.shape[0], np.nan, dtype=np.float64)
    for row in range(labels.shape[0]):
        positive = labels[row]
        if int(positive.sum()) == 0:
            continue
        order = np.argsort(-probabilities[row], kind="mergesort")
        hits = positive[order].astype(np.float64)
        precision = np.cumsum(hits) / np.arange(1, hits.size + 1, dtype=np.float64)
        scores[row] = float(precision[hits.astype(bool)].mean())
    return scores


def select_threshold(probs: np.ndarray, labels: np.ndarray, grid: np.ndarray | None = None) -> dict:
    """One global threshold. Ties keep the smallest threshold on an ascending grid."""
    if grid is None:
        grid = np.linspace(0.001, 0.999, 999)
    labels = np.asarray(labels, dtype=bool)
    keep = labels.sum(axis=1) > 0
    if int(keep.sum()) == 0:
        raise ValueError("threshold selection needs at least one image with a positive class")
    kept_probs = np.asarray(probs, dtype=np.float64)[keep]
    kept_labels = labels[keep]
    means = []
    for threshold in grid:
        means.append(float(_binary_f1(kept_probs >= float(threshold), kept_labels).mean()))
    best = int(np.argmax(np.asarray(means)))
    return {
        "threshold": float(grid[best]),
        "val_example_f1": float(means[best]),
        "n_images": int(keep.sum()),
        "n_grid": int(grid.size),
    }


def finite_mean(values: np.ndarray) -> float:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return float("nan")
    return float(data.mean())


def caption_scores(pred: np.ndarray, captions: np.ndarray) -> dict:
    """Identity retrieval against caption vectors, plus the per-image arrays."""
    metrics = score_retrieval(pred, captions)
    return {
        "acc@1": metrics["acc@1"],
        "acc@5": metrics["acc@5"],
        "acc@10": metrics["acc@10"],
        "cosine_mean": metrics["cosine_mean"],
        "n": metrics["n"],
        "chance_at_1": metrics["chance_at_1"],
        "chance_at_5": metrics["chance_at_5"],
        "chance_at_10": metrics["chance_at_10"],
        "hit_at_1": (metrics["ranks"] == 0).astype(np.float64),
        "hit_at_5": (metrics["ranks"] < 5).astype(np.float64),
        "hit_at_10": (metrics["ranks"] < 10).astype(np.float64),
        "cosine_each": metrics["cosine_each"],
    }


def pearson(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    if a.size != b.size or a.size < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return float("nan")
    return float(a @ b / denom)


def content_comparison(score_a: np.ndarray, score_b: np.ndarray, name_a: str, name_b: str) -> dict:
    """Apply the stage-2 rule that separates strength from content."""
    a = np.asarray(score_a, dtype=np.float64)
    b = np.asarray(score_b, dtype=np.float64)
    corr = pearson(a, b)
    frac_a = float(np.mean(a > b))
    frac_b = float(np.mean(b > a))
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    if mean_a < mean_b:
        weaker, weaker_frac = name_a, frac_a
    elif mean_b < mean_a:
        weaker, weaker_frac = name_b, frac_b
    else:
        weaker, weaker_frac = "tie", float(min(frac_a, frac_b))
    if np.isfinite(corr) and corr >= 0.8 and weaker_frac < 0.15:
        label = "same_information_different_strength"
    elif np.isfinite(corr) and corr < 0.8 and frac_a >= 0.2 and frac_b >= 0.2:
        label = "partially_different_content"
    else:
        label = "unlabeled"
    return {
        "roi_a": name_a,
        "roi_b": name_b,
        "pearson": corr,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "fraction_a_higher": frac_a,
        "fraction_b_higher": frac_b,
        "weaker_roi": weaker,
        "weaker_fraction_higher": weaker_frac,
        "label": label,
        "n": int(a.size),
    }


def paired_difference_ci(left: np.ndarray, right: np.ndarray, n_boot: int, seed: int) -> dict:
    diff = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    interval = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    interval["excludes_zero"] = bool(interval["lo"] > 0 or interval["hi"] < 0)
    return interval


def intervals_separated(left: dict, right: dict) -> bool:
    return bool(left["hi"] < right["lo"] or right["hi"] < left["lo"])


def average_by_image(values: np.ndarray, image_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of rows that share an image id. Ids come back sorted."""
    ids = np.asarray(image_ids, dtype=np.int64)
    data = np.asarray(values, dtype=np.float32)
    order = np.argsort(ids, kind="mergesort")
    ids = ids[order]
    data = data[order]
    unique, starts = np.unique(ids, return_index=True)
    sums = np.add.reduceat(data, starts, axis=0)
    counts = np.diff(np.append(starts, ids.size)).astype(np.float32)
    return unique, (sums / counts[:, None]).astype(np.float32)


def two_way_identification(generated: np.ndarray, original: np.ndarray) -> float:
    """Pairwise two-way identification. Chance is 0.5."""
    left = l2_normalize(generated)
    right = l2_normalize(original)
    sims = left @ right.T
    n_images = sims.shape[0]
    if n_images < 2:
        raise ValueError("two-way identification needs at least 2 images")
    index_i, index_j = np.triu_indices(n_images, k=1)
    own_i = sims[index_i, index_i]
    own_j = sims[index_j, index_j]
    left_ok = own_i > sims[index_i, index_j]
    right_ok = own_j > sims[index_j, index_i]
    both = np.logical_and(left_ok, right_ok)
    one = np.logical_xor(left_ok, right_ok)
    scores = np.where(both, 1.0, np.where(one, 0.5, 0.0))
    return float(scores.mean())


def same_sign(left: float, right: float) -> bool:
    if left == 0 or right == 0:
        return False
    return bool((left > 0 and right > 0) or (left < 0 and right < 0))


def clear_difference(
    diff_ci: dict,
    matched_diff: float,
    worse_ci: dict,
    shuffled_point: float,
    true_point: float,
    better_point: float,
) -> dict:
    """Four stage-2 rules. A missing rule keeps the contrast from being called clear."""
    rules = {
        "interval_excludes_zero": bool(diff_ci["lo"] > 0 or diff_ci["hi"] < 0),
        "matched_same_sign": same_sign(float(diff_ci["mean"]), float(matched_diff)),
        "worse_above_shuffled": bool(float(worse_ci["lo"]) > float(shuffled_point)),
        "true_clip_above_better": bool(float(true_point) > float(better_point)),
    }
    return {"clear": bool(all(rules.values())), "rules": rules}
