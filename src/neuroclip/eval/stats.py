"""Bootstrap intervals, pairing permutations, and the shuffle control."""

from __future__ import annotations

import numpy as np

from neuroclip.eval.retrieval import metric_summary, score_retrieval


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Percentile interval of the resampled mean. The gallery is not rebuilt."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    samples = np.asarray(values, dtype=np.float64).reshape(-1)
    if samples.size == 0:
        raise ValueError("bootstrap values are empty")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, samples.size, size=samples.size)
        means[draw] = samples[chosen].mean()
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": float(samples.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
    }


def gallery_bootstrap(pred: np.ndarray, gallery: np.ndarray, n_boot: int, seed: int) -> dict:
    """Bootstrap Acc@1, Acc@5, Acc@10, and pairwise accuracy over query images."""
    metrics = score_retrieval(pred, gallery)
    hit_at_1 = (metrics["ranks"] == 0).astype(np.float64)
    hit_at_5 = (metrics["ranks"] < 5).astype(np.float64)
    hit_at_10 = (metrics["ranks"] < 10).astype(np.float64)
    return {
        "acc@1": bootstrap_ci(hit_at_1, n_boot=n_boot, seed=seed),
        "acc@5": bootstrap_ci(hit_at_5, n_boot=n_boot, seed=seed + 1),
        "pairwise": bootstrap_ci(metrics["pairwise_each"], n_boot=n_boot, seed=seed + 2),
        "acc@10": bootstrap_ci(hit_at_10, n_boot=n_boot, seed=seed + 3),
    }


def permutation_test(
    pred: np.ndarray,
    gallery: np.ndarray,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict:
    """Shuffle which gallery row is treated as the correct image for each prediction."""
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    observed = score_retrieval(pred, gallery)["acc@1"]
    rng = np.random.default_rng(seed)
    n_images = len(pred)
    null = np.empty(n_perm, dtype=np.float64)
    for draw in range(n_perm):
        order = rng.permutation(n_images)
        null[draw] = score_retrieval(pred, np.asarray(gallery)[order])["acc@1"]
    p_value = (float(np.sum(null >= observed)) + 1.0) / (n_perm + 1.0)
    return {
        "observed_acc@1": float(observed),
        "null_mean_acc@1": float(null.mean()),
        "p_value": float(p_value),
        "n_perm": int(n_perm),
    }


def shuffle_rows(values: np.ndarray, seed: int) -> np.ndarray:
    """Permute rows, breaking the pairing between responses and targets."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(values))
    return np.asarray(values)[order]


def decodability_decision(
    real_acc1_interval: dict,
    chance_at_1: float,
    permutation_p: float,
    shuffle_acc1_interval: dict,
    alpha: float = 0.05,
) -> dict:
    """Apply the three-part rule from the experiment protocol."""
    real_above = float(real_acc1_interval["lo"]) > float(chance_at_1)
    permutation_ok = float(permutation_p) < alpha
    shuffle_above = float(shuffle_acc1_interval["lo"]) > float(chance_at_1)
    passed = bool(real_above and permutation_ok and not shuffle_above)
    return {
        "passed": passed,
        "real_interval_above_chance": real_above,
        "permutation_p_below_alpha": permutation_ok,
        "shuffle_interval_above_chance": shuffle_above,
        "chance_at_1": float(chance_at_1),
        "alpha": float(alpha),
    }


def attach_scores(pred: np.ndarray, gallery: np.ndarray) -> dict:
    return metric_summary(score_retrieval(pred, gallery))
