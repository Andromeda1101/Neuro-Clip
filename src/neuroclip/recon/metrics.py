"""Low-level accuracy and semantic relevance of reconstructed images."""

from __future__ import annotations

import numpy as np

from neuroclip.eval.stats import bootstrap_ci
from neuroclip.features.clip_extract import l2_normalize
from neuroclip.semantics.metrics import clear_difference, finite_mean, pearson, two_way_identification

PAIRS = (
    ("early_v1v3", "ventral"),
    ("early_v1v3", "nsdgeneral"),
    ("ventral", "nsdgeneral"),
)
PER_IMAGE_METRICS = ("pixcorr", "ssim", "alexnet2", "alexnet5", "clip_cosine", "category_f1")
ACCURACY_METRICS = ("pixcorr", "ssim", "alexnet2", "alexnet5")
RELEVANCE_METRICS = ("clip_cosine", "clip_twoway", "category_f1")
DISSOCIATION_ACCURACY = ("pixcorr", "ssim")
DISSOCIATION_RELEVANCE = ("clip_twoway", "category_f1")


def pixcorr(left: np.ndarray, right: np.ndarray) -> float:
    return pearson(np.asarray(left, dtype=np.float64).reshape(-1), np.asarray(right, dtype=np.float64).reshape(-1))


def ssim_score(left: np.ndarray, right: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(left, right, data_range=1.0, channel_axis=2))


def bootstrap_twoway(generated: np.ndarray, original: np.ndarray, n_boot: int, seed: int) -> dict:
    observed = two_way_identification(generated, original)
    rng = np.random.default_rng(seed)
    n_images = len(generated)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, n_images, size=n_images)
        draws[draw] = two_way_identification(generated[chosen], original[chosen])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(observed), "lo": float(lo), "hi": float(hi), "n_boot": int(n_boot)}


def bootstrap_twoway_difference(
    generated_a: np.ndarray,
    generated_b: np.ndarray,
    original: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    observed = two_way_identification(generated_a, original) - two_way_identification(generated_b, original)
    rng = np.random.default_rng(seed)
    n_images = len(original)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, n_images, size=n_images)
        draws[draw] = two_way_identification(generated_a[chosen], original[chosen]) - two_way_identification(
            generated_b[chosen], original[chosen]
        )
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "mean": float(observed),
        "lo": float(lo),
        "hi": float(hi),
        "n_boot": int(n_boot),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def per_image_interval(values: np.ndarray, n_boot: int, seed: int) -> dict:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    interval = bootstrap_ci(finite, n_boot=n_boot, seed=seed)
    interval["mean"] = finite_mean(values)
    return interval


def higher_roi(diff_mean: float, roi_a: str, roi_b: str, clear: bool) -> str | None:
    if not clear or diff_mean == 0:
        return None
    return roi_a if diff_mean > 0 else roi_b


def dissociation_reading(contrast_rows: list[dict]) -> dict:
    """Separate low-level accuracy from semantic relevance when the four rules say so."""
    notes = []
    separated = False
    same = False
    for row in contrast_rows:
        if "early_v1v3" not in (row["roi_a"], row["roi_b"]):
            continue
        accuracy = [
            item["higher"]
            for item in row["metrics"]
            if item["metric"] in DISSOCIATION_ACCURACY and item["higher"] is not None
        ]
        relevance = [
            item["higher"]
            for item in row["metrics"]
            if item["metric"] in DISSOCIATION_RELEVANCE and item["higher"] is not None
        ]
        pair = f"{row['roi_a']} 与 {row['roi_b']}"
        if "early_v1v3" in accuracy and any(name in relevance for name in ("ventral", "nsdgeneral")):
            separated = True
            notes.append(f"{pair} 的低层准确度指向初级区，语义相关性指向高级区，记为准确度与相关性分离。")
        winners = set(accuracy) | set(relevance)
        if len(winners) == 1 and accuracy and relevance:
            same = True
            notes.append(f"{pair} 的准确度和相关性都指向 {next(iter(winners))}。")
        if relevance and not accuracy:
            notes.append(f"{pair} 的语义相关性有明显区别，低层准确度没有。")
        elif accuracy and not relevance:
            notes.append(f"{pair} 的低层准确度有明显区别，语义相关性没有。")
        elif not accuracy and not relevance:
            notes.append(f"{pair} 在用于分离判断的指标上没有明显区别。")
    if not notes:
        notes.append("没有一对比较同时满足明显区别的四条规则。")
    return {"dissociated": separated, "same_roi": same, "text": "".join(notes)}
