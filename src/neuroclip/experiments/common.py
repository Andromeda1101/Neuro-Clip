"""Shared loading and scoring used by the four experiment runners."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neuroclip.data.nsd import subject_tag
from neuroclip.eval.retrieval import metric_summary, score_retrieval
from neuroclip.eval.stats import gallery_bootstrap, permutation_test
from neuroclip.features.clip_extract import embeddings_for_ids
from neuroclip.models.ridge import lambda_grid, predict_ridge, select_ridge
from neuroclip.utils.io import load_yaml, resolve_path


def load_configs(experiment_path: str | Path) -> tuple[dict, dict]:
    experiment = load_yaml(experiment_path)
    data = load_yaml(resolve_path(experiment["data_config"]))
    return experiment, data


def processed_subject_dir(data_cfg: dict) -> Path:
    return resolve_path(data_cfg["processed_dir"]) / subject_tag(int(data_cfg["subject"]))


def output_dir(experiment: dict, data_cfg: dict, roi: str) -> Path:
    root = resolve_path(experiment["output_dir"])
    return root / subject_tag(int(data_cfg["subject"])) / roi


def load_split(subject_dir: Path) -> dict[str, np.ndarray]:
    path = subject_dir / "split.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/prepare_betas.py before training."
        )
    archive = np.load(path)
    required = ("train_ids", "val_ids", "test_ids", "gallery_ids")
    missing = [key for key in required if key not in archive]
    if missing:
        raise KeyError(f"{path} is missing {missing}")
    return {key: archive[key].astype(np.int64, copy=False) for key in required}


def load_clip(subject_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    path = subject_dir / "clip" / "embeddings.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run scripts/extract_clip.py before training."
        )
    archive = np.load(path)
    return archive["ids"].astype(np.int64, copy=False), np.asarray(archive["embeddings"], dtype=np.float32)


def load_roi(subject_dir: Path, roi: str) -> dict[str, np.ndarray]:
    root = subject_dir / "rois" / roi
    names = {
        "train_X": "train_X.npy",
        "train_ids": "train_image_ids.npy",
        "val_X": "val_X.npy",
        "val_ids": "val_image_ids.npy",
        "test_X": "test_X.npy",
        "test_ids": "test_image_ids.npy",
    }
    missing = [root / filename for filename in names.values() if not (root / filename).is_file()]
    if missing:
        raise FileNotFoundError(
            f"ROI {roi} is incomplete under {root}. Missing: "
            + ", ".join(path.name for path in missing)
        )
    loaded = {key: np.load(root / filename) for key, filename in names.items()}
    for key in ("train_ids", "val_ids", "test_ids"):
        loaded[key] = loaded[key].astype(np.int64, copy=False)
    for key in ("train_X", "val_X", "test_X"):
        loaded[key] = np.asarray(loaded[key], dtype=np.float32)
    return loaded


def gallery_index(test_ids: np.ndarray, gallery_ids: np.ndarray) -> np.ndarray:
    """Row positions of the fixed gallery inside the averaged test matrix."""
    lookup = {int(image_id): row for row, image_id in enumerate(np.asarray(test_ids).tolist())}
    missing = [int(image_id) for image_id in gallery_ids.tolist() if int(image_id) not in lookup]
    if missing:
        raise KeyError(f"Gallery ids missing from the test matrix, e.g. {missing[:5]}")
    return np.asarray([lookup[int(image_id)] for image_id in gallery_ids.tolist()], dtype=np.int64)


def aligned_targets(clip_ids: np.ndarray, embeddings: np.ndarray, image_ids: np.ndarray) -> np.ndarray:
    return embeddings_for_ids(clip_ids, embeddings, image_ids)


def make_lambdas(experiment: dict) -> np.ndarray:
    grid = experiment["lambdas"]
    return lambda_grid(float(grid["start"]), float(grid["stop"]), int(grid["num"]))


def score_pair(pred: np.ndarray, target: np.ndarray, subset: np.ndarray) -> dict:
    full = metric_summary(score_retrieval(pred, target))
    gallery = metric_summary(score_retrieval(pred[subset], target[subset]))
    return {"full": full, "gallery300": gallery}


def statistics_block(pred: np.ndarray, target: np.ndarray, experiment: dict) -> dict | None:
    stats_cfg = experiment.get("statistics", {})
    if not stats_cfg or not (stats_cfg.get("bootstrap") or stats_cfg.get("permutation")):
        return None
    seed = int(stats_cfg.get("seed", 0))
    block = {}
    if stats_cfg.get("bootstrap", False):
        block["bootstrap"] = gallery_bootstrap(
            pred,
            target,
            n_boot=int(stats_cfg.get("n_boot", 1000)),
            seed=seed,
        )
    if stats_cfg.get("permutation", False):
        block["permutation"] = permutation_test(
            pred,
            target,
            n_perm=int(stats_cfg.get("n_perm", 1000)),
            seed=seed,
        )
    return block


def fit_ridge_split(
    train_x: np.ndarray,
    train_z: np.ndarray,
    val_x: np.ndarray,
    val_z: np.ndarray,
    test_x: np.ndarray,
    lambdas: np.ndarray,
    device: str,
) -> tuple[object, list[dict], np.ndarray]:
    model, path = select_ridge(train_x, train_z, val_x, val_z, lambdas, device=device)
    prediction = predict_ridge(model, test_x)
    return model, path, prediction


def repeat_summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "lo": float(np.quantile(array, 0.025)),
        "hi": float(np.quantile(array, 0.975)),
        "n": int(array.size),
        "values": array.tolist(),
    }
