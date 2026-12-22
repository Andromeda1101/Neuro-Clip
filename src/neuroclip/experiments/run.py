"""Config-driven runners for the four protocol experiments."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from neuroclip.data.preprocess import rows_for_images
from neuroclip.data.rois import match_voxel_count
from neuroclip.data.splits import subsample_train_images
from neuroclip.eval.reliability import split_half_reliability
from neuroclip.eval.stats import decodability_decision, shuffle_rows
from neuroclip.experiments.common import (
    aligned_targets,
    fit_ridge_split,
    gallery_index,
    load_clip,
    load_configs,
    load_roi,
    load_split,
    make_lambdas,
    output_dir,
    processed_subject_dir,
    repeat_summary,
    score_pair,
    statistics_block,
)
from neuroclip.models.mlp import predict_mlp, select_mlp
from neuroclip.utils.io import dump_json
from neuroclip.utils.seed import set_seed

LOGGER = logging.getLogger(__name__)


def _targets(clip_ids, embeddings, image_ids):
    return aligned_targets(clip_ids, embeddings, image_ids)


def _save_prediction(path: Path, pred: np.ndarray, target: np.ndarray, test_ids, gallery_ids, subset) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        pred_test=pred,
        gallery_Z=target,
        test_ids=np.asarray(test_ids),
        gallery_ids=np.asarray(gallery_ids),
        subset_index=np.asarray(subset),
    )


def _roi_bundle(subject_dir: Path, split: dict, clip_ids, embeddings, roi: str) -> dict:
    arrays = load_roi(subject_dir, roi)
    subset = gallery_index(arrays["test_ids"], split["gallery_ids"])
    return {
        "arrays": arrays,
        "subset": subset,
        "z_train": _targets(clip_ids, embeddings, arrays["train_ids"]),
        "z_val": _targets(clip_ids, embeddings, arrays["val_ids"]),
        "z_test": _targets(clip_ids, embeddings, arrays["test_ids"]),
    }


def run_exp1(experiment: dict, data_cfg: dict) -> dict:
    """Real pairing versus a shuffled-pairing refit on nsdgeneral."""
    set_seed(int(experiment.get("seed", 0)))
    subject_dir = processed_subject_dir(data_cfg)
    split = load_split(subject_dir)
    clip_ids, embeddings = load_clip(subject_dir)
    roi = experiment.get("rois", ["nsdgeneral"])[0]
    bundle = _roi_bundle(subject_dir, split, clip_ids, embeddings, roi)
    arrays = bundle["arrays"]
    lambdas = make_lambdas(experiment)
    device = experiment.get("device", "cpu")

    model, path, pred = fit_ridge_split(
        arrays["train_X"],
        bundle["z_train"],
        arrays["val_X"],
        bundle["z_val"],
        arrays["test_X"],
        lambdas,
        device,
    )
    scores = score_pair(pred, bundle["z_test"], bundle["subset"])
    stats = statistics_block(pred[bundle["subset"]], bundle["z_test"][bundle["subset"]], experiment)

    shuffle_cfg = experiment.get("shuffle_control", {"enabled": True, "seed": 0})
    shuffle_block = None
    shuffle_pred = None
    if shuffle_cfg.get("enabled", True):
        shuffled_z = shuffle_rows(bundle["z_train"], seed=int(shuffle_cfg.get("seed", 0)))
        shuffle_model, shuffle_path, shuffle_pred = fit_ridge_split(
            arrays["train_X"],
            shuffled_z,
            arrays["val_X"],
            bundle["z_val"],
            arrays["test_X"],
            lambdas,
            device,
        )
        shuffle_scores = score_pair(shuffle_pred, bundle["z_test"], bundle["subset"])
        shuffle_stats = statistics_block(
            shuffle_pred[bundle["subset"]],
            bundle["z_test"][bundle["subset"]],
            experiment,
        )
        shuffle_block = {
            "seed": int(shuffle_cfg.get("seed", 0)),
            "selected_lambda": float(shuffle_model.lam),
            "scores": shuffle_scores,
            "statistics": shuffle_stats,
            "lambda_path": shuffle_path,
        }

    reliability = split_half_reliability(arrays["train_X"], arrays["train_ids"], seed=0)
    decision = None
    shuffle_stats = None if shuffle_block is None else shuffle_block["statistics"]
    if (
        stats
        and shuffle_stats
        and "bootstrap" in stats
        and "permutation" in stats
        and "bootstrap" in shuffle_stats
    ):
        decision = decodability_decision(
            stats["bootstrap"]["acc@1"],
            scores["gallery300"]["chance_at_1"],
            stats["permutation"]["p_value"],
            shuffle_stats["bootstrap"]["acc@1"],
        )

    payload = {
        "experiment": "exp1",
        "roi": roi,
        "n_train_trials": int(arrays["train_X"].shape[0]),
        "n_train_images": int(np.unique(arrays["train_ids"]).size),
        "n_voxels": int(arrays["train_X"].shape[1]),
        "selected_lambda": float(model.lam),
        "lambda_path": path,
        "scores": scores,
        "statistics": stats,
        "shuffle_control": {
            key: value for key, value in (shuffle_block or {}).items() if key != "lambda_path"
        },
        "shuffle_lambda_path": None if shuffle_block is None else shuffle_block["lambda_path"],
        "reliability": {
            "n_images": reliability["n_images"],
            "mean_r": reliability["mean_r"],
            "median_r": reliability["median_r"],
        },
        "decision": decision,
    }
    destination = output_dir(experiment, data_cfg, roi)
    dump_json(destination / "metrics.json", payload)
    _save_prediction(
        destination / "predictions.npz",
        pred,
        bundle["z_test"],
        arrays["test_ids"],
        split["gallery_ids"],
        bundle["subset"],
    )
    if shuffle_pred is not None:
        _save_prediction(
            destination / "predictions_shuffle.npz",
            shuffle_pred,
            bundle["z_test"],
            arrays["test_ids"],
            split["gallery_ids"],
            bundle["subset"],
        )
    LOGGER.info("exp1 %s Acc@1 gallery=%s", roi, scores["gallery300"]["acc@1"])
    return payload


def run_exp2(experiment: dict, data_cfg: dict) -> dict:
    """Compare ROIs at full width and at a matched voxel count."""
    set_seed(int(experiment.get("seed", 0)))
    subject_dir = processed_subject_dir(data_cfg)
    split = load_split(subject_dir)
    clip_ids, embeddings = load_clip(subject_dir)
    lambdas = make_lambdas(experiment)
    device = experiment.get("device", "cpu")
    rois = list(experiment["rois"])
    full = {}
    widths = {}
    for roi in rois:
        bundle = _roi_bundle(subject_dir, split, clip_ids, embeddings, roi)
        arrays = bundle["arrays"]
        widths[roi] = int(arrays["train_X"].shape[1])
        _, path, pred = fit_ridge_split(
            arrays["train_X"],
            bundle["z_train"],
            arrays["val_X"],
            bundle["z_val"],
            arrays["test_X"],
            lambdas,
            device,
        )
        scores = score_pair(pred, bundle["z_test"], bundle["subset"])
        stats = statistics_block(pred[bundle["subset"]], bundle["z_test"][bundle["subset"]], experiment)
        best = max(path, key=lambda record: (record["val_pairwise"], record["val_cosine_mean"]))
        full[roi] = {
            "n_voxels": widths[roi],
            "selected_lambda": best["lambda"],
            "scores": scores,
            "statistics": stats,
        }
        destination = output_dir(experiment, data_cfg, roi)
        dump_json(destination / "metrics.json", {"experiment": "exp2", "condition": "full", **full[roi]})
        _save_prediction(
            destination / "predictions.npz",
            pred,
            bundle["z_test"],
            arrays["test_ids"],
            split["gallery_ids"],
            bundle["subset"],
        )

    matched_cfg = experiment.get("voxel_match", {"n_repeats": 20, "seed": 0})
    draws = match_voxel_count(
        widths,
        n_repeats=int(matched_cfg.get("n_repeats", 20)),
        base_seed=int(matched_cfg.get("seed", 0)),
    )
    matched = {"n_voxels": int(min(widths.values())), "n_repeats": int(matched_cfg.get("n_repeats", 20)), "rois": {}}
    for roi in rois:
        bundle = _roi_bundle(subject_dir, split, clip_ids, embeddings, roi)
        arrays = bundle["arrays"]
        per_repeat = []
        for repeat, columns in enumerate(draws[roi]):
            _, path, pred = fit_ridge_split(
                arrays["train_X"][:, columns],
                bundle["z_train"],
                arrays["val_X"][:, columns],
                bundle["z_val"],
                arrays["test_X"][:, columns],
                lambdas,
                device,
            )
            scores = score_pair(pred, bundle["z_test"], bundle["subset"])
            best = max(path, key=lambda record: (record["val_pairwise"], record["val_cosine_mean"]))
            per_repeat.append(
                {
                    "repeat": repeat,
                    "selected_lambda": best["lambda"],
                    "acc@1": scores["gallery300"]["acc@1"],
                    "acc@5": scores["gallery300"]["acc@5"],
                    "acc@10": scores["gallery300"]["acc@10"],
                    "pairwise": scores["gallery300"]["pairwise"],
                    "cosine_mean": scores["gallery300"]["cosine_mean"],
                }
            )
        matched["rois"][roi] = {
            "acc@1": repeat_summary([item["acc@1"] for item in per_repeat]),
            "acc@5": repeat_summary([item["acc@5"] for item in per_repeat]),
            "acc@10": repeat_summary([item["acc@10"] for item in per_repeat]),
            "pairwise": repeat_summary([item["pairwise"] for item in per_repeat]),
            "cosine_mean": repeat_summary([item["cosine_mean"] for item in per_repeat]),
        }
        dump_json(output_dir(experiment, data_cfg, roi) / "voxel_matched.json", matched["rois"][roi])

    payload = {"experiment": "exp2", "full": full, "voxel_matched": matched}
    dump_json(resolve_subject_summary(experiment, data_cfg), payload)
    return payload


def run_exp3(experiment: dict, data_cfg: dict) -> dict:
    """Learning curves over fractions of training images."""
    set_seed(int(experiment.get("seed", 0)))
    subject_dir = processed_subject_dir(data_cfg)
    split = load_split(subject_dir)
    clip_ids, embeddings = load_clip(subject_dir)
    lambdas = make_lambdas(experiment)
    device = experiment.get("device", "cpu")
    fractions = [float(value) for value in experiment["fractions"]]
    seeds = [int(value) for value in experiment.get("subset_seeds", [0, 1, 2])]
    curves = {}
    for roi in experiment["rois"]:
        bundle = _roi_bundle(subject_dir, split, clip_ids, embeddings, roi)
        arrays = bundle["arrays"]
        train_images = np.unique(arrays["train_ids"])
        records = []
        for fraction in fractions:
            fraction_seeds = [0] if fraction == 1 else seeds
            for subset_seed in fraction_seeds:
                kept_images = subsample_train_images(train_images, fraction, subset_seed)
                train_x, train_ids = rows_for_images(arrays["train_X"], arrays["train_ids"], kept_images)
                train_z = _targets(clip_ids, embeddings, train_ids)
                _, path, pred = fit_ridge_split(
                    train_x,
                    train_z,
                    arrays["val_X"],
                    bundle["z_val"],
                    arrays["test_X"],
                    lambdas,
                    device,
                )
                scores = score_pair(pred, bundle["z_test"], bundle["subset"])
                best = max(path, key=lambda record: (record["val_pairwise"], record["val_cosine_mean"]))
                records.append(
                    {
                        "fraction": fraction,
                        "seed": int(subset_seed),
                        "n_train_images": int(kept_images.size),
                        "n_train_trials": int(train_x.shape[0]),
                        "selected_lambda": best["lambda"],
                        "gallery300": scores["gallery300"],
                    }
                )
        curves[roi] = records
        dump_json(output_dir(experiment, data_cfg, roi) / "metrics.json", {"experiment": "exp3", "roi": roi, "curve": records})
    payload = {"experiment": "exp3", "curves": curves}
    dump_json(resolve_subject_summary(experiment, data_cfg), payload)
    return payload


def run_exp4(experiment: dict, data_cfg: dict) -> dict:
    """Ridge versus a validation-chosen two-layer MLP."""
    set_seed(int(experiment.get("seed", 0)))
    subject_dir = processed_subject_dir(data_cfg)
    split = load_split(subject_dir)
    clip_ids, embeddings = load_clip(subject_dir)
    lambdas = make_lambdas(experiment)
    device = experiment.get("device", "cpu")
    mlp_cfg = experiment.get("mlp", {})
    comparison = {}
    for roi in experiment["rois"]:
        bundle = _roi_bundle(subject_dir, split, clip_ids, embeddings, roi)
        arrays = bundle["arrays"]
        _, ridge_path, ridge_pred = fit_ridge_split(
            arrays["train_X"],
            bundle["z_train"],
            arrays["val_X"],
            bundle["z_val"],
            arrays["test_X"],
            lambdas,
            device,
        )
        ridge_scores = score_pair(ridge_pred, bundle["z_test"], bundle["subset"])
        mlp_model, mlp_info = select_mlp(
            arrays["train_X"],
            bundle["z_train"],
            arrays["val_X"],
            bundle["z_val"],
            hidden_dims=list(mlp_cfg.get("hidden_dims", [1024, 2048])),
            dropout=float(mlp_cfg.get("dropout", 0.5)),
            weight_decay=float(mlp_cfg.get("weight_decay", 1e-4)),
            lr=float(mlp_cfg.get("lr", 1e-3)),
            max_epochs=int(mlp_cfg.get("max_epochs", 100)),
            patience=int(mlp_cfg.get("patience", 10)),
            batch_size=int(mlp_cfg.get("batch_size", 256)),
            device=device,
            seed=int(experiment.get("seed", 0)),
        )
        mlp_pred = predict_mlp(mlp_model, arrays["test_X"], device)
        mlp_scores = score_pair(mlp_pred, bundle["z_test"], bundle["subset"])
        best = max(ridge_path, key=lambda record: (record["val_pairwise"], record["val_cosine_mean"]))
        comparison[roi] = {
            "ridge": {"selected_lambda": best["lambda"], "scores": ridge_scores},
            "mlp": {"selection": mlp_info, "scores": mlp_scores},
            "acc@1_mlp_minus_ridge": (
                mlp_scores["gallery300"]["acc@1"] - ridge_scores["gallery300"]["acc@1"]
            ),
        }
        destination = output_dir(experiment, data_cfg, roi)
        dump_json(destination / "metrics.json", {"experiment": "exp4", "roi": roi, **comparison[roi]})
        _save_prediction(
            destination / "predictions_ridge.npz",
            ridge_pred,
            bundle["z_test"],
            arrays["test_ids"],
            split["gallery_ids"],
            bundle["subset"],
        )
        _save_prediction(
            destination / "predictions_mlp.npz",
            mlp_pred,
            bundle["z_test"],
            arrays["test_ids"],
            split["gallery_ids"],
            bundle["subset"],
        )
    payload = {"experiment": "exp4", "rois": comparison}
    dump_json(resolve_subject_summary(experiment, data_cfg), payload)
    return payload


def resolve_subject_summary(experiment: dict, data_cfg: dict) -> Path:
    from neuroclip.data.nsd import subject_tag

    return resolve_output_root(experiment) / subject_tag(int(data_cfg["subject"])) / "summary.json"


def resolve_output_root(experiment: dict) -> Path:
    from neuroclip.utils.io import resolve_path

    return resolve_path(experiment["output_dir"])


RUNNERS = {
    "exp1": run_exp1,
    "exp2": run_exp2,
    "exp3": run_exp3,
    "exp4": run_exp4,
}


def run_experiment(config_path: str | Path) -> dict:
    experiment, data_cfg = load_configs(config_path)
    name = experiment["experiment"]
    if name not in RUNNERS:
        raise KeyError(f"Unknown experiment {name!r}")
    return RUNNERS[name](experiment, data_cfg)
