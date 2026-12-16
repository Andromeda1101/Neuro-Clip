"""Experiment 5: semantic content and semantic decoding across visual ROIs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from neuroclip.data.rois import match_voxel_count
from neuroclip.eval.stats import bootstrap_ci
from neuroclip.experiments.common import (
    fit_ridge_split,
    load_clip,
    load_roi,
    load_split,
    make_lambdas,
    processed_subject_dir,
)
from neuroclip.features.clip_extract import embeddings_for_ids
from neuroclip.models.ridge import predict_ridge, select_ridge_mse
from neuroclip.semantics.coco import load_semantic_bundle, lookup_rows
from neuroclip.semantics.metrics import (
    PAIRS,
    average_by_image,
    caption_scores,
    class_probabilities,
    content_comparison,
    finite_mean,
    intervals_separated,
    paired_difference_ci,
    per_image_ap,
    per_image_f1,
)
from neuroclip.semantics.plots import save_exp5_figures
from neuroclip.utils.io import dump_json, resolve_path

LOGGER = logging.getLogger(__name__)
ROIS = ("early_v1v3", "midventral", "ventral", "nsdgeneral")


def _load_exp2_gallery(predictions: Path) -> dict[str, np.ndarray]:
    archive = np.load(predictions)
    subset = archive["subset_index"].astype(np.int64, copy=False)
    return {
        "gallery_pred": np.asarray(archive["pred_test"][subset], dtype=np.float32),
        "gallery_target": np.asarray(archive["gallery_Z"][subset], dtype=np.float32),
        "gallery_ids": archive["gallery_ids"].astype(np.int64, copy=False),
    }


def _image_predictions(model, responses: np.ndarray, image_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return average_by_image(predict_ridge(model, responses), image_ids)


def _fit_image_level(bundle: dict, arrays: dict, columns: np.ndarray | None, lambdas, device: str) -> dict:
    train_x = arrays["train_X"] if columns is None else arrays["train_X"][:, columns]
    val_x = arrays["val_X"] if columns is None else arrays["val_X"][:, columns]
    test_x = arrays["test_X"] if columns is None else arrays["test_X"][:, columns]
    model, path, test_pred = fit_ridge_split(
        train_x, bundle["z_train"], val_x, bundle["z_val"], test_x, lambdas, device
    )
    train_ids, train_pred = _image_predictions(model, train_x, arrays["train_ids"])
    val_ids, val_pred = _image_predictions(model, val_x, arrays["val_ids"])
    best = max(path, key=lambda record: (record["val_pairwise"], record["val_cosine_mean"]))
    return {
        "model_lambda": best["lambda"],
        "train_ids": train_ids,
        "train_pred": train_pred,
        "val_ids": val_ids,
        "val_pred": val_pred,
        "test_ids": arrays["test_ids"],
        "test_pred": test_pred,
    }


def _save_image_level(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train_ids=payload["train_ids"],
        train_pred=payload["train_pred"],
        val_ids=payload["val_ids"],
        val_pred=payload["val_pred"],
        test_ids=payload["test_ids"],
        test_pred=payload["test_pred"],
        model_lambda=np.asarray(payload["model_lambda"]),
    )


def _load_image_level(path: Path) -> dict:
    archive = np.load(path)
    return {
        "model_lambda": float(archive["model_lambda"]),
        "train_ids": archive["train_ids"].astype(np.int64, copy=False),
        "train_pred": np.asarray(archive["train_pred"], dtype=np.float32),
        "val_ids": archive["val_ids"].astype(np.int64, copy=False),
        "val_pred": np.asarray(archive["val_pred"], dtype=np.float32),
        "test_ids": archive["test_ids"].astype(np.int64, copy=False),
        "test_pred": np.asarray(archive["test_pred"], dtype=np.float32),
    }


def _align(payload: dict, split: str, query_ids: np.ndarray) -> np.ndarray:
    from neuroclip.semantics.coco import lookup_rows

    return payload[f"{split}_pred"][lookup_rows(payload[f"{split}_ids"], query_ids)]


def _category_block(pred: np.ndarray, labels: np.ndarray, prompts: np.ndarray, threshold: float, tau: float) -> dict:
    probs = class_probabilities(pred, prompts, tau=tau)
    f1 = per_image_f1(probs, labels, threshold)
    ap = per_image_ap(probs, labels)
    return {"f1_each": f1, "ap_each": ap, "f1": finite_mean(f1), "ap": finite_mean(ap), "n": int(np.isfinite(f1).sum())}


def _point_record(caption: dict, category: dict, identity: float | None, n_voxels: int | None) -> dict:
    record = {
        "caption_acc@1": caption["acc@1"],
        "caption_acc@5": caption["acc@5"],
        "caption_cosine": caption["cosine_mean"],
        "caption_n": caption["n"],
        "caption_chance_at_1": caption["chance_at_1"],
        "category_f1": category["f1"],
        "category_ap": category["ap"],
        "category_n": category["n"],
    }
    if identity is not None:
        record["identity_acc@1"] = identity
    if n_voxels is not None:
        record["n_voxels"] = n_voxels
    return record


def _residual_direction(
    source: dict,
    target: dict,
    gallery_ids: np.ndarray,
    captions: np.ndarray,
    keep: np.ndarray,
    lambdas: np.ndarray,
    device: str,
    n_boot: int,
    source_name: str,
    target_name: str,
) -> dict:
    """Residual of ``target`` after a ridge written from ``source``.

    The empty residual refits after shuffling source rows (seed 0). Its test
    residual is then row-permuted, so caption retrieval sees a misaligned
    leftover. Unique semantic information is recorded only when the real
    residual's Acc@1 interval sits entirely above that empty residual.
    """
    src_train = source["train_pred"]
    tgt_train = target["train_pred"][lookup_rows(target["train_ids"], source["train_ids"])]
    src_val = source["val_pred"]
    tgt_val = target["val_pred"][lookup_rows(target["val_ids"], source["val_ids"])]
    src_gallery = _align(source, "test", gallery_ids)
    tgt_gallery = _align(target, "test", gallery_ids)
    real_model, _ = select_ridge_mse(src_train, tgt_train, src_val, tgt_val, lambdas, device=device)
    real = tgt_gallery - predict_ridge(real_model, src_gallery)

    rng = np.random.default_rng(0)
    train_perm = rng.permutation(src_train.shape[0])
    val_perm = rng.permutation(src_val.shape[0])
    null_model, _ = select_ridge_mse(
        src_train[train_perm],
        tgt_train,
        src_val[val_perm],
        tgt_val,
        lambdas,
        device=device,
    )
    gallery_perm = np.random.default_rng(0).permutation(src_gallery.shape[0])
    empty = tgt_gallery[gallery_perm] - predict_ridge(null_model, src_gallery[gallery_perm])
    real_scores = caption_scores(real[keep], captions)
    empty_scores = caption_scores(empty[keep], captions)
    real_ci = bootstrap_ci(real_scores["hit_at_1"], n_boot=n_boot, seed=0)
    empty_ci = bootstrap_ci(empty_scores["hit_at_1"], n_boot=n_boot, seed=0)
    return {
        "source": source_name,
        "target": target_name,
        "lambda": real_model.lam,
        "null_lambda": null_model.lam,
        "residual_acc@1": real_scores["acc@1"],
        "residual_interval": real_ci,
        "null_acc@1": empty_scores["acc@1"],
        "null_interval": empty_ci,
        "chance_at_1": real_scores["chance_at_1"],
        "unique_semantic_information": bool(real_ci["lo"] > empty_ci["hi"]),
    }


def _reading(contrasts: list[dict], content: dict, residuals: list[dict]) -> str:
    lines = []
    for contrast in contrasts:
        ability = []
        if contrast["caption_full_excludes_zero"] and contrast["caption_matched_separated"]:
            ability.append("字幕检索")
        if contrast["category_full_excludes_zero"] and contrast["category_matched_separated"]:
            ability.append("类别 F1")
        pair = f"{contrast['roi_a']} 与 {contrast['roi_b']}"
        if ability:
            lines.append(f"{pair} 在配平后的{'、'.join(ability)}上仍然可分。")
        elif contrast["caption_full_excludes_zero"] or contrast["category_full_excludes_zero"]:
            lines.append(f"{pair} 的全维度语义差异在配平后区间重叠，按协议归到输入维度。")
        else:
            lines.append(f"{pair} 的字幕检索和类别 F1 都没有达到可分。")
    label = content["early_vs_ventral"]["label"]
    label_text = {
        "same_information_different_strength": "初级区与高级腹侧的图像级字幕余弦高度一致，差异记为同一类语义信息、强度不同。",
        "partially_different_content": "初级区与高级腹侧的图像级字幕余弦只有部分一致，内容记为不完全相同。",
        "unlabeled": "初级区与高级腹侧的相关和双向比例落在两条规则之间，不贴内容标签。",
    }[label]
    lines.append(label_text)
    for item in residuals:
        direction = f"从 {item['source']} 投影掉之后的 {item['target']}"
        if item["unique_semantic_information"]:
            lines.append(f"{direction} 的残差字幕检索高于空残差，记为有不能被对方线性写出的语义信息。")
        else:
            lines.append(f"{direction} 的残差没有高于空残差，不记为额外语义信息。")
    return "".join(lines)


def run_exp5(experiment: dict, data_cfg: dict) -> dict:
    subject_dir = processed_subject_dir(data_cfg)
    semantics = load_semantic_bundle(subject_dir / "semantics")
    split = load_split(subject_dir)
    clip_ids, embeddings = load_clip(subject_dir)
    lambdas = make_lambdas(experiment)
    device = experiment.get("device", "cpu")
    tau = float(experiment.get("tau", 0.01))
    stats = experiment.get("statistics", {})
    n_boot = int(stats.get("n_boot", 1000))
    output = resolve_path(experiment["output_dir"]) / subject_dir.name
    prediction_root = resolve_path(experiment.get("predictions_dir", "outputs/exp2")) / subject_dir.name
    rois = list(experiment.get("rois", ROIS))
    threshold = semantics["threshold"]
    prompts = semantics["prompt_embeddings"]

    galleries = {roi: _load_exp2_gallery(prediction_root / roi / "predictions.npz") for roi in rois}
    gallery_ids = galleries[rois[0]]["gallery_ids"]
    for roi in rois[1:]:
        if not np.array_equal(galleries[roi]["gallery_ids"], gallery_ids):
            raise ValueError(f"{roi} gallery ids differ from {rois[0]}")
    rows = lookup_rows(semantics["ids"], gallery_ids)
    caption_keep = semantics["has_caption"][rows]
    category_keep = np.logical_and(semantics["has_instance"][rows], semantics["multi_hot"][rows].sum(axis=1) > 0)
    captions = semantics["caption_embeddings"][rows][caption_keep]
    category_labels = semantics["multi_hot"][rows][category_keep]
    if int(caption_keep.sum()) < 2:
        raise ValueError("fewer than 2 gallery images have captions")
    LOGGER.info(
        "Gallery %s: %s with captions, %s with categories",
        gallery_ids.size,
        int(caption_keep.sum()),
        int(category_keep.sum()),
    )

    image_level = {}
    widths = {}
    for roi in rois:
        cache = output / roi / "image_predictions.npz"
        if cache.is_file():
            LOGGER.info("Reusing %s", cache)
            image_level[roi] = _load_image_level(cache)
            widths[roi] = int(np.load(subject_dir / "rois" / roi / "train_X.npy", mmap_mode="r").shape[1])
            continue
        LOGGER.info("Fitting full %s for residual predictions", roi)
        arrays = load_roi(subject_dir, roi)
        widths[roi] = int(arrays["train_X"].shape[1])
        bundle = {
            "z_train": embeddings_for_ids(clip_ids, embeddings, arrays["train_ids"]),
            "z_val": embeddings_for_ids(clip_ids, embeddings, arrays["val_ids"]),
            "z_test": embeddings_for_ids(clip_ids, embeddings, arrays["test_ids"]),
        }
        image_level[roi] = _fit_image_level(bundle, arrays, None, lambdas, device)
        _save_image_level(cache, image_level[roi])
        del arrays, bundle

    true_gallery = embeddings_for_ids(clip_ids, embeddings, gallery_ids)
    ceiling_caption = caption_scores(true_gallery[caption_keep], captions)
    ceiling_category = _category_block(true_gallery[category_keep], category_labels, prompts, threshold, tau)

    full = {}
    cosine = {}
    hits = {}
    f1s = {}
    for roi in rois:
        metrics_path = prediction_root / roi / "metrics.json"
        identity_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        pred = galleries[roi]["gallery_pred"]
        caption = caption_scores(pred[caption_keep], captions)
        category = _category_block(pred[category_keep], category_labels, prompts, threshold, tau)
        shuffled = pred[category_keep][np.random.default_rng(0).permutation(int(category_keep.sum()))]
        shuffled_category = _category_block(shuffled, category_labels, prompts, threshold, tau)
        record = _point_record(
            caption,
            category,
            float(identity_payload["scores"]["gallery300"]["acc@1"]),
            int(identity_payload["n_voxels"]),
        )
        record["roi"] = roi
        record["caption_acc@1_interval"] = bootstrap_ci(caption["hit_at_1"], n_boot=n_boot, seed=0)
        finite_f1 = category["f1_each"][np.isfinite(category["f1_each"])]
        record["category_f1_interval"] = bootstrap_ci(finite_f1, n_boot=n_boot, seed=0)
        record["shuffled_category_f1"] = shuffled_category["f1"]
        record["shuffled_category_ap"] = shuffled_category["ap"]
        full[roi] = record
        cosine_row = np.full(gallery_ids.size, np.nan, dtype=np.float64)
        cosine_row[caption_keep] = caption["cosine_each"]
        cosine[roi] = cosine_row
        hits[roi] = caption["hit_at_1"]
        f1s[roi] = category["f1_each"][np.isfinite(category["f1_each"])]

    matched_cfg = experiment.get("voxel_match", {"n_repeats": 20, "seed": 0})
    n_repeats = int(matched_cfg.get("n_repeats", 20))
    draws = match_voxel_count(widths, n_repeats=n_repeats, base_seed=int(matched_cfg.get("seed", 0)))
    matched_draws: dict[str, list[dict]] = {}
    matched0 = {}
    for roi in rois:
        progress_path = output / roi / "matched_draws.json"
        cache = output / "matched0" / roi / "image_predictions.npz"
        if progress_path.is_file():
            stored = json.loads(progress_path.read_text(encoding="utf-8"))
            matched_draws[roi] = stored["draws"]
            LOGGER.info("Reusing %s matched draws for %s", len(stored["draws"]), roi)
        else:
            matched_draws[roi] = []
        if cache.is_file():
            matched0[roi] = _load_image_level(cache)
        completed = matched_draws[roi]
        needs_fit = len(completed) < n_repeats or roi not in matched0
        arrays = None
        bundle = None
        if needs_fit:
            arrays = load_roi(subject_dir, roi)
            bundle = {
                "z_train": embeddings_for_ids(clip_ids, embeddings, arrays["train_ids"]),
                "z_val": embeddings_for_ids(clip_ids, embeddings, arrays["val_ids"]),
                "z_test": embeddings_for_ids(clip_ids, embeddings, arrays["test_ids"]),
            }
        for repeat, columns in enumerate(draws[roi]):
            restore_draw0 = repeat == 0 and roi not in matched0
            if repeat < len(completed) and not restore_draw0:
                continue
            LOGGER.info("Matched %s draw %s / %s", roi, repeat + 1, n_repeats)
            fitted = _fit_image_level(bundle, arrays, columns, lambdas, device)
            gallery_pred = fitted["test_pred"][lookup_rows(fitted["test_ids"], gallery_ids)]
            if repeat == 0:
                matched0[roi] = fitted
                _save_image_level(cache, fitted)
            if repeat < len(completed):
                continue
            caption = caption_scores(gallery_pred[caption_keep], captions)
            category = _category_block(gallery_pred[category_keep], category_labels, prompts, threshold, tau)
            matched_draws[roi].append(
                {
                    "repeat": repeat,
                    "lambda": fitted["model_lambda"],
                    "caption_acc@1": caption["acc@1"],
                    "caption_acc@5": caption["acc@5"],
                    "caption_cosine": caption["cosine_mean"],
                    "category_f1": category["f1"],
                    "category_ap": category["ap"],
                }
            )
            dump_json(progress_path, {"draws": matched_draws[roi]})
        del arrays, bundle
        if roi not in matched0:
            raise RuntimeError(f"matched draw 0 for {roi} was not saved")

    def _summarize(draws_for_roi: list[dict], key: str) -> dict:
        values = np.asarray([item[key] for item in draws_for_roi], dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "lo": float(np.quantile(values, 0.025)),
            "hi": float(np.quantile(values, 0.975)),
            "n": int(values.size),
        }

    matched = {}
    for roi in rois:
        record = {"roi": roi, "n_voxels": int(min(widths.values())), "n_repeats": len(matched_draws[roi])}
        for key in ("caption_acc@1", "caption_acc@5", "caption_cosine", "category_f1", "category_ap"):
            interval = _summarize(matched_draws[roi], key)
            record[key] = interval["mean"]
            record[f"{key}_interval"] = interval
        matched[roi] = record

    contrasts = []
    for roi_a, roi_b in PAIRS:
        caption_diff = paired_difference_ci(hits[roi_a], hits[roi_b], n_boot=n_boot, seed=0)
        category_diff = paired_difference_ci(f1s[roi_a], f1s[roi_b], n_boot=n_boot, seed=0)
        contrasts.append(
            {
                "roi_a": roi_a,
                "roi_b": roi_b,
                "caption_difference": caption_diff,
                "category_difference": category_diff,
                "caption_full_excludes_zero": caption_diff["excludes_zero"],
                "category_full_excludes_zero": category_diff["excludes_zero"],
                "caption_matched_separated": intervals_separated(
                    matched[roi_a]["caption_acc@1_interval"], matched[roi_b]["caption_acc@1_interval"]
                ),
                "category_matched_separated": intervals_separated(
                    matched[roi_a]["category_f1_interval"], matched[roi_b]["category_f1_interval"]
                ),
            }
        )

    kept_cosine = {roi: cosine[roi][caption_keep] for roi in rois}
    content_pairs = {}
    for roi_a, roi_b in PAIRS:
        content_pairs[f"{roi_a}_vs_{roi_b}"] = content_comparison(kept_cosine[roi_a], kept_cosine[roi_b], roi_a, roi_b)
    content = {"early_vs_ventral": content_pairs["early_v1v3_vs_ventral"], "pairs": content_pairs}

    residuals = [
        _residual_direction(
            image_level["early_v1v3"], image_level["ventral"], gallery_ids, captions, caption_keep, lambdas, device, n_boot, "early_v1v3", "ventral"
        ),
        _residual_direction(
            image_level["ventral"], image_level["early_v1v3"], gallery_ids, captions, caption_keep, lambdas, device, n_boot, "ventral", "early_v1v3"
        ),
    ]
    matched_residuals = [
        _residual_direction(
            matched0["early_v1v3"], matched0["ventral"], gallery_ids, captions, caption_keep, lambdas, device, n_boot, "early_v1v3", "ventral"
        ),
        _residual_direction(
            matched0["ventral"], matched0["early_v1v3"], gallery_ids, captions, caption_keep, lambdas, device, n_boot, "ventral", "early_v1v3"
        ),
    ]
    matched_cosine = {}
    for roi in ("early_v1v3", "ventral"):
        pred = matched0[roi]["test_pred"][lookup_rows(matched0[roi]["test_ids"], gallery_ids)]
        matched_cosine[roi] = caption_scores(pred[caption_keep], captions)["cosine_each"]
    matched_content = content_comparison(matched_cosine["early_v1v3"], matched_cosine["ventral"], "early_v1v3", "ventral")

    super_rows = lookup_rows(semantics["ids"], gallery_ids)
    super_names = semantics["supercategories"]
    super_cosine = []
    super_show = []
    super_n = []
    for index, name in enumerate(super_names):
        mask = np.logical_and(semantics["super_hot"][super_rows][:, index], caption_keep)
        count = int(mask.sum())
        super_n.append(count)
        values = []
        flags = []
        for roi in rois:
            if count >= 20:
                values.append(float(np.nanmean(cosine[roi][mask])))
                flags.append(True)
            else:
                values.append(float("nan"))
                flags.append(False)
        super_cosine.append(values)
        super_show.append(flags)
        LOGGER.info("Supercategory %s n=%s", name, count)

    summary = {
        "experiment": "exp5",
        "subject": subject_dir.name,
        "threshold": threshold,
        "tau": tau,
        "gallery_n": int(gallery_ids.size),
        "caption_n": int(caption_keep.sum()),
        "category_n": int(category_keep.sum()),
        "ceiling": {"caption": {key: ceiling_caption[key] for key in ("acc@1", "acc@5", "cosine_mean", "n", "chance_at_1")}, "category_f1": ceiling_category["f1"], "category_ap": ceiling_category["ap"]},
        "full": full,
        "matched": matched,
        "contrasts": contrasts,
        "content": content,
        "residual": residuals,
        "matched0_content": matched_content,
        "matched0_residual": matched_residuals,
        "supercategory": {"names": super_names, "n": super_n, "cosine": super_cosine, "show": super_show, "rois": list(rois)},
        "reading": _reading(contrasts, content, residuals),
    }
    dump_json(output / "semantic_summary.json", summary)
    per_image = output / "per_image.npz"
    np.savez_compressed(per_image, gallery_ids=gallery_ids, caption_keep=caption_keep, **{f"cosine_{roi}": cosine[roi] for roi in rois})
    save_exp5_figures(
        {"full": full, "matched": matched},
        {roi: cosine[roi][caption_keep] for roi in ("early_v1v3", "ventral")},
        {"names": super_names, "n": super_n, "cosine": super_cosine, "show": super_show},
        output / "figures",
    )
    LOGGER.info("%s", summary["reading"])
    return summary
