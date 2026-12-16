"""Score accuracy and semantic relevance of the frozen reconstructions."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.data.nsd import stimuli_path  # noqa: E402
from neuroclip.eval.stats import bootstrap_ci  # noqa: E402
from neuroclip.experiments.common import load_configs, processed_subject_dir  # noqa: E402
from neuroclip.features.clip_extract import encode_clip_pils  # noqa: E402
from neuroclip.recon.generate import FULL_ROIS, MATCHED_ROIS, load_id_list  # noqa: E402
from neuroclip.recon.metrics import (  # noqa: E402
    ACCURACY_METRICS,
    PAIRS,
    RELEVANCE_METRICS,
    bootstrap_twoway,
    bootstrap_twoway_difference,
    clear_difference,
    dissociation_reading,
    higher_roi,
    per_image_interval,
    pixcorr,
    ssim_score,
)
from neuroclip.recon.plots import ROI_LABELS, save_metric_figure, save_panel  # noqa: E402
from neuroclip.semantics.coco import load_semantic_bundle, lookup_rows  # noqa: E402
from neuroclip.semantics.metrics import class_probabilities, finite_mean, paired_difference_ci, per_image_f1, two_way_identification  # noqa: E402
from neuroclip.utils.io import dump_json, resolve_path  # noqa: E402

LOGGER = logging.getLogger(__name__)
FULL_CONDITIONS = list(FULL_ROIS) + ["true_clip", "shuffled", "mean"]
MATCHED_CONDITIONS = [f"matched0_{roi}" for roi in MATCHED_ROIS]


def _rgb(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
    return array / 255.0


def _load_originals(stimuli: Path, recon_ids: np.ndarray, destination: Path) -> np.ndarray:
    import h5py

    destination.mkdir(parents=True, exist_ok=True)
    images = np.empty((recon_ids.size, 256, 256, 3), dtype=np.float32)
    with h5py.File(stimuli, "r") as handle:
        brick = handle["imgBrick"]
        for row, nsd_id in enumerate(int(value) for value in recon_ids.tolist()):
            path = destination / f"{nsd_id}.png"
            if path.is_file():
                images[row] = _rgb(Image.open(path))
                continue
            image = Image.fromarray(np.asarray(brick[nsd_id])).convert("RGB")
            image = image.resize((256, 256), Image.BILINEAR)
            image.save(path)
            images[row] = _rgb(image)
    return images


def _load_condition(image_root: Path, name: str, recon_ids: np.ndarray) -> np.ndarray:
    images = np.empty((recon_ids.size, 256, 256, 3), dtype=np.float32)
    missing = []
    for row, nsd_id in enumerate(int(value) for value in recon_ids.tolist()):
        path = image_root / name / f"{nsd_id}.png"
        if not path.is_file():
            missing.append(str(path))
            continue
        images[row] = _rgb(Image.open(path))
    if missing:
        sample = ", ".join(missing[:3])
        raise FileNotFoundError(f"{name} is missing {len(missing)} images, e.g. {sample}")
    return images


def _alexnet_gaps(images: np.ndarray, device: str) -> dict[str, np.ndarray]:
    import torch
    from torchvision.models import AlexNet_Weights, alexnet

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).to(device).eval()
    captured: dict[str, list[np.ndarray]] = {"alexnet2": [], "alexnet5": []}

    def hook(name):
        def _hook(_module, _inputs, output):
            captured[name].append(output.mean(dim=(2, 3)).detach().float().cpu().numpy())

        return _hook

    model.features[4].register_forward_hook(hook("alexnet2"))
    model.features[11].register_forward_hook(hook("alexnet5"))
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        for start in range(0, len(images), 16):
            chunk = torch.as_tensor(np.transpose(images[start : start + 16], (0, 3, 1, 2)), device=device)
            model.features((chunk - mean) / std)
    return {name: np.concatenate(parts, axis=0) for name, parts in captured.items()}


def _cosine_each(generated: np.ndarray, original: np.ndarray) -> np.ndarray:
    from neuroclip.features.clip_extract import l2_normalize

    return np.sum(l2_normalize(generated) * l2_normalize(original), axis=1)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate reconstructed images")
    parser.add_argument("--config", default="configs/experiments/exp6_recon.yaml")
    args = parser.parse_args()
    experiment, data_cfg = load_configs(resolve_path(args.config))
    subject_dir = processed_subject_dir(data_cfg)
    output = resolve_path(experiment["output_dir"]) / subject_dir.name
    recon_ids = load_id_list(output / "recon_ids.json")
    image_root = output / "images"
    originals = _load_originals(stimuli_path(resolve_path(data_cfg["nsd_root"])), recon_ids, image_root / "original")
    conditions = FULL_CONDITIONS + MATCHED_CONDITIONS
    stacks = {name: _load_condition(image_root, name, recon_ids) for name in conditions}
    LOGGER.info("Low-level metrics on %s images x %s conditions", recon_ids.size, len(conditions))
    per_image = {name: {} for name in conditions}
    for name, stack in stacks.items():
        per_image[name]["pixcorr"] = np.asarray([pixcorr(stack[row], originals[row]) for row in range(len(stack))])
        per_image[name]["ssim"] = np.asarray([ssim_score(stack[row], originals[row]) for row in range(len(stack))])

    device = experiment.get("device", "cpu")
    LOGGER.info("AlexNet features")
    original_gaps = _alexnet_gaps(originals, device)
    for name, stack in stacks.items():
        gaps = _alexnet_gaps(stack, device)
        for key in ("alexnet2", "alexnet5"):
            per_image[name][key] = np.asarray(
                [_row_pearson(gaps[key][row], original_gaps[key][row]) for row in range(len(stack))]
            )

    LOGGER.info("CLIP re-encoding")
    clip_cfg = data_cfg.get("clip", {})
    model_name = clip_cfg.get("model_name", "openai/clip-vit-large-patch14")

    def as_pils(stack: np.ndarray):
        return [Image.fromarray((np.clip(row, 0, 1) * 255).round().astype(np.uint8)) for row in stack]

    original_clip = encode_clip_pils(as_pils(originals), model_name=model_name, device=device)
    clip_rows = {}
    for name, stack in stacks.items():
        clip_rows[name] = encode_clip_pils(as_pils(stack), model_name=model_name, device=device)
        per_image[name]["clip_cosine"] = _cosine_each(clip_rows[name], original_clip)
        per_image[name]["clip_twoway"] = two_way_identification(clip_rows[name], original_clip)

    semantics = load_semantic_bundle(subject_dir / "semantics")
    label_rows = lookup_rows(semantics["ids"], recon_ids)
    labels = semantics["multi_hot"][label_rows]
    keep = np.logical_and(semantics["has_instance"][label_rows], labels.sum(axis=1) > 0)
    threshold = semantics["threshold"]
    prompts = semantics["prompt_embeddings"]
    for name in conditions:
        probs = class_probabilities(clip_rows[name], prompts, tau=float(experiment.get("tau", 0.01)))
        f1 = per_image_f1(probs, labels, threshold)
        f1[~keep] = np.nan
        per_image[name]["category_f1"] = f1

    n_boot = int(experiment.get("statistics", {}).get("n_boot", 1000))
    records = {}
    intervals = {}
    for name in conditions:
        record = {}
        interval = {}
        for key in ("pixcorr", "ssim", "alexnet2", "alexnet5", "clip_cosine", "category_f1"):
            record[key] = finite_mean(per_image[name][key])
            interval[key] = per_image_interval(per_image[name][key], n_boot=n_boot, seed=0)
        record["clip_twoway"] = float(per_image[name]["clip_twoway"])
        interval["clip_twoway"] = bootstrap_twoway(clip_rows[name], original_clip, n_boot=n_boot, seed=0)
        record["category_n"] = int(np.isfinite(per_image[name]["category_f1"]).sum())
        records[name] = record
        intervals[name] = interval

    contrasts = []
    metric_names = ("pixcorr", "ssim", "alexnet2", "alexnet5", "clip_cosine", "clip_twoway", "category_f1")
    for roi_a, roi_b in PAIRS:
        metric_rows = []
        for metric in metric_names:
            point_a = records[roi_a][metric]
            point_b = records[roi_b][metric]
            if metric == "clip_twoway":
                diff = bootstrap_twoway_difference(clip_rows[roi_a], clip_rows[roi_b], original_clip, n_boot, seed=0)
            elif metric == "category_f1":
                mask = np.logical_and(np.isfinite(per_image[roi_a][metric]), np.isfinite(per_image[roi_b][metric]))
                diff = paired_difference_ci(per_image[roi_a][metric][mask], per_image[roi_b][metric][mask], n_boot, seed=0)
            else:
                diff = paired_difference_ci(per_image[roi_a][metric], per_image[roi_b][metric], n_boot, seed=0)
            diff["mean"] = float(point_a - point_b)
            matched_name_a = f"matched0_{roi_a}"
            matched_name_b = f"matched0_{roi_b}"
            matched_diff = float(records[matched_name_a][metric] - records[matched_name_b][metric])
            better = roi_a if point_a >= point_b else roi_b
            worse = roi_b if better == roi_a else roi_a
            decision = clear_difference(
                diff,
                matched_diff,
                intervals[worse][metric],
                records["shuffled"][metric],
                records["true_clip"][metric],
                records[better][metric],
            )
            metric_rows.append(
                {
                    "metric": metric,
                    "difference": diff,
                    "matched_difference": matched_diff,
                    "better": better,
                    "worse": worse,
                    "higher": higher_roi(diff["mean"], roi_a, roi_b, decision["clear"]),
                    **decision,
                }
            )
        contrasts.append({"roi_a": roi_a, "roi_b": roi_b, "metrics": metric_rows})

    reading = dissociation_reading(contrasts)
    generator_ok = bool(records["true_clip"]["clip_twoway"] >= 0.60)
    if not generator_ok:
        reading["text"] = "真实 CLIP 条件的双向鉴别接近 chance，先检查生成链路，不解释脑区。" + reading["text"]
    payload = {
        "experiment": "exp6",
        "subject": subject_dir.name,
        "n_recon": int(recon_ids.size),
        "generator_ok": generator_ok,
        "conditions": records,
        "intervals": intervals,
        "contrasts": contrasts,
        "dissociation": reading,
        "sampling": json.loads((output / "sampling.json").read_text(encoding="utf-8")) if (output / "sampling.json").is_file() else None,
    }
    dump_json(output / "recon_metrics.json", payload)
    figure_dir = output / "figures"
    save_metric_figure(
        figure_dir / "accuracy.png",
        list(FULL_ROIS),
        records,
        [(key, key) for key in ACCURACY_METRICS],
        {"true_clip": records["true_clip"], "shuffled": records["shuffled"]},
    )
    save_metric_figure(
        figure_dir / "relevance.png",
        list(FULL_ROIS),
        records,
        [(key, key) for key in ("clip_twoway", "category_f1")],
        {"true_clip": records["true_clip"], "shuffled": records["shuffled"]},
    )
    panel = json.loads((output / "panel_ids.json").read_text(encoding="utf-8"))
    columns = ["原图", *[ROI_LABELS[roi] for roi in FULL_ROIS], "真实 CLIP"]
    panel_rows = []
    for nsd_id in panel["ids"]:
        paths = [image_root / "original" / f"{nsd_id}.png"]
        paths.extend(image_root / roi / f"{nsd_id}.png" for roi in FULL_ROIS)
        paths.append(image_root / "true_clip" / f"{nsd_id}.png")
        panel_rows.append((str(nsd_id), paths))
    if panel_rows:
        save_panel(figure_dir / "panel.png", columns, panel_rows)
    null_ids = sorted(int(value) for value in recon_ids.tolist())[:4]
    null_rows = []
    for nsd_id in null_ids:
        null_rows.append(
            (
                str(nsd_id),
                [
                    image_root / "original" / f"{nsd_id}.png",
                    image_root / "shuffled" / f"{nsd_id}.png",
                    image_root / "mean" / f"{nsd_id}.png",
                ],
            )
        )
    save_panel(figure_dir / "null_examples.png", ["原图", "打乱", "平均向量"], null_rows)
    LOGGER.info("%s", reading["text"])


def _row_pearson(left: np.ndarray, right: np.ndarray) -> float:
    from neuroclip.semantics.metrics import pearson

    return pearson(left, right)


if __name__ == "__main__":
    main()
