"""Draw the locked image set and sample one frozen generator for every condition."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.experiments.common import load_clip, load_configs, load_split, processed_subject_dir  # noqa: E402
from neuroclip.features.clip_extract import embeddings_for_ids  # noqa: E402
import h5py
from PIL import Image

from neuroclip.data.nsd import stimuli_path  # noqa: E402
from neuroclip.recon.generate import (  # noqa: E402
    FULL_ROIS,
    MATCHED_ROIS,
    draw_recon_ids,
    dump_id_list,
    generate_conditions,
    identity_hits,
    load_id_list,
    scale_to_train_norm,
    select_panel,
)
from neuroclip.semantics.coco import lookup_rows  # noqa: E402
from neuroclip.utils.io import dump_json, resolve_path  # noqa: E402

LOGGER = logging.getLogger(__name__)


def _test_vectors(path: Path, query_ids: np.ndarray) -> np.ndarray:
    archive = np.load(path)
    rows = lookup_rows(archive["test_ids"].astype(np.int64, copy=False), query_ids)
    return np.asarray(archive["test_pred"][rows], dtype=np.float32)


def _exp2_vectors(path: Path, query_ids: np.ndarray) -> np.ndarray:
    archive = np.load(path)
    rows = lookup_rows(archive["test_ids"].astype(np.int64, copy=False), query_ids)
    return np.asarray(archive["pred_test"][rows], dtype=np.float32)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Reconstruct images from decoded CLIP vectors")
    parser.add_argument("--config", default="configs/experiments/exp6_recon.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--conditions", nargs="*", default=None)
    args = parser.parse_args()
    experiment, data_cfg = load_configs(resolve_path(args.config))
    subject_dir = processed_subject_dir(data_cfg)
    output = resolve_path(experiment["output_dir"]) / subject_dir.name
    prediction_root = resolve_path(experiment.get("predictions_dir", "outputs/exp2")) / subject_dir.name
    matched_root = resolve_path(experiment.get("exp5_dir", "outputs/exp5")) / subject_dir.name / "matched0"
    split = load_split(subject_dir)
    gallery_ids = split["gallery_ids"]
    id_path = output / "recon_ids.json"
    if id_path.is_file():
        recon_ids = load_id_list(id_path)
        LOGGER.info("Reusing %s reconstruction ids", recon_ids.size)
    else:
        recon_ids = draw_recon_ids(gallery_ids, int(experiment.get("n_recon", 100)), int(experiment.get("recon_seed", 0)))
        dump_id_list(id_path, recon_ids)
    panel_path = output / "panel_ids.json"
    if not panel_path.is_file():
        hits = {roi: identity_hits(prediction_root / roi / "predictions.npz") for roi in FULL_ROIS}
        panel = select_panel(recon_ids, hits)
        dump_json(panel_path, panel)
        LOGGER.info("Panel sizes available=%s chosen=%s", panel["available"], {key: len(value) for key, value in panel["groups"].items()})

    clip_ids, embeddings = load_clip(subject_dir)
    train_embeddings = embeddings_for_ids(clip_ids, embeddings, np.unique(split["train_ids"]))
    true_clip = embeddings_for_ids(clip_ids, embeddings, recon_ids)
    conditions = {}
    scale = None
    for roi in FULL_ROIS:
        scaled, scale = scale_to_train_norm(_exp2_vectors(prediction_root / roi / "predictions.npz", recon_ids), train_embeddings)
        conditions[roi] = scaled
    for roi in MATCHED_ROIS:
        path = matched_root / roi / "image_predictions.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing matched draw 0 predictions at {path}. Run eval_semantics.py first.")
        scaled, scale = scale_to_train_norm(_test_vectors(path, recon_ids), train_embeddings)
        conditions[f"matched0_{roi}"] = scaled
    conditions["true_clip"] = true_clip.astype(np.float32)
    permutation = np.random.default_rng(0).permutation(recon_ids.size)
    conditions["shuffled"] = conditions["nsdgeneral"][permutation]
    mean_vector = train_embeddings.mean(axis=0).astype(np.float32)
    conditions["mean"] = np.repeat(mean_vector[None, :], recon_ids.size, axis=0)
    if args.conditions:
        unknown = sorted(set(args.conditions) - set(conditions))
        if unknown:
            raise KeyError(f"Unknown conditions {unknown}")
        conditions = {name: conditions[name] for name in args.conditions}
    np.savez_compressed(output / "conditions.npz", recon_ids=recon_ids, **conditions)
    reference_id = int(np.unique(split["train_ids"])[0])
    reference_embedding = embeddings_for_ids(clip_ids, embeddings, np.asarray([reference_id], dtype=np.int64))[0]
    with h5py.File(stimuli_path(resolve_path(data_cfg["nsd_root"])), "r") as handle:
        reference_image = Image.fromarray(np.asarray(handle["imgBrick"][reference_id])).convert("RGB")
    sampling = generate_conditions(
        conditions,
        recon_ids,
        output / "images",
        model_id=experiment.get("model_id", "kakaobrain/karlo-v1-alpha-image-variations"),
        device=experiment.get("device", "cpu"),
        dtype_name=experiment.get("dtype", "float16"),
        steps=int(experiment.get("decoder_num_inference_steps", 25)),
        guidance=float(experiment.get("decoder_guidance_scale", 8.0)),
        noise_level=int(experiment.get("noise_level", 0)),
        limit=args.limit,
        reference_image=reference_image,
        reference_embedding=reference_embedding,
    )
    sampling.update(
        {
            "train_clip_norm_mean": scale,
            "decoder_num_inference_steps": int(experiment.get("decoder_num_inference_steps", 25)),
            "decoder_guidance_scale": float(experiment.get("decoder_guidance_scale", 8.0)),
            "requested_noise_level": int(experiment.get("noise_level", 0)),
            "n_recon": int(recon_ids.size),
        }
    )
    dump_json(output / "sampling.json", sampling)


if __name__ == "__main__":
    main()
