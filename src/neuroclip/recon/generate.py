"""Sample the shared reconstruction set and run one frozen generator."""

from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from neuroclip.eval.retrieval import score_retrieval

LOGGER = logging.getLogger(__name__)
MODEL_ID = "kakaobrain/karlo-v1-alpha-image-variations"
FULL_ROIS = ("early_v1v3", "midventral", "ventral", "nsdgeneral")
MATCHED_ROIS = ("early_v1v3", "ventral", "nsdgeneral")


def scale_to_train_norm(predictions: np.ndarray, train_embeddings: np.ndarray) -> tuple[np.ndarray, float]:
    """Unit-direction predictions times the mean training CLIP norm."""
    norms = np.linalg.norm(np.asarray(train_embeddings, dtype=np.float32), axis=1)
    scale = float(norms.mean())
    pred = np.asarray(predictions, dtype=np.float32)
    pred_norm = np.linalg.norm(pred, axis=1, keepdims=True)
    scaled = scale * pred / np.maximum(pred_norm, 1e-8)
    return scaled.astype(np.float32), scale


def draw_recon_ids(gallery_ids: np.ndarray, n_recon: int, seed: int) -> np.ndarray:
    if n_recon > len(gallery_ids):
        raise ValueError(f"cannot draw {n_recon} ids from a gallery of {len(gallery_ids)}")
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(gallery_ids), size=n_recon, replace=False)
    return np.asarray(gallery_ids, dtype=np.int64)[picked]


def identity_hits(prediction_path: Path) -> set[int]:
    archive = np.load(prediction_path)
    subset = archive["subset_index"].astype(np.int64, copy=False)
    pred = archive["pred_test"][subset]
    target = archive["gallery_Z"][subset]
    ranks = score_retrieval(pred, target)["ranks"]
    ids = archive["gallery_ids"].astype(np.int64, copy=False)
    return {int(ids[row]) for row in range(ids.size) if int(ranks[row]) == 0}


def select_panel(recon_ids: np.ndarray, hits: dict[str, set[int]]) -> dict:
    """Lock the qualitative panel from stage-1 identity hits, before any sample is drawn."""
    all_hit = []
    high_only = []
    all_miss = []
    for nsd_id in (int(value) for value in recon_ids.tolist()):
        flags = {roi: nsd_id in hits[roi] for roi in FULL_ROIS}
        if all(flags.values()):
            all_hit.append(nsd_id)
        elif (flags["ventral"] or flags["nsdgeneral"]) and not flags["early_v1v3"]:
            high_only.append(nsd_id)
        elif not any(flags.values()):
            all_miss.append(nsd_id)

    def take(bucket: list[int]) -> list[int]:
        return sorted(bucket)[:4]

    chosen = {"all_hit": take(all_hit), "high_only": take(high_only), "all_miss": take(all_miss)}
    return {
        "ids": chosen["all_hit"] + chosen["high_only"] + chosen["all_miss"],
        "groups": chosen,
        "available": {"all_hit": len(all_hit), "high_only": len(high_only), "all_miss": len(all_miss)},
    }


def _load_pipeline(model_id: str, device: str, dtype_name: str):
    import torch
    from diffusers import UnCLIPImageVariationPipeline

    # model_index.json still names this library "unclip"; current diffusers moved it under deprecated.
    import diffusers.pipelines as pipelines
    import diffusers.pipelines.deprecated.unclip as unclip_module

    if not hasattr(pipelines, "unclip"):
        pipelines.unclip = unclip_module
    dtype = torch.float16 if dtype_name == "float16" and device == "cuda" else torch.float32
    pipe = UnCLIPImageVariationPipeline.from_pretrained(model_id, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    if device == "cuda":
        try:
            pipe.to("cuda")
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            LOGGER.info("Karlo did not fit on the GPU; switching to CPU offload")
            torch.cuda.empty_cache()
            pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


def match_generator_scale(pipe, reference_image: Image.Image, reference_embedding: np.ndarray) -> dict:
    """Put condition vectors on the scale Karlo's own CLIP encoder emits.

    The stage-1 cache is L2-normalized. Karlo was trained on that encoder's raw
    ``image_embeds``. One training image fixes a single shared multiplier.
    """
    import torch

    device = pipe._execution_device
    dtype = next(pipe.image_encoder.parameters()).dtype
    pixels = pipe.feature_extractor(images=reference_image, return_tensors="pt").pixel_values
    pixels = pixels.to(device=device, dtype=dtype)
    with torch.no_grad():
        embeds = pipe.image_encoder(pixels).image_embeds[0].float()
    reference = torch.as_tensor(reference_embedding, dtype=torch.float32, device=embeds.device)
    cosine = float(torch.nn.functional.cosine_similarity(embeds, reference, dim=0))
    scale = float(embeds.norm() / reference.norm().clamp_min(1e-8))
    if cosine < 0.95:
        raise RuntimeError(
            f"Karlo image encoder does not match the cached CLIP space (cosine {cosine:.3f}). "
            "Refusing to generate from a different embedding space."
        )
    return {"encoder_cosine": cosine, "encoder_norm_scale": scale}


def _call_with_embedding(pipe, embedding: np.ndarray, seed: int, steps: int, guidance: float, noise_level: int):
    import torch

    device = pipe._execution_device
    dtype = next(pipe.text_proj.parameters()).dtype
    vector = torch.as_tensor(np.asarray(embedding, dtype=np.float32), dtype=dtype, device=device).reshape(1, -1)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    signature = inspect.signature(pipe.__call__)
    arguments = {
        "decoder_num_inference_steps": int(steps),
        "decoder_guidance_scale": float(guidance),
        "generator": generator,
    }
    if "image_embeddings" in signature.parameters:
        arguments["image_embeddings"] = vector
    else:
        raise TypeError(
            "UnCLIPImageVariationPipeline.__call__ has no image_embeddings argument; "
            f"parameters={list(signature.parameters)}"
        )
    if "noise_level" in signature.parameters:
        arguments["noise_level"] = int(noise_level)
    output = pipe(**arguments)
    image = output.images[0]
    if image.size != (256, 256):
        image = image.resize((256, 256), Image.BILINEAR)
    return image.convert("RGB")


def generate_conditions(
    conditions: dict[str, np.ndarray],
    recon_ids: np.ndarray,
    image_root: Path,
    model_id: str,
    device: str,
    dtype_name: str,
    steps: int,
    guidance: float,
    noise_level: int,
    limit: int | None = None,
    reference_image: Image.Image | None = None,
    reference_embedding: np.ndarray | None = None,
) -> dict:
    """Write one PNG per condition and image. Existing files are left in place."""
    ids = [int(value) for value in recon_ids.tolist()]
    if limit is not None:
        ids = ids[: int(limit)]
    pending = []
    for name, vectors in conditions.items():
        if len(vectors) != len(recon_ids):
            raise ValueError(f"{name} has {len(vectors)} vectors for {len(recon_ids)} ids")
        for row, nsd_id in enumerate(int(value) for value in recon_ids.tolist()):
            if nsd_id not in ids:
                continue
            destination = image_root / name / f"{nsd_id}.png"
            if not destination.is_file():
                pending.append((name, row, nsd_id, destination))
    LOGGER.info("%s images still to sample", len(pending))
    if not pending:
        return {"model_id": model_id, "sampled": 0, "noise_level_applied": False}
    pipe = _load_pipeline(model_id, device, dtype_name)
    alignment = {"encoder_cosine": None, "encoder_norm_scale": 1.0}
    if reference_image is not None and reference_embedding is not None:
        alignment = match_generator_scale(pipe, reference_image, reference_embedding)
        LOGGER.info(
            "Karlo encoder cosine %.4f, shared norm scale %.4f",
            alignment["encoder_cosine"],
            alignment["encoder_norm_scale"],
        )
        for name in conditions:
            conditions[name] = np.asarray(conditions[name], dtype=np.float32) * alignment["encoder_norm_scale"]
    applied_noise = "noise_level" in inspect.signature(pipe.__call__).parameters
    for index, (name, row, nsd_id, destination) in enumerate(pending, start=1):
        destination.parent.mkdir(parents=True, exist_ok=True)
        image = _call_with_embedding(
            pipe,
            conditions[name][row],
            seed=1000 + nsd_id,
            steps=steps,
            guidance=guidance,
            noise_level=noise_level,
        )
        image.save(destination)
        if index % 10 == 0 or index == len(pending):
            LOGGER.info("Sampled %s / %s (%s %s)", index, len(pending), name, nsd_id)
    return {
        "model_id": model_id,
        "sampled": len(pending),
        "noise_level_applied": applied_noise,
        "noise_level": int(noise_level) if applied_noise else None,
        **alignment,
    }


def dump_id_list(path: Path, ids: np.ndarray | list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [int(value) for value in np.asarray(ids).tolist()]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_id_list(path: Path) -> np.ndarray:
    return np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype=np.int64)
