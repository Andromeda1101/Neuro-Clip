"""Extract and cache frozen OpenAI CLIP ViT-L/14 image embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"
CLIP_DIM = 768


def l2_normalize(embeddings: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, eps)


def embeddings_for_ids(
    cache_ids: np.ndarray,
    cache_embeddings: np.ndarray,
    query_ids: np.ndarray,
) -> np.ndarray:
    """Look up cached rows. Duplicate query ids repeat the same embedding."""
    index = {int(image_id): row for row, image_id in enumerate(np.asarray(cache_ids).tolist())}
    missing = [int(image_id) for image_id in np.asarray(query_ids).tolist() if int(image_id) not in index]
    if missing:
        sample = missing[:5]
        raise KeyError(f"{len(missing)} image ids are missing from the CLIP cache, e.g. {sample}")
    rows = [index[int(image_id)] for image_id in np.asarray(query_ids).tolist()]
    return np.asarray(cache_embeddings, dtype=np.float32)[rows]


def _image_features(model, pixel_values):
    """Return 768-d CLIP image features. Transformers 5 already projects them."""
    if hasattr(model, "get_image_features"):
        output = model.get_image_features(pixel_values=pixel_values)
    else:
        output = model.vision_model(pixel_values=pixel_values)
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    pooled = getattr(output, "pooler_output", None)
    if pooled is None:
        return output
    if pooled.shape[-1] == CLIP_DIM:
        return pooled
    return model.visual_projection(pooled)


def extract_clip_embeddings(
    stimuli_hdf5: str | Path,
    image_ids: np.ndarray,
    cache_path: str | Path,
    model_name: str = CLIP_MODEL_NAME,
    batch_size: int = 32,
    device: str = "cpu",
    overwrite: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode stimuli and save L2-normalized embeddings.

    The HDF5 array must be ``imgBrick`` with shape ``(73000, H, W, 3)``.
    Ids are 0-based indices into that array. An existing cache that already
    covers ``image_ids`` is reused unless ``overwrite`` is set.
    """
    import h5py
    import torch
    from PIL import Image
    from tqdm import tqdm
    from transformers import CLIPModel, CLIPProcessor

    ids = np.unique(np.asarray(image_ids, dtype=np.int64))
    destination = Path(cache_path)
    cached_ids = np.zeros(0, dtype=np.int64)
    cached_embeddings = np.zeros((0, CLIP_DIM), dtype=np.float32)
    if destination.is_file() and not overwrite:
        cached = np.load(destination)
        cached_ids = cached["ids"].astype(np.int64, copy=False)
        cached_embeddings = l2_normalize(cached["embeddings"])
        if set(ids.tolist()).issubset(set(cached_ids.tolist())):
            return cached_ids, cached_embeddings

    have = set(cached_ids.tolist())
    missing = np.asarray([image_id for image_id in ids.tolist() if image_id not in have], dtype=np.int64)
    if missing.size:
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        processor = CLIPProcessor.from_pretrained(model_name)
        model = CLIPModel.from_pretrained(model_name).to(device)
        model.eval()
        new_embeddings = np.zeros((missing.size, CLIP_DIM), dtype=np.float32)
        with h5py.File(stimuli_hdf5, "r") as handle:
            if "imgBrick" not in handle:
                raise KeyError(f"{stimuli_hdf5} has no imgBrick dataset")
            brick = handle["imgBrick"]
            for start in tqdm(range(0, missing.size, batch_size), desc="CLIP"):
                batch_ids = missing[start : start + batch_size]
                images = [Image.fromarray(np.asarray(brick[int(image_id)])) for image_id in batch_ids]
                encoded = processor(images=images, return_tensors="pt")
                pixel_values = encoded["pixel_values"].to(device)
                with torch.no_grad():
                    features = _image_features(model, pixel_values)
                features = features.detach().float().cpu().numpy()
                if features.shape[1] != CLIP_DIM:
                    raise ValueError(
                        f"{model_name} returned dimension {features.shape[1]}, expected {CLIP_DIM}"
                    )
                new_embeddings[start : start + batch_ids.size] = features
        new_embeddings = l2_normalize(new_embeddings)
        cached_ids = np.concatenate([cached_ids, missing])
        cached_embeddings = np.concatenate([cached_embeddings, new_embeddings], axis=0)

    order = np.argsort(cached_ids)
    cached_ids = cached_ids[order]
    cached_embeddings = cached_embeddings[order]
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, ids=cached_ids, embeddings=cached_embeddings)
    return cached_ids, cached_embeddings
