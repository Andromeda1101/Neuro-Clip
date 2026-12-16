"""Build COCO labels, caption embeddings, and the shared category threshold."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.experiments.common import load_clip, load_split, processed_subject_dir  # noqa: E402
from neuroclip.features.clip_extract import embeddings_for_ids, encode_clip_texts, l2_normalize  # noqa: E402
from neuroclip.semantics.coco import (  # noqa: E402
    annotation_dir,
    build_semantic_tables,
    ensure_annotations,
    save_semantic_bundle,
    stim_info_path,
)
from neuroclip.semantics.metrics import class_probabilities, select_threshold  # noqa: E402
from neuroclip.utils.io import load_yaml, resolve_path  # noqa: E402

LOGGER = logging.getLogger(__name__)


def _average_captions(tables: dict, encoded: np.ndarray) -> np.ndarray:
    embeddings = np.zeros((tables["ids"].size, encoded.shape[1] if encoded.size else 768), dtype=np.float32)
    cursor = 0
    for row, texts in enumerate(tables["captions"]):
        count = len(texts)
        if count == 0:
            continue
        block = encoded[cursor : cursor + count]
        cursor += count
        averaged = block.mean(axis=0, keepdims=True)
        embeddings[row] = l2_normalize(averaged)[0]
    if cursor != len(encoded):
        raise RuntimeError(f"caption encoder returned {len(encoded)} rows, expected {cursor}")
    return embeddings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Prepare COCO semantic labels and CLIP caption embeddings")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(resolve_path(args.config))
    subject_dir = processed_subject_dir(cfg)
    destination = subject_dir / "semantics"
    if (destination / "categories.json").is_file() and not args.overwrite:
        LOGGER.info("Semantic bundle already exists at %s", destination)
        return
    nsd_root = resolve_path(cfg["nsd_root"])
    stim_csv = stim_info_path(nsd_root)
    if not stim_csv.is_file():
        raise FileNotFoundError(f"Missing {stim_csv}")
    annotations = annotation_dir(ROOT / "data" / "external")
    ensure_annotations(annotations.parent / "annotations_trainval2017.zip", annotations)
    split = load_split(subject_dir)
    image_ids = np.unique(np.concatenate([split["train_ids"], split["val_ids"], split["test_ids"]]))
    tables = build_semantic_tables(image_ids, stim_csv, annotations)
    texts = [text for group in tables["captions"] for text in group]
    clip_cfg = cfg.get("clip", {})
    device = clip_cfg.get("device", "cpu")
    model_name = clip_cfg.get("model_name", "openai/clip-vit-large-patch14")
    encoded = encode_clip_texts(texts, model_name=model_name, batch_size=64, device=device) if texts else np.zeros((0, 768), dtype=np.float32)
    caption_embeddings = _average_captions(tables, encoded)
    prompts = [f"a photo of a {row['name']}" for row in tables["categories"]]
    prompt_embeddings = encode_clip_texts(prompts, model_name=model_name, batch_size=80, device=device)
    clip_ids, clip_embeddings = load_clip(subject_dir)
    val_embeddings = embeddings_for_ids(clip_ids, clip_embeddings, split["val_ids"])
    from neuroclip.semantics.coco import lookup_rows

    val_rows = lookup_rows(tables["ids"], split["val_ids"])
    val_labels = tables["multi_hot"][val_rows]
    probabilities = class_probabilities(val_embeddings, prompt_embeddings, tau=0.01)
    threshold = select_threshold(probabilities, val_labels)
    LOGGER.info("Category threshold %.4f on %s validation images", threshold["threshold"], threshold["n_images"])
    save_semantic_bundle(destination, tables, caption_embeddings, prompt_embeddings, threshold)


if __name__ == "__main__":
    main()
