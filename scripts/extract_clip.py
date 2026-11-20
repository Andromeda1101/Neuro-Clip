"""Cache frozen CLIP ViT-L/14 embeddings for the prepared image split."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.data.nsd import stimuli_path  # noqa: E402
from neuroclip.experiments.common import load_split, processed_subject_dir
from neuroclip.features.clip_extract import extract_clip_embeddings
from neuroclip.utils.io import load_yaml, resolve_path

LOGGER = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Extract frozen CLIP image embeddings")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(resolve_path(args.config))
    subject_dir = processed_subject_dir(cfg)
    split = load_split(subject_dir)
    image_ids = np.unique(
        np.concatenate([split["train_ids"], split["val_ids"], split["test_ids"]])
    )
    clip_cfg = cfg.get("clip", {})
    cache = subject_dir / "clip" / "embeddings.npz"
    ids, embeddings = extract_clip_embeddings(
        stimuli_path(resolve_path(cfg["nsd_root"])),
        image_ids,
        cache,
        model_name=clip_cfg.get("model_name", "openai/clip-vit-large-patch14"),
        batch_size=int(clip_cfg.get("batch_size", 32)),
        device=clip_cfg.get("device", "cpu"),
        overwrite=args.overwrite,
    )
    LOGGER.info("CLIP cache %s: %s images, dim %s", cache, ids.size, embeddings.shape[1])


if __name__ == "__main__":
    main()
