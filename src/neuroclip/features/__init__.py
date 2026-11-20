"""Frozen CLIP image embeddings."""

from neuroclip.features.clip_extract import (
    embeddings_for_ids,
    extract_clip_embeddings,
    l2_normalize,
)

__all__ = ["embeddings_for_ids", "extract_clip_embeddings", "l2_normalize"]
