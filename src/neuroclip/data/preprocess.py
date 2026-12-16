"""Session z-scoring, repeat averaging, and image-row selection."""

from __future__ import annotations

import numpy as np

_ZERO_VAR = 1e-8


def session_zscore(values: np.ndarray, eps: float = _ZERO_VAR) -> np.ndarray:
    """Z-score each voxel across the trials of one session.

    Near-zero-variance voxels are set to 0. Statistics use only this
    session's marginals, never image identity.
    """
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected (trials, voxels), got {array.shape}")
    mean = array.mean(axis=0, dtype=np.float64)
    centered = array.astype(np.float64, copy=False) - mean
    variance = (centered * centered).mean(axis=0)
    scale = np.sqrt(variance)
    out = np.zeros_like(array, dtype=np.float32)
    keep = scale >= eps
    out[:, keep] = (centered[:, keep] / scale[keep]).astype(np.float32, copy=False)
    return out


def average_by_image(responses: np.ndarray, image_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool repeats of each image. Rows are sorted by image id."""
    values = np.asarray(responses)
    ids = np.asarray(image_ids, dtype=np.int64).reshape(-1)
    if values.shape[0] != ids.shape[0]:
        raise ValueError("responses and image_ids must have the same length")
    order = np.unique(ids)
    averaged = np.stack([values[ids == image_id].mean(axis=0) for image_id in order], axis=0)
    return averaged.astype(values.dtype, copy=False), order


def rows_for_images(
    responses: np.ndarray,
    image_ids: np.ndarray,
    keep_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep every trial whose image id is in ``keep_ids``, in original order."""
    values = np.asarray(responses)
    ids = np.asarray(image_ids, dtype=np.int64).reshape(-1)
    keep = set(np.asarray(keep_ids, dtype=np.int64).reshape(-1).tolist())
    mask = np.fromiter((int(image_id) in keep for image_id in ids.tolist()), dtype=bool, count=ids.size)
    return values[mask], ids[mask]
