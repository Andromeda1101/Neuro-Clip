"""Image-identity splits with no train/val/test leakage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

REFERENCE_TRAIN_IMAGES = 8640
REFERENCE_VAL_IMAGES = 300
REFERENCE_TEST_IMAGES = 1000
N_SHARED = 1000


class LeakageError(ValueError):
    """Train, validation, and test image identities are not disjoint."""


@dataclass(frozen=True)
class ImageSplit:
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray


def _as_int64_1d(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.int64).reshape(-1)


def _round_half_up(value: float) -> int:
    return int(np.floor(value + 0.5))


def assert_no_leakage(split: ImageSplit) -> None:
    train = set(_as_int64_1d(split.train_ids).tolist())
    val = set(_as_int64_1d(split.val_ids).tolist())
    test = set(_as_int64_1d(split.test_ids).tolist())
    if train & val or train & test or val & test:
        raise LeakageError("train, val, and test image ids must be pairwise disjoint")


def assert_trials_follow_split(trial_ids: np.ndarray, split: ImageSplit) -> None:
    """Every split image appears in the trial stream; no trial sits in two splits."""
    assert_no_leakage(split)
    ids = _as_int64_1d(trial_ids)
    named = {
        "train": set(_as_int64_1d(split.train_ids).tolist()),
        "val": set(_as_int64_1d(split.val_ids).tolist()),
        "test": set(_as_int64_1d(split.test_ids).tolist()),
    }
    present = set(ids.tolist())
    for name, members in named.items():
        missing = members - present
        if missing:
            sample = sorted(missing)[:5]
            raise LeakageError(f"{name} image ids never appear in the trial stream, e.g. {sample}")
    union = named["train"] | named["val"] | named["test"]
    for image_id in present:
        hits = [name for name, members in named.items() if image_id in members]
        if len(hits) > 1:
            raise LeakageError(f"image {image_id} belongs to {hits}")
        if not hits and image_id in union:
            raise LeakageError(f"image {image_id} is in the split but unclassified")


def trial_indices_for_images(trial_ids: np.ndarray, image_ids: np.ndarray) -> np.ndarray:
    wanted = set(_as_int64_1d(image_ids).tolist())
    ids = _as_int64_1d(trial_ids)
    return np.fromiter(
        (index for index, image_id in enumerate(ids.tolist()) if int(image_id) in wanted),
        dtype=np.int64,
    )


def choose_gallery(test_ids: np.ndarray, size: int, seed: int) -> np.ndarray:
    ids = np.unique(_as_int64_1d(test_ids))
    if size <= 0:
        raise ValueError(f"gallery size must be positive, got {size}")
    if ids.size <= size:
        return ids
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(ids, size=int(size), replace=False)
    return np.sort(chosen.astype(np.int64, copy=False))


def subsample_train_images(train_ids: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Sample image identities, not trials. 100% returns the full unique set."""
    ids = np.unique(_as_int64_1d(train_ids))
    if fraction <= 0 or fraction > 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1 or ids.size == 0:
        return ids
    n_keep = max(1, _round_half_up(ids.size * float(fraction)))
    n_keep = min(n_keep, ids.size)
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(ids, size=n_keep, replace=False)
    return np.sort(chosen.astype(np.int64, copy=False))


def build_split_from_design(
    subjectim: np.ndarray,
    masterordering: np.ndarray,
    subject: int,
    n_sessions: int,
    n_val: int,
    seed: int,
    min_test_repeats: int = 3,
    trials_per_session: int = 750,
) -> tuple[ImageSplit, np.ndarray, dict]:
    """Map 1-based NSD design fields to a 0-based image-identity split."""
    images = np.asarray(subjectim, dtype=np.int64)
    if images.ndim != 2 or images.shape[0] < subject:
        raise ValueError(f"subjectim must be (subjects, images), got {images.shape}")
    row = int(subject) - 1
    if row < 0:
        raise ValueError(f"subject is 1-based, got {subject}")
    n_trials = int(n_sessions) * int(trials_per_session)
    ordering = _as_int64_1d(masterordering)
    if ordering.size < n_trials:
        raise ValueError(f"masterordering has {ordering.size} trials, need {n_trials}")
    ordering = ordering[:n_trials]
    nsd_ids = images[row, ordering - 1] - 1
    shared = images[row, :N_SHARED] - 1
    unique = images[row, N_SHARED:] - 1
    overlap = set(shared.tolist()) & set(unique.tolist())
    if overlap:
        sample = sorted(overlap)[:5]
        raise LeakageError(f"shared and unique subjectim entries overlap, e.g. {sample}")

    shared_set = set(shared.tolist())
    counts = Counter(nsd_ids.tolist())
    test_ids = np.asarray(
        [int(image_id) for image_id in shared.tolist() if counts.get(int(image_id), 0) >= min_test_repeats],
        dtype=np.int64,
    )
    excluded = np.asarray(
        [
            int(image_id)
            for image_id in shared.tolist()
            if 0 < counts.get(int(image_id), 0) < min_test_repeats
        ],
        dtype=np.int64,
    )
    nonshared = np.asarray(
        sorted(image_id for image_id, count in counts.items() if image_id not in shared_set and count > 0),
        dtype=np.int64,
    )
    if int(n_val) > nonshared.size:
        raise ValueError(f"need {n_val} validation images, only {nonshared.size} non-shared seen")
    rng = np.random.default_rng(int(seed))
    val_ids = np.sort(rng.choice(nonshared, size=int(n_val), replace=False).astype(np.int64, copy=False))
    val_set = set(val_ids.tolist())
    train_ids = np.asarray([int(image_id) for image_id in nonshared.tolist() if image_id not in val_set], dtype=np.int64)
    split = ImageSplit(train_ids=train_ids, val_ids=val_ids, test_ids=test_ids)
    assert_no_leakage(split)
    assert_trials_follow_split(nsd_ids, split)
    report = {
        "n_train_images": int(train_ids.size),
        "n_val_images": int(val_ids.size),
        "n_test_images": int(test_ids.size),
        "n_excluded_shared": int(excluded.size),
        "excluded_shared_ids": excluded,
        "delta_train_images": int(train_ids.size) - REFERENCE_TRAIN_IMAGES,
        "delta_val_images": int(val_ids.size) - REFERENCE_VAL_IMAGES,
        "delta_test_images": int(test_ids.size) - REFERENCE_TEST_IMAGES,
        "n_trials": int(nsd_ids.size),
        "n_sessions": int(n_sessions),
    }
    return split, nsd_ids, report
