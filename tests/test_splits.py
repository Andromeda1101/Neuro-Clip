"""Image-identity splits, repeat handling, and ROI masks."""

from pathlib import Path

import numpy as np
import pytest
import scipy.io

from neuroclip.data.nsd import apply_volume_mask, load_expdesign
from neuroclip.data.preprocess import average_by_image, rows_for_images, session_zscore
from neuroclip.data.rois import match_voxel_count, read_ctab, roi_mask, verify_ctab
from neuroclip.data.splits import (
    LeakageError,
    ImageSplit,
    assert_no_leakage,
    assert_trials_follow_split,
    build_split_from_design,
    choose_gallery,
    subsample_train_images,
    trial_indices_for_images,
)


def _design():
    n_unique = 40
    subjectim = np.zeros((8, 1000 + n_unique), dtype=np.int64)
    for subject in range(8):
        subjectim[subject, :1000] = np.arange(1, 1001)
        subjectim[subject, 1000:] = 1000 + subject * n_unique + np.arange(1, n_unique + 1)
    n_trials = 2 * 750
    trials = np.zeros(n_trials, dtype=np.int64)
    cursor = 0
    for image in (1, 2, 3):
        trials[cursor : cursor + 3] = image
        cursor += 3
    trials[cursor] = 4
    cursor += 1
    unique = np.arange(1001, 1041)
    trials[cursor:] = np.resize(np.repeat(unique, 3), n_trials - cursor)
    return subjectim, trials


def test_split_keeps_image_identity_together():
    subjectim, trials = _design()
    split, trial_ids, report = build_split_from_design(
        subjectim,
        trials,
        subject=1,
        n_sessions=2,
        n_val=5,
        seed=0,
        min_test_repeats=3,
    )
    assert_no_leakage(split)
    assert_trials_follow_split(trial_ids, split)
    assert set(split.test_ids.tolist()) == {0, 1, 2}
    assert 3 not in set(split.train_ids.tolist()) | set(split.val_ids.tolist())
    assert report["n_train_images"] == 35
    assert report["n_val_images"] == 5
    assert report["n_excluded_shared"] == 1
    groups = {
        "train": trial_indices_for_images(trial_ids, split.train_ids),
        "val": trial_indices_for_images(trial_ids, split.val_ids),
        "test": trial_indices_for_images(trial_ids, split.test_ids),
    }
    assert set(groups["train"]) & set(groups["val"]) == set()
    assert set(groups["train"]) & set(groups["test"]) == set()
    named = {"train": split.train_ids, "val": split.val_ids, "test": split.test_ids}
    for name, image_ids in named.items():
        found = set(trial_ids[groups[name]].tolist())
        assert found == set(image_ids.tolist())
        for image_id in image_ids:
            assert np.sum(trial_ids == image_id) >= 1


def test_expdesign_roundtrip_preserves_split(tmp_path: Path):
    subjectim, trials = _design()
    path = tmp_path / "nsd_expdesign.mat"
    scipy.io.savemat(path, {"subjectim": subjectim, "masterordering": trials})
    loaded = load_expdesign(path)
    direct, _, _ = build_split_from_design(subjectim, trials, subject=1, n_sessions=2, n_val=5, seed=2)
    restored, _, _ = build_split_from_design(
        loaded["subjectim"],
        loaded["masterordering"],
        subject=1,
        n_sessions=2,
        n_val=5,
        seed=2,
    )
    assert np.array_equal(direct.train_ids, restored.train_ids)
    assert np.array_equal(direct.val_ids, restored.val_ids)
    assert np.array_equal(direct.test_ids, restored.test_ids)


def test_overlap_and_leakage_are_rejected():
    with pytest.raises(LeakageError):
        assert_no_leakage(ImageSplit(np.array([1, 2]), np.array([2]), np.array([3])))
    subjectim, trials = _design()
    subjectim = subjectim.copy()
    subjectim[0, 1000] = subjectim[0, 0]
    with pytest.raises(LeakageError):
        build_split_from_design(subjectim, trials, subject=1, n_sessions=2, n_val=5, seed=0)


def test_gallery_and_fraction_sampling_are_deterministic():
    test_ids = np.arange(20)
    first = choose_gallery(test_ids, size=5, seed=0)
    second = choose_gallery(test_ids, size=5, seed=0)
    assert np.array_equal(first, second)
    assert set(first.tolist()).issubset(set(test_ids.tolist()))
    train_ids = np.arange(10)
    assert subsample_train_images(train_ids, 0.25, seed=1).size == 3
    assert np.array_equal(
        subsample_train_images(train_ids, 1.0, seed=0),
        subsample_train_images(train_ids, 1.0, seed=7),
    )
    kept = subsample_train_images(train_ids, 0.5, seed=3)
    responses = np.arange(20, dtype=np.float32).reshape(10, 2)
    repeated_ids = np.repeat(train_ids, 2)
    repeated = np.repeat(responses, 2, axis=0)
    selected, selected_ids = rows_for_images(repeated, repeated_ids, kept)
    assert set(selected_ids.tolist()) == set(kept.tolist())
    assert selected.shape[0] == kept.size * 2


def test_repeat_average_and_session_zscore():
    responses = np.array([[1.0], [3.0], [10.0]], dtype=np.float32)
    averaged, order = average_by_image(responses, np.array([2, 2, 1]))
    assert order.tolist() == [1, 2]
    assert averaged[0, 0] == 10
    assert averaged[1, 0] == 2
    values = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]], dtype=np.float32)
    scaled = session_zscore(values)
    assert np.allclose(scaled[:, 0].mean(), 0.0, atol=1e-5)
    assert np.allclose(scaled[:, 1], 0.0)


def test_volume_mask_and_voxel_match():
    raw = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3)
    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[0, 0, 0] = True
    mask[1, 1, 1] = True
    extracted = apply_volume_mask(raw, mask)
    assert extracted.shape == (3, 2)
    assert np.allclose(extracted[:, 0], raw[0, 0, 0])
    volume = np.zeros((2, 2), dtype=np.int16)
    volume[0, 0] = 1
    volume[0, 1] = 6
    assert roi_mask(volume, [1, 6]).sum() == 2
    draws = match_voxel_count({"wide": 10, "narrow": 4, "mid": 8}, n_repeats=3, base_seed=0)
    assert all(len(columns) == 4 for columns in draws["wide"])
    assert all(np.array_equal(columns, np.arange(4)) for columns in draws["narrow"])


def test_ctab_verification(tmp_path: Path):
    path = tmp_path / "streams.mgz.ctab"
    path.write_text("1 early 0 0 0 0\n2 midventral 0 0 0 0\n", encoding="utf-8")
    assert read_ctab(path)[2] == "midventral"
    assert verify_ctab(path, {2: "midventral"}) == "ok"
    assert verify_ctab(tmp_path / "missing.ctab", {1: "early"}) == "missing"
    with pytest.raises(ValueError):
        verify_ctab(path, {2: "ventral"})
