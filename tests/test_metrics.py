"""Retrieval metrics, chance level, bootstrap, and the decodability rule."""

import numpy as np

from neuroclip.eval.reliability import select_voxels_by_reliability, split_half_reliability
from neuroclip.eval.retrieval import score_retrieval
from neuroclip.eval.stats import (
    bootstrap_ci,
    decodability_decision,
    gallery_bootstrap,
    permutation_test,
)
from neuroclip.features.clip_extract import l2_normalize


def test_perfect_retrieval_and_chance_level():
    gallery = np.eye(10, dtype=np.float32)
    perfect = score_retrieval(gallery, gallery)
    assert perfect["acc@1"] == 1.0
    assert perfect["acc@5"] == 1.0
    assert perfect["acc@10"] == 1.0
    assert perfect["pairwise"] == 1.0
    assert perfect["mse"] == 0.0
    assert perfect["chance_at_1"] == 0.1
    assert perfect["chance_at_5"] == 0.5
    assert perfect["chance_at_10"] == 1.0

    rng = np.random.default_rng(0)
    pred = l2_normalize(rng.normal(size=(200, 16)))
    candidates = l2_normalize(rng.normal(size=(200, 16)))
    random_scores = score_retrieval(pred, candidates)
    assert random_scores["acc@1"] < 0.05
    assert random_scores["acc@5"] < 0.1
    assert random_scores["acc@10"] < 0.15
    assert 0.45 <= random_scores["pairwise"] <= 0.55
    assert abs(random_scores["chance_at_1"] - 1 / 200) < 1e-12
    assert abs(random_scores["chance_at_10"] - 10 / 200) < 1e-12


def test_bootstrap_and_permutation():
    gallery = np.eye(25, dtype=np.float32)
    interval = bootstrap_ci(np.ones(25), n_boot=30, seed=0)
    assert interval["lo"] == 1.0 and interval["hi"] == 1.0
    boot = gallery_bootstrap(gallery, gallery, n_boot=20, seed=0)
    assert boot["acc@1"]["lo"] == 1.0
    assert boot["acc@10"]["lo"] == 1.0
    permutation = permutation_test(gallery, gallery, n_perm=40, seed=0)
    assert permutation["p_value"] < 0.1
    assert permutation["observed_acc@1"] == 1.0


def test_decodability_rule():
    passed = decodability_decision(
        {"lo": 0.2, "hi": 0.4},
        chance_at_1=1 / 300,
        permutation_p=0.01,
        shuffle_acc1_interval={"lo": 0.0, "hi": 0.02},
    )
    assert passed["passed"]
    leaked = decodability_decision(
        {"lo": 0.2, "hi": 0.4},
        chance_at_1=1 / 300,
        permutation_p=0.01,
        shuffle_acc1_interval={"lo": 0.1, "hi": 0.3},
    )
    assert not leaked["passed"]
    weak = decodability_decision(
        {"lo": 0.0, "hi": 0.01},
        chance_at_1=1 / 300,
        permutation_p=0.4,
        shuffle_acc1_interval={"lo": 0.0, "hi": 0.01},
    )
    assert not weak["passed"]


def test_split_half_uses_repeats_only():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(8, 3)).astype(np.float32)
    responses = np.repeat(base, 2, axis=0)
    image_ids = np.repeat(np.arange(8), 2)
    reliability = split_half_reliability(responses, image_ids, seed=0)
    assert reliability["n_images"] == 8
    assert reliability["mean_r"] > 0.99

    signal = np.repeat(np.arange(8, dtype=np.float32), 2)[:, None]
    responses = np.concatenate([signal, signal, signal, rng.normal(size=(16, 1)).astype(np.float32)], axis=1)
    chosen, summary = select_voxels_by_reliability(responses, image_ids, top_fraction=0.5, seed=0)
    assert summary["n_voxels_kept"] == 2
    scores = split_half_reliability(responses, image_ids, seed=0)["per_voxel_r"]
    assert scores[chosen].min() >= np.max(np.delete(scores, chosen)) - 1e-5
