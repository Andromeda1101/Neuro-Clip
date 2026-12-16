"""Decision rules for the stage-2 semantic and reconstruction comparisons."""

import numpy as np

from neuroclip.recon.metrics import (
    clear_difference,
    dissociation_reading,
    higher_roi,
    two_way_identification,
)
from neuroclip.semantics.metrics import (
    content_comparison,
    intervals_separated,
    per_image_f1,
    same_sign,
    select_threshold,
)


def test_content_labels():
    shared = np.linspace(0.1, 0.9, 50)
    same = content_comparison(shared, shared + 0.2, "early", "ventral")
    assert same["label"] == "same_information_different_strength"
    rng = np.random.default_rng(0)
    mixed = content_comparison(rng.normal(size=80), rng.normal(size=80), "early", "ventral")
    assert mixed["label"] == "partially_different_content"


def test_threshold_prefers_a_perfect_score():
    labels = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
    probs = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.6]], dtype=np.float64)
    chosen = select_threshold(probs, labels, grid=np.linspace(0.05, 0.95, 19))
    scores = per_image_f1(probs, labels, chosen["threshold"])
    assert np.isfinite(scores).all()
    assert chosen["val_example_f1"] >= 0.5


def test_clear_difference_requires_every_rule():
    diff = {"mean": 0.2, "lo": 0.05, "hi": 0.3}
    decision = clear_difference(diff, matched_diff=0.1, worse_ci={"lo": 0.4}, shuffled_point=0.1, true_point=0.9, better_point=0.6)
    assert decision["clear"]
    assert higher_roi(diff["mean"], "early_v1v3", "ventral", True) == "early_v1v3"
    blocked = clear_difference(diff, matched_diff=-0.1, worse_ci={"lo": 0.4}, shuffled_point=0.1, true_point=0.9, better_point=0.6)
    assert not blocked["clear"]
    assert not blocked["rules"]["matched_same_sign"]
    assert not same_sign(0.2, 0.0)


def test_dissociation_text_keeps_a_clear_relevance_result():
    reading = dissociation_reading(
        [
            {
                "roi_a": "early_v1v3",
                "roi_b": "ventral",
                "metrics": [
                    {"metric": "pixcorr", "higher": None},
                    {"metric": "ssim", "higher": None},
                    {"metric": "clip_twoway", "higher": "ventral"},
                    {"metric": "category_f1", "higher": None},
                ],
            }
        ]
    )
    assert reading["dissociated"] is False
    assert "语义相关性有明显区别" in reading["text"]
    assert "没有一对比较同时满足" not in reading["text"]


def test_intervals_and_two_way():
    assert intervals_separated({"lo": 0.1, "hi": 0.2}, {"lo": 0.3, "hi": 0.4})
    assert not intervals_separated({"lo": 0.1, "hi": 0.25}, {"lo": 0.2, "hi": 0.4})
    eye = np.eye(4, dtype=np.float32)
    assert two_way_identification(eye, eye) == 1.0
