"""Retrieval metrics, resampling tests, and split-half reliability."""

from neuroclip.eval.reliability import select_voxels_by_reliability, split_half_reliability
from neuroclip.eval.retrieval import metric_summary, score_retrieval
from neuroclip.eval.stats import (
    bootstrap_ci,
    decodability_decision,
    gallery_bootstrap,
    permutation_test,
    shuffle_rows,
)

__all__ = [
    "bootstrap_ci",
    "decodability_decision",
    "gallery_bootstrap",
    "metric_summary",
    "permutation_test",
    "score_retrieval",
    "select_voxels_by_reliability",
    "shuffle_rows",
    "split_half_reliability",
]
