"""Plot full-width and voxel-matched ROI comparisons for experiment 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.utils.io import resolve_path  # noqa: E402

METRICS = ("acc@1", "acc@5", "pairwise")


def _grouped_bars(axis, rois: list[str], series: dict[str, list[float]], errors: dict[str, list[float]] | None) -> None:
    positions = np.arange(len(rois))
    width = 0.24
    offsets = np.linspace(-(len(METRICS) - 1) / 2, (len(METRICS) - 1) / 2, len(METRICS)) * width
    for offset, metric in zip(offsets, METRICS):
        values = series[metric]
        yerr = None if errors is None else errors[metric]
        axis.bar(positions + offset, values, width=width, label=metric, yerr=yerr, capsize=3)
    axis.set_xticks(positions, rois, rotation=15)
    axis.set_ylabel("rate")
    axis.legend(frameon=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot experiment-2 ROI comparisons")
    parser.add_argument("--summary", default="outputs/exp2/subj01/summary.json")
    args = parser.parse_args()
    summary_path = resolve_path(args.summary)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rois = list(summary["full"])
    full = {metric: [summary["full"][roi]["scores"]["gallery300"][metric] for roi in rois] for metric in METRICS}
    matched = summary["voxel_matched"]["rois"]
    matched_means = {metric: [matched[roi][metric]["mean"] for roi in rois] for metric in METRICS}
    matched_errors = {
        metric: [
            [
                max(0.0, matched[roi][metric]["mean"] - matched[roi][metric]["lo"]),
                max(0.0, matched[roi][metric]["hi"] - matched[roi][metric]["mean"]),
            ]
            for roi in rois
        ]
        for metric in METRICS
    }
    # matplotlib expects yerr shape (2, n) for asymmetric errors
    matched_yerr = {metric: np.asarray(matched_errors[metric], dtype=float).T for metric in METRICS}

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    _grouped_bars(axes[0], rois, full, None)
    axes[0].set_title("full voxel count")
    _grouped_bars(axes[1], rois, matched_means, matched_yerr)
    vmin = summary["voxel_matched"]["n_voxels"]
    repeats = summary["voxel_matched"]["n_repeats"]
    axes[1].set_title(f"matched to {vmin} voxels, {repeats} draws")
    figure.tight_layout()
    destination = summary_path.parent / "roi_comparison.png"
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
