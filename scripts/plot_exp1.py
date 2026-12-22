"""Plot the experiment-1 gallery scores and a few retrieval examples."""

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

from neuroclip.data.nsd import stimuli_path  # noqa: E402
from neuroclip.eval.retrieval import cosine_matrix, score_retrieval  # noqa: E402
from neuroclip.utils.io import load_yaml, resolve_path  # noqa: E402


def _gallery_arrays(archive: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subset = archive["subset_index"]
    pred = archive["pred_test"][subset]
    gallery = archive["gallery_Z"][subset]
    image_ids = archive["test_ids"][subset]
    return pred, gallery, image_ids


def _example_rows(ranks: np.ndarray, n_hit: int, n_miss: int) -> list[int]:
    hits = np.flatnonzero(ranks == 0)
    misses = np.flatnonzero(ranks > 0)
    chosen = []
    chosen.extend(hits[:n_hit].tolist())
    if misses.size:
        positions = np.linspace(0, misses.size - 1, num=min(n_miss, misses.size), dtype=int)
        chosen.extend(misses[positions].tolist())
    return chosen


def plot_scores(metrics: dict, destination: Path) -> None:
    gallery = metrics["scores"]["gallery300"]
    labels = ["Acc@1", "Acc@5", "Acc@10"]
    real = [gallery["acc@1"], gallery["acc@5"], gallery["acc@10"]]
    chance = [gallery["chance_at_1"], gallery["chance_at_5"], gallery["chance_at_10"]]
    shuffle = metrics.get("shuffle_control", {}).get("scores", {}).get("gallery300", {})
    shuffle_values = [shuffle.get("acc@1"), shuffle.get("acc@5"), shuffle.get("acc@10")]
    positions = np.arange(len(labels))
    width = 0.25
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.bar(positions - width, real, width=width, label="real pairing")
    if all(value is not None for value in shuffle_values):
        axis.bar(positions, shuffle_values, width=width, label="shuffled pairing")
    axis.bar(positions + width, chance, width=width, label="chance")
    axis.set_xticks(positions, labels)
    axis.set_ylabel("rate")
    axis.set_title(f"300-image gallery, {metrics['roi']}")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def plot_examples(
    stimuli: Path,
    image_ids: np.ndarray,
    ranks: np.ndarray,
    top_index: np.ndarray,
    rows: list[int],
    destination: Path,
) -> None:
    import h5py

    figure, axes = plt.subplots(len(rows), 2, figsize=(5.2, 2.4 * len(rows)))
    if len(rows) == 1:
        axes = np.asarray([axes])
    with h5py.File(stimuli, "r") as handle:
        brick = handle["imgBrick"]
        for row_index, query in enumerate(rows):
            original = np.asarray(brick[int(image_ids[query])])
            retrieved = np.asarray(brick[int(image_ids[top_index[query]])])
            axes[row_index, 0].imshow(original)
            axes[row_index, 0].set_title(f"original id {int(image_ids[query])}")
            axes[row_index, 1].imshow(retrieved)
            axes[row_index, 1].set_title(f"top-1 id {int(image_ids[top_index[query]])}, rank {int(ranks[query])}")
            for column in range(2):
                axes[row_index, column].axis("off")
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot experiment-1 retrieval results")
    parser.add_argument("--metrics", default="outputs/exp1/subj01/nsdgeneral/metrics.json")
    parser.add_argument("--predictions", default="outputs/exp1/subj01/nsdgeneral/predictions.npz")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--n-hit", type=int, default=3)
    parser.add_argument("--n-miss", type=int, default=3)
    args = parser.parse_args()

    metrics_path = resolve_path(args.metrics)
    predictions_path = resolve_path(args.predictions)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    archive = np.load(predictions_path)
    pred, gallery, image_ids = _gallery_arrays(archive)
    scored = score_retrieval(pred, gallery)
    similarity = cosine_matrix(pred, gallery)
    top_index = np.argmax(similarity, axis=1)
    rows = _example_rows(scored["ranks"], args.n_hit, args.n_miss)
    if not rows:
        raise RuntimeError("no gallery rows available to plot")

    destination = metrics_path.parent
    plot_scores(metrics, destination / "acc_summary.png")
    stimuli = stimuli_path(resolve_path(load_yaml(resolve_path(args.config))["nsd_root"]))
    plot_examples(
        stimuli,
        image_ids,
        scored["ranks"],
        top_index,
        rows,
        destination / "retrieval_examples.png",
    )
    print(f"wrote {destination / 'acc_summary.png'}")
    print(f"wrote {destination / 'retrieval_examples.png'}")


if __name__ == "__main__":
    main()
