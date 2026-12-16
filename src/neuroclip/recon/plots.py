"""Reconstruction figures: metric bars and the locked qualitative panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROI_LABELS = {
    "early_v1v3": "初级 V1–V3",
    "midventral": "中间腹侧",
    "ventral": "高级腹侧",
    "nsdgeneral": "全视觉区",
    "true_clip": "真实 CLIP",
    "shuffled": "打乱",
    "mean": "平均向量",
}


def _plt():
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def save_metric_figure(
    path: Path,
    conditions: list[str],
    metrics: dict[str, dict[str, float]],
    metric_keys: list[tuple[str, str]],
    references: dict[str, dict[str, float]],
) -> None:
    plt = _plt()
    figure, axes = plt.subplots(1, len(metric_keys), figsize=(4 * len(metric_keys), 4), squeeze=False)
    x = np.arange(len(conditions))
    for ax, (key, title) in zip(axes[0], metric_keys):
        values = [float(metrics[name][key]) for name in conditions]
        ax.bar(x, values, color="#4C78A8")
        ax.set_xticks(x, [ROI_LABELS.get(name, name) for name in conditions], rotation=20)
        ax.set_title(title)
        for style, (ref_name, ref_metrics) in zip(("--", ":"), references.items()):
            ax.axhline(float(ref_metrics[key]), linestyle=style, color="black", linewidth=1, label=ROI_LABELS.get(ref_name, ref_name))
        ax.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_panel(path: Path, column_names: list[str], rows: list[tuple[str, list[Path | None]]]) -> None:
    plt = _plt()
    n_rows = max(len(rows), 1)
    n_cols = len(column_names)
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.1 * n_rows), squeeze=False)
    for row_index, (label, images) in enumerate(rows):
        for col_index, image_path in enumerate(images):
            ax = axes[row_index][col_index]
            ax.set_xticks([])
            ax.set_yticks([])
            if image_path is not None and Path(image_path).is_file():
                ax.imshow(np.asarray(Image.open(image_path).convert("RGB")))
            if row_index == 0:
                ax.set_title(column_names[col_index], fontsize=9)
            if col_index == 0:
                ax.set_ylabel(label, fontsize=8)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)
