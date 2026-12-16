"""Figures required by the stage-2 semantic protocol."""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROI_ORDER = ("early_v1v3", "midventral", "ventral", "nsdgeneral")
ROI_LABELS = {
    "early_v1v3": "初级 V1–V3",
    "midventral": "中间腹侧",
    "ventral": "高级腹侧",
    "nsdgeneral": "全视觉区",
}


def _use_cjk():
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


def _bars(ax, rows: list[dict], key: str, title: str, intervals: bool) -> None:
    x = np.arange(len(rows))
    values = [float(row[key]) for row in rows]
    ax.bar(x, values, color="#4C78A8")
    if intervals:
        lo = np.asarray([float(row[f"{key}_interval"]["lo"]) for row in rows])
        hi = np.asarray([float(row[f"{key}_interval"]["hi"]) for row in rows])
        center = np.asarray(values)
        ax.errorbar(x, values, yerr=[np.maximum(0, center - lo), np.maximum(0, hi - center)], fmt="none", ecolor="black", capsize=3)
    ax.set_xticks(x, [ROI_LABELS.get(row["roi"], row["roi"]) for row in rows], rotation=15)
    ax.set_title(title)
    top = max(values) if values else 1
    if intervals:
        top = max(top, max(float(row[f"{key}_interval"]["hi"]) for row in rows))
    ax.set_ylim(0, max(0.05, top * 1.25))


def save_exp5_figures(summary: dict, cosine: dict[str, np.ndarray], supercategory: dict, directory: Path) -> None:
    plt = _use_cjk()
    directory.mkdir(parents=True, exist_ok=True)

    for split, filename in (("full", "caption_f1_full.png"), ("matched", "caption_f1_matched.png")):
        rows = [summary[split][roi] for roi in ROI_ORDER]
        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        _bars(axes[0], rows, "caption_acc@1", "字幕检索 Acc@1", intervals=True)
        _bars(axes[1], rows, "category_f1", "零样本类别 F1", intervals=True)
        figure.tight_layout()
        figure.savefig(directory / filename, dpi=150)
        plt.close(figure)

    early = cosine["early_v1v3"]
    ventral = cosine["ventral"]
    figure, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(early, ventral, s=12, alpha=0.7)
    lo = float(min(early.min(), ventral.min()))
    hi = float(max(early.max(), ventral.max()))
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    ax.set_xlabel("初级区字幕余弦")
    ax.set_ylabel("高级腹侧字幕余弦")
    ax.set_title("图像级语义分数")
    figure.tight_layout()
    figure.savefig(directory / "early_vs_ventral_cosine.png", dpi=150)
    plt.close(figure)

    names = supercategory["names"]
    matrix = np.asarray(supercategory["cosine"], dtype=np.float64)
    shown = np.asarray(supercategory["show"], dtype=bool)
    figure, ax = plt.subplots(figsize=(8, 6))
    display = np.ma.array(matrix, mask=~shown)
    image = ax.imshow(display, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(ROI_ORDER)), [ROI_LABELS[roi] for roi in ROI_ORDER], rotation=15)
    ax.set_yticks(range(len(names)), [f"{name} (n={n})" for name, n in zip(names, supercategory["n"])])
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            if shown[row, col]:
                ax.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center", color="white", fontsize=8)
    figure.colorbar(image, ax=ax, label="字幕余弦")
    ax.set_title("超类 × 脑区")
    figure.tight_layout()
    figure.savefig(directory / "supercategory_cosine.png", dpi=150)
    plt.close(figure)
