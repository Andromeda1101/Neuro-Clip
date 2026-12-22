"""Generate the figures used by docs/FinalReport.md.

Every number is read from outputs/ or data/processed/. Stimulus images are
read from the local NSD HDF5. Close-up faces are blurred before the panels
are written, because the report figures live in a repository with a public
remote.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.eval.retrieval import cosine_matrix, score_retrieval  # noqa: E402

OUT = ROOT / "docs" / "figures"
STIMULI = ROOT / "data" / "nsd" / "nsddata_stimuli" / "stimuli" / "nsd" / "nsd_stimuli.hdf5"

ROI_ORDER = ("early_v1v3", "midventral", "ventral", "nsdgeneral")
ROI_LABELS = {
    "early_v1v3": "初级 V1–V3",
    "midventral": "中间腹侧",
    "ventral": "高级腹侧",
    "nsdgeneral": "全视觉区",
}
ROI_COLORS = {
    "early_v1v3": "#4C78A8",
    "midventral": "#72B7B2",
    "ventral": "#F58518",
    "nsdgeneral": "#E45756",
}
SUBJECTS = ("subj01", "subj02")
SUBJECT_LABELS = {"subj01": "Subject 1", "subj02": "Subject 2"}
SUBJECT_COLORS = {"subj01": "#2F5D8C", "subj02": "#C47B2B"}

# Close-up portraits. The whole image is blurred; generated versions of the
# same identity are blurred as well.
FACE_IDS = {21192, 3729, 36569, 66580}

SUPER_LABELS = {
    "person": "人",
    "vehicle": "交通工具",
    "outdoor": "户外",
    "animal": "动物",
    "accessory": "配饰",
    "sports": "运动",
    "kitchen": "厨房",
    "food": "食物",
    "furniture": "家具",
    "electronic": "电子产品",
    "appliance": "家电",
    "indoor": "室内",
}


def _setup() -> None:
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(figure: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / name
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {destination.relative_to(ROOT)}")


def _blur(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=18))


def _maybe_blur(image: Image.Image, nsd_id: int) -> Image.Image:
    if int(nsd_id) in FACE_IDS:
        return _blur(image)
    return image


def _stimulus(brick, nsd_id: int) -> Image.Image:
    image = Image.fromarray(np.asarray(brick[int(nsd_id)])).convert("RGB")
    return _maybe_blur(image, nsd_id)


def fig_pipeline() -> None:
    figure, axis = plt.subplots(figsize=(11.2, 3.6))
    axis.set_xlim(0, 11.2)
    axis.set_ylim(0, 3.6)
    axis.axis("off")

    boxes = [
        (0.25, 1.85, 2.15, 1.15, "自然图像\nNSD / COCO", "#E8EEF5"),
        (0.25, 0.35, 2.15, 1.15, "视觉皮层反应\n单次刺激 beta", "#E8EEF5"),
        (2.85, 1.85, 2.35, 1.15, "冻结 CLIP\nViT-L/14 图像塔", "#F4E6D4"),
        (2.85, 0.35, 2.35, 1.15, "脑区掩膜\n四个视觉范围", "#F4E6D4"),
        (5.65, 1.10, 2.35, 1.15, "岭回归\n脑活动 → CLIP", "#E5F0E8"),
        (8.45, 1.85, 2.45, 1.15, "图像检索\n字幕与类别", "#F7E4E4"),
        (8.45, 0.35, 2.45, 1.15, "冻结 Karlo\n条件生成", "#F7E4E4"),
    ]
    for x, y, w, h, text, color in boxes:
        axis.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                linewidth=1.0,
                edgecolor="#4A4A4A",
                facecolor=color,
            )
        )
        axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)

    arrows = [
        ((2.40, 2.42), (2.85, 2.42)),
        ((2.40, 0.92), (2.85, 0.92)),
        ((5.20, 2.42), (5.65, 1.85)),
        ((5.20, 0.92), (5.65, 1.45)),
        ((8.00, 1.85), (8.45, 2.42)),
        ((8.00, 1.45), (8.45, 0.92)),
    ]
    for start, end in arrows:
        axis.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2),
        )
    axis.set_title("从脑活动到 CLIP 表征，再到检索和条件生成", pad=8)
    _save(figure, "fig01_pipeline.png")


def fig_retrieval_examples() -> None:
    archive = np.load(ROOT / "outputs" / "exp1" / "subj01" / "nsdgeneral" / "predictions.npz")
    subset = archive["subset_index"]
    pred = archive["pred_test"][subset]
    gallery = archive["gallery_Z"][subset]
    ids = archive["gallery_ids"]
    scored = score_retrieval(pred, gallery)
    ranks = scored["ranks"]
    order = np.argsort(-cosine_matrix(pred, gallery), axis=1, kind="mergesort")
    id_order = np.argsort(ids)

    def pick(mask: np.ndarray, count: int = 2) -> list[int]:
        chosen = [int(index) for index in id_order if mask[index]]
        return chosen[:count]

    rows = [
        ("命中", pick(ranks == 0)),
        ("接近", pick((ranks >= 1) & (ranks <= 4))),
        ("偏离", pick(ranks >= 50)),
    ]
    figure, axes = plt.subplots(6, 6, figsize=(10.6, 10.8))
    with h5py.File(STIMULI, "r") as handle:
        brick = handle["imgBrick"]
        row_cursor = 0
        for group, indices in rows:
            for query in indices:
                images = [_stimulus(brick, int(ids[query]))]
                titles = ["原图"]
                for rank, gallery_row in enumerate(order[query, :5], start=1):
                    images.append(_stimulus(brick, int(ids[int(gallery_row)])))
                    mark = "命中" if int(gallery_row) == query else f"第{rank}名"
                    titles.append(mark)
                for column, (image, title) in enumerate(zip(images, titles)):
                    axis = axes[row_cursor, column]
                    axis.imshow(np.asarray(image))
                    axis.set_xticks([])
                    axis.set_yticks([])
                    if row_cursor == 0:
                        axis.set_title(title, fontsize=9)
                    if column == 0:
                        axis.set_ylabel(
                            f"{group}\n名次 {int(ranks[query]) + 1}",
                            fontsize=8,
                        )
                    for spine in axis.spines.values():
                        spine.set_visible(True)
                        spine.set_color("#2E7D32" if column > 0 and titles[column] == "命中" else "#CCCCCC")
                        spine.set_linewidth(1.4 if column > 0 and titles[column] == "命中" else 0.6)
                row_cursor += 1
    figure.suptitle("Subject 1，全视觉区，300 张检索库。每行是原图和相似度最高的五张候选", fontsize=11)
    figure.tight_layout()
    _save(figure, "fig02_retrieval_examples.png")


def fig_decodability() -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    metrics = (("acc@1", "Acc@1"), ("acc@5", "Acc@5"), ("acc@10", "Acc@10"))
    for axis, subject in zip(axes, SUBJECTS):
        payload = _load(ROOT / "outputs" / "exp1" / subject / "nsdgeneral" / "metrics.json")
        real = payload["scores"]["gallery300"]
        shuffled = payload["shuffle_control"]["scores"]["gallery300"]
        x = np.arange(len(metrics))
        width = 0.24
        real_values = [real[key] for key, _ in metrics]
        shuffle_values = [shuffled[key] for key, _ in metrics]
        chance_values = [real["chance_at_1"], real["chance_at_5"], real["chance_at_10"]]
        axis.bar(x - width, real_values, width, color=SUBJECT_COLORS[subject], label="真实配对")
        axis.bar(x, shuffle_values, width, color="#9AA0A6", label="打乱配对重训")
        axis.bar(x + width, chance_values, width, color="#D0D0D0", label="随机水平")
        boot = payload["statistics"]["bootstrap"]
        axis.errorbar(
            x - width,
            real_values,
            yerr=[
                [real_values[i] - boot[key]["lo"] for i, (key, _) in enumerate(metrics)],
                [boot[key]["hi"] - real_values[i] for i, (key, _) in enumerate(metrics)],
            ],
            fmt="none",
            ecolor="#222222",
            capsize=3,
        )
        axis.set_xticks(x, [label for _, label in metrics])
        axis.set_title(SUBJECT_LABELS[subject])
        axis.set_ylim(0, 0.72)
        if subject == "subj01":
            axis.set_ylabel("比例")
            axis.legend(frameon=False, loc="upper left")
    figure.suptitle("全视觉区在 300 张库上的检索。误差线是 Acc@1 / Acc@5 / Acc@10 的 95% bootstrap 区间", fontsize=11)
    figure.tight_layout()
    _save(figure, "fig03_decodability.png")


def _roi_bars(axis, subject: str, matched: bool, metric: str, chance: float, ymax: float) -> None:
    summary = _load(ROOT / "outputs" / "exp2" / subject / "summary.json")
    x = np.arange(len(ROI_ORDER))
    values = []
    lows = []
    highs = []
    for roi in ROI_ORDER:
        if matched:
            item = summary["voxel_matched"]["rois"][roi][metric]
            values.append(item["mean"])
            lows.append(max(0.0, item["mean"] - item["lo"]))
            highs.append(max(0.0, item["hi"] - item["mean"]))
        else:
            item = summary["full"][roi]
            values.append(item["scores"]["gallery300"][metric])
            interval = item["statistics"]["bootstrap"].get(metric)
            if interval is None:
                lows.append(0.0)
                highs.append(0.0)
            else:
                lows.append(max(0.0, values[-1] - interval["lo"]))
                highs.append(max(0.0, interval["hi"] - values[-1]))
    axis.bar(x, values, color=[ROI_COLORS[roi] for roi in ROI_ORDER])
    axis.errorbar(x, values, yerr=[lows, highs], fmt="none", ecolor="#222222", capsize=3)
    axis.axhline(chance, color="#666666", linestyle="--", linewidth=1, label=f"随机水平 {chance:.2%}")
    axis.set_xticks(x, [ROI_LABELS[roi] for roi in ROI_ORDER], rotation=12)
    axis.set_ylim(0, ymax)
    label = "Acc@1" if metric == "acc@1" else "Acc@10"
    if matched:
        n_voxels = summary["voxel_matched"]["n_voxels"]
        axis.set_title(f"{SUBJECT_LABELS[subject]}，{label}，配平到 {n_voxels} 个体素")
    else:
        axis.set_title(f"{SUBJECT_LABELS[subject]}，{label}，各区全部体素")


def _roi_figure(metric: str, chance: float, ymax: float, filename: str, title: str) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9.8, 7.2), sharey=True)
    ylabel = "Acc@1" if metric == "acc@1" else "Acc@10"
    for column, subject in enumerate(SUBJECTS):
        _roi_bars(axes[0, column], subject, matched=False, metric=metric, chance=chance, ymax=ymax)
        _roi_bars(axes[1, column], subject, matched=True, metric=metric, chance=chance, ymax=ymax)
        axes[0, column].set_ylabel(ylabel)
        axes[1, column].set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, loc="upper left")
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    _save(figure, filename)


def fig_roi() -> None:
    _roi_figure(
        "acc@1",
        1 / 300,
        0.20,
        "fig04_roi_comparison.png",
        "四个视觉范围的第一名命中率。上排是全维度，下排是体素配平",
    )
    _roi_figure(
        "acc@10",
        10 / 300,
        0.62,
        "fig04b_roi_acc10.png",
        "四个视觉范围的前十名命中率。上排是全维度，下排是体素配平",
    )


def _learning_panel(axis, subject: str, metric: str, chance: float, ymax: float) -> None:
    summary = _load(ROOT / "outputs" / "exp3" / subject / "summary.json")
    for roi in ("early_v1v3", "ventral", "nsdgeneral"):
        grouped: dict[int, list[float]] = {}
        for item in summary["curves"][roi]:
            grouped.setdefault(int(item["n_train_images"]), []).append(item["gallery300"][metric])
            axis.scatter(
                [item["n_train_images"]],
                [item["gallery300"][metric]],
                s=16,
                color=ROI_COLORS[roi],
                alpha=0.45,
                zorder=2,
            )
        xs = sorted(grouped)
        means = [float(np.mean(grouped[x])) for x in xs]
        axis.plot(xs, means, color=ROI_COLORS[roi], marker="o", label=ROI_LABELS[roi], zorder=3)
    axis.axhline(chance, color="#666666", linestyle="--", linewidth=1)
    axis.set_title(f"{SUBJECT_LABELS[subject]}，{'Acc@1' if metric == 'acc@1' else 'Acc@10'}")
    axis.set_xlabel("训练图像数")
    axis.set_ylabel("Acc@1" if metric == "acc@1" else "Acc@10")
    axis.set_ylim(0, ymax)


def fig_learning_curves() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.4), sharex=True)
    for column, subject in enumerate(SUBJECTS):
        _learning_panel(axes[0, column], subject, "acc@1", 1 / 300, 0.16)
        _learning_panel(axes[1, column], subject, "acc@10", 10 / 300, 0.58)
    axes[0, 0].legend(frameon=False, loc="upper left")
    figure.suptitle("训练图像增加时的检索命中。上排是第一名，下排是前十名。浅色点是各个种子，折线是均值", fontsize=11)
    figure.tight_layout()
    _save(figure, "fig05_learning_curves.png")


def fig_ridge_mlp() -> None:
    figure, axes = plt.subplots(3, 2, figsize=(9.8, 9.4))
    rois = ("early_v1v3", "ventral", "nsdgeneral")
    for column, subject in enumerate(SUBJECTS):
        summary = _load(ROOT / "outputs" / "exp4" / subject / "summary.json")
        x = np.arange(len(rois))
        width = 0.36
        ridge_acc = [summary["rois"][roi]["ridge"]["scores"]["gallery300"]["acc@1"] for roi in rois]
        mlp_acc = [summary["rois"][roi]["mlp"]["scores"]["gallery300"]["acc@1"] for roi in rois]
        ridge_top = [summary["rois"][roi]["ridge"]["scores"]["gallery300"]["acc@10"] for roi in rois]
        mlp_top = [summary["rois"][roi]["mlp"]["scores"]["gallery300"]["acc@10"] for roi in rois]
        ridge_cos = [summary["rois"][roi]["ridge"]["scores"]["gallery300"]["cosine_mean"] for roi in rois]
        mlp_cos = [summary["rois"][roi]["mlp"]["scores"]["gallery300"]["cosine_mean"] for roi in rois]
        axes[0, column].bar(x - width / 2, ridge_acc, width, color="#2F5D8C", label="岭回归")
        axes[0, column].bar(x + width / 2, mlp_acc, width, color="#C47B2B", label="MLP")
        axes[0, column].axhline(1 / 300, color="#666666", linestyle="--", linewidth=1)
        axes[0, column].set_ylim(0, 0.18)
        axes[0, column].set_title(f"{SUBJECT_LABELS[subject]}，Acc@1")
        axes[1, column].bar(x - width / 2, ridge_top, width, color="#2F5D8C", label="岭回归")
        axes[1, column].bar(x + width / 2, mlp_top, width, color="#C47B2B", label="MLP")
        axes[1, column].axhline(10 / 300, color="#666666", linestyle="--", linewidth=1)
        axes[1, column].set_ylim(0, 0.62)
        axes[1, column].set_title(f"{SUBJECT_LABELS[subject]}，Acc@10")
        axes[2, column].bar(x - width / 2, ridge_cos, width, color="#2F5D8C", label="岭回归")
        axes[2, column].bar(x + width / 2, mlp_cos, width, color="#C47B2B", label="MLP")
        axes[2, column].set_ylim(0, 1)
        axes[2, column].set_title(f"{SUBJECT_LABELS[subject]}，平均余弦")
        for row in (0, 1, 2):
            axes[row, column].set_xticks(x, [ROI_LABELS[roi] for roi in rois], rotation=12)
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_ylabel("Acc@1")
    axes[1, 0].set_ylabel("Acc@10")
    axes[2, 0].set_ylabel("平均余弦")
    figure.suptitle("同一划分上，MLP 的平均余弦更高，第一名命中更低。前十名在初级区略高，在更大的两个区仍低于岭回归", fontsize=11)
    figure.tight_layout()
    _save(figure, "fig06_ridge_mlp.png")


def _semantic_panel(axis, subject: str, split: str, key: str, title: str, ceiling: float | None) -> None:
    summary = _load(ROOT / "outputs" / "exp5" / subject / "semantic_summary.json")
    x = np.arange(len(ROI_ORDER))
    values = []
    lows = []
    highs = []
    for roi in ROI_ORDER:
        item = summary[split][roi]
        values.append(float(item[key]))
        interval = item[f"{key}_interval"]
        lows.append(max(0.0, values[-1] - float(interval["lo"])))
        highs.append(max(0.0, float(interval["hi"]) - values[-1]))
    axis.bar(x, values, color=[ROI_COLORS[roi] for roi in ROI_ORDER])
    axis.errorbar(x, values, yerr=[lows, highs], fmt="none", ecolor="#222222", capsize=3)
    if key.startswith("caption"):
        axis.axhline(1 / 300, color="#666666", linestyle="--", linewidth=1, label="随机 1/300")
    if ceiling is not None:
        axis.axhline(ceiling, color="#333333", linestyle=":", linewidth=1, label="真实 CLIP 上限")
    axis.set_xticks(x, [ROI_LABELS[roi] for roi in ROI_ORDER], rotation=12)
    axis.set_title(title)
    top = max(value + high for value, high in zip(values, highs))
    if ceiling is not None:
        axis.set_ylim(0, 0.40)
        axis.text(0.98, 0.96, f"真实 CLIP 上限 {ceiling:.2f}", transform=axis.transAxes, ha="right", va="top", fontsize=8)
    else:
        axis.set_ylim(0, max(0.08, top * 1.25))


def fig_semantics() -> None:
    figure, axes = plt.subplots(2, 4, figsize=(13.4, 6.6))
    for column, subject in enumerate(SUBJECTS):
        summary = _load(ROOT / "outputs" / "exp5" / subject / "semantic_summary.json")
        _semantic_panel(
            axes[0, column * 2],
            subject,
            "full",
            "caption_acc@1",
            f"{SUBJECT_LABELS[subject]} 字幕 Acc@1，全维度",
            None,
        )
        _semantic_panel(
            axes[0, column * 2 + 1],
            subject,
            "full",
            "category_f1",
            f"{SUBJECT_LABELS[subject]} 类别 F1，全维度",
            float(summary["ceiling"]["category_f1"]),
        )
        _semantic_panel(
            axes[1, column * 2],
            subject,
            "matched",
            "caption_acc@1",
            f"{SUBJECT_LABELS[subject]} 字幕 Acc@1，配平",
            None,
        )
        _semantic_panel(
            axes[1, column * 2 + 1],
            subject,
            "matched",
            "category_f1",
            f"{SUBJECT_LABELS[subject]} 类别 F1，配平",
            float(summary["ceiling"]["category_f1"]),
        )
    axes[0, 0].legend(frameon=False, loc="upper left")
    figure.suptitle("语义解码：字幕检索和零样本类别。误差线在全维度上是 bootstrap 区间，配平后是 20 次抽列的分位", fontsize=11)
    figure.tight_layout()
    _save(figure, "fig07_semantics.png")


def fig_semantic_content() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 9.2))
    for column, subject in enumerate(SUBJECTS):
        archive = np.load(ROOT / "outputs" / "exp5" / subject / "per_image.npz")
        early = archive["cosine_early_v1v3"]
        ventral = archive["cosine_ventral"]
        summary = _load(ROOT / "outputs" / "exp5" / subject / "semantic_summary.json")
        pair = summary["content"]["pairs"]["early_v1v3_vs_ventral"]
        axis = axes[0, column]
        axis.scatter(early, ventral, s=14, alpha=0.7, color="#2F5D8C", linewidths=0)
        lo = float(min(early.min(), ventral.min()))
        hi = float(max(early.max(), ventral.max()))
        axis.plot([lo, hi], [lo, hi], color="#333333", linewidth=1)
        axis.set_xlabel("初级区字幕余弦")
        axis.set_ylabel("高级腹侧字幕余弦")
        axis.set_title(
            f"{SUBJECT_LABELS[subject]}，r = {pair['pearson']:.2f}，"
            f"腹侧更高 {pair['fraction_b_higher']:.0%}"
        )

        heat = axes[1, column]
        block = summary["supercategory"]
        matrix = np.asarray(block["cosine"], dtype=np.float64)
        shown = np.asarray(block["show"], dtype=bool)
        display = np.ma.array(matrix, mask=~shown)
        image = heat.imshow(display, aspect="auto", cmap="YlGnBu", vmin=0.13, vmax=0.21)
        heat.set_xticks(range(len(ROI_ORDER)), [ROI_LABELS[roi] for roi in ROI_ORDER], rotation=12)
        heat.set_yticks(
            range(len(block["names"])),
            [
                f"{SUPER_LABELS.get(name, name)} ({n})"
                for name, n in zip(block["names"], block["n"])
            ],
        )
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                if shown[row, col] and np.isfinite(matrix[row, col]):
                    heat.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center", fontsize=7, color="#1A1A1A")
        heat.set_title(f"{SUBJECT_LABELS[subject]}，超类字幕余弦")
        figure.colorbar(image, ax=heat, fraction=0.046, pad=0.04)
    figure.suptitle("语义内容：图像级分数，以及按 COCO 超类分开的字幕余弦。家电不足 20 张，格子留空", fontsize=11)
    figure.tight_layout()
    _save(figure, "fig08_semantic_content.png")


def fig_recon_metrics() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    panels = (
        (0, 0, "pixcorr", "PixCorr，像素相关", False),
        (0, 1, "alexnet5", "AlexNet-5，中层特征相关", False),
        (1, 0, "clip_twoway", "CLIP 双向鉴别", True),
        (1, 1, "category_f1", "生成图类别 F1", False),
    )
    conditions = list(ROI_ORDER)
    for subject_index, subject in enumerate(SUBJECTS):
        payload = _load(ROOT / "outputs" / "exp6" / subject / "recon_metrics.json")
        for row, column, key, title, chance in panels:
            axis = axes[row, column]
            offset = -0.18 if subject_index == 0 else 0.18
            x = np.arange(len(conditions)) + offset
            values = [payload["conditions"][name][key] for name in conditions]
            axis.bar(x, values, width=0.34, color=SUBJECT_COLORS[subject], label=SUBJECT_LABELS[subject])
            if subject_index == 1:
                axis.axhline(
                    payload["conditions"]["true_clip"][key],
                    color="#222222",
                    linestyle="--",
                    linewidth=1,
                    label="真实 CLIP（Subject 2）",
                )
                axis.axhline(
                    payload["conditions"]["shuffled"][key],
                    color="#666666",
                    linestyle=":",
                    linewidth=1,
                    label="打乱（Subject 2）",
                )
                if chance:
                    axis.axhline(0.5, color="#999999", linestyle="-.", linewidth=0.8, label="随机水平")
                axis.set_xticks(np.arange(len(conditions)), [ROI_LABELS[name] for name in conditions], rotation=12)
                axis.set_title(title)
                axis.set_ylim(0, max(axis.get_ylim()[1], payload["conditions"]["true_clip"][key] * 1.12))
    handles, labels = [], []
    for axis in axes.ravel():
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    figure.legend(handles, labels, frameon=False, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02))
    figure.suptitle("同一生成模型、同一 100 张图。参照线取 Subject 2，两名被试的上限和打乱条件很接近", fontsize=11, y=1.06)
    figure.tight_layout()
    _save(figure, "fig09_recon_metrics.png")


def _panel_image(subject: str, condition: str, nsd_id: int) -> Image.Image | None:
    path = ROOT / "outputs" / "exp6" / subject / "images" / condition / f"{int(nsd_id)}.png"
    if not path.is_file():
        return None
    image = Image.open(path).convert("RGB")
    return _maybe_blur(image, nsd_id)


def fig_recon_panel(subject: str, filename: str) -> None:
    panel = _load(ROOT / "outputs" / "exp6" / subject / "panel_ids.json")
    columns = ("original", "early_v1v3", "midventral", "ventral", "nsdgeneral", "true_clip")
    labels = ("原图", "初级 V1–V3", "中间腹侧", "高级腹侧", "全视觉区", "真实 CLIP")
    group_of = {}
    for name, ids in panel["groups"].items():
        for nsd_id in ids:
            group_of[int(nsd_id)] = {"all_hit": "四区都命中", "high_only": "仅高级区命中", "all_miss": "四区都未命中"}[name]
    rows = panel["ids"]
    figure, axes = plt.subplots(len(rows), len(columns), figsize=(11.4, 1.85 * len(rows)))
    for row_index, nsd_id in enumerate(rows):
        for column_index, condition in enumerate(columns):
            axis = axes[row_index, column_index]
            image = _panel_image(subject, condition, int(nsd_id))
            if image is not None:
                axis.imshow(np.asarray(image))
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(labels[column_index], fontsize=9)
            if column_index == 0:
                axis.set_ylabel(group_of[int(nsd_id)], fontsize=8)
    figure.suptitle(
        f"{SUBJECT_LABELS[subject]} 重建面板。图像在生成前按身份检索结果锁定。人像特写已做面部模糊。",
        fontsize=11,
        y=1.01,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    _save(figure, filename)


def fig_null_examples() -> None:
    ids = [2990, 3077, 3164, 3449]
    columns = ("original", "nsdgeneral", "shuffled", "mean")
    labels = ("原图", "全视觉区", "打乱条件", "平均向量")
    figure, axes = plt.subplots(len(ids), len(columns), figsize=(8.2, 8.0))
    for row_index, nsd_id in enumerate(ids):
        for column_index, condition in enumerate(columns):
            axis = axes[row_index, column_index]
            image = _panel_image("subj01", condition, nsd_id)
            if image is not None:
                axis.imshow(np.asarray(image))
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(labels[column_index], fontsize=9)
    figure.suptitle("Subject 1。打乱条件和平均向量画出来的图，和原图对不上", fontsize=11)
    figure.tight_layout()
    _save(figure, "fig12_null_examples.png")


def main() -> None:
    _setup()
    if not STIMULI.is_file():
        raise FileNotFoundError(STIMULI)
    fig_pipeline()
    fig_retrieval_examples()
    fig_decodability()
    fig_roi()
    fig_learning_curves()
    fig_ridge_mlp()
    fig_semantics()
    fig_semantic_content()
    fig_recon_metrics()
    fig_recon_panel("subj01", "fig10_recon_panel_subj01.png")
    fig_recon_panel("subj02", "fig11_recon_panel_subj02.png")
    fig_null_examples()


if __name__ == "__main__":
    main()
