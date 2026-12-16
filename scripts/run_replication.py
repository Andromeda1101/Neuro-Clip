"""Run the unfinished Subject 2 replication and experiment 7."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.semantics.metrics import same_sign  # noqa: E402

LOGGER = logging.getLogger(__name__)
PYTHON = sys.executable


def _run(script: str, config: str | None = None, extra: list[str] | None = None) -> None:
    command = [PYTHON, "-u", str(ROOT / "scripts" / script)]
    if config is not None:
        command.extend(["--config", config])
    if extra:
        command.extend(extra)
    LOGGER.info("Starting %s", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def _ready(path: Path) -> bool:
    if path.is_file():
        LOGGER.info("Reusing %s", path)
        return True
    return False


def _separable(contrast: dict, kind: str) -> bool:
    return bool(contrast[f"{kind}_full_excludes_zero"] and contrast[f"{kind}_matched_separated"])


def _pair_key(contrast: dict) -> tuple[str, str]:
    return contrast["roi_a"], contrast["roi_b"]


def _compare(subject1: dict, subject2: dict) -> dict:
    second = {_pair_key(item): item for item in subject2["contrasts"]}
    repeated_metrics = []
    for contrast in subject1["contrasts"]:
        other = second[_pair_key(contrast)]
        for kind, field in (("caption", "caption_difference"), ("category", "category_difference")):
            if not _separable(contrast, kind):
                continue
            repeated_metrics.append(
                {
                    "roi_a": contrast["roi_a"],
                    "roi_b": contrast["roi_b"],
                    "metric": kind,
                    "subject1_mean": contrast[field]["mean"],
                    "subject2_mean": other[field]["mean"],
                    "same_sign": same_sign(contrast[field]["mean"], other[field]["mean"]),
                }
            )
    order = lambda summary: sorted(
        summary["full"],
        key=lambda roi: summary["full"][roi]["caption_acc@1"],
    )
    return {
        "experiment": "exp7",
        "ran": True,
        "subject": "subj02",
        "caption_order_subject1": order(subject1),
        "caption_order_subject2": order(subject2),
        "caption_order_matches": order(subject1) == order(subject2),
        "content_label_subject1": subject1["content"]["early_vs_ventral"]["label"],
        "content_label_subject2": subject2["content"]["early_vs_ventral"]["label"],
        "content_label_matches": (
            subject1["content"]["early_vs_ventral"]["label"]
            == subject2["content"]["early_vs_ventral"]["label"]
        ),
        "repeated_directions": repeated_metrics,
        "repeat_reconstruction": any(item["same_sign"] for item in repeated_metrics),
        "subject2_reading": subject2["reading"],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    status_dir = ROOT / "outputs" / "exp7"
    status_dir.mkdir(parents=True, exist_ok=True)
    skipped = status_dir / "skipped.json"
    if skipped.is_file():
        skipped.unlink()
    (status_dir / "status.json").write_text(
        json.dumps({"state": "running", "subject": "subj02"}, indent=2) + "\n",
        encoding="utf-8",
    )

    _run("download_subject.py", extra=["--subject", "2", "--sessions", "40"])
    if not _ready(ROOT / "data" / "processed" / "subj02" / "meta.json"):
        _run("prepare_betas.py", "configs/data_subj02.yaml")
    _run("extract_clip.py", "configs/data_subj02.yaml")
    _run("prepare_semantics.py", "configs/data_subj02.yaml")

    if not _ready(ROOT / "outputs" / "exp2" / "subj02" / "summary.json"):
        _run("train_decode.py", "configs/experiments/subj02_exp2.yaml")
    if not _ready(ROOT / "outputs" / "exp5" / "subj02" / "semantic_summary.json"):
        _run("eval_semantics.py", "configs/experiments/subj02_exp5.yaml")

    subject1 = json.loads((ROOT / "outputs" / "exp5" / "subj01" / "semantic_summary.json").read_text(encoding="utf-8"))
    subject2 = json.loads((ROOT / "outputs" / "exp5" / "subj02" / "semantic_summary.json").read_text(encoding="utf-8"))
    comparison = _compare(subject1, subject2)
    if comparison["repeat_reconstruction"]:
        if not _ready(ROOT / "outputs" / "exp6" / "subj02" / "recon_metrics.json"):
            _run("reconstruct.py", "configs/experiments/subj02_exp6.yaml")
            _run("eval_recon.py", "configs/experiments/subj02_exp6.yaml")
        comparison["reconstruction"] = "outputs/exp6/subj02/recon_metrics.json"
    else:
        comparison["reconstruction"] = "skipped: subject 2 point estimates do not share the subject 1 sign"
    (status_dir / "summary.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if not _ready(ROOT / "outputs" / "exp1" / "subj02" / "nsdgeneral" / "metrics.json"):
        _run("train_decode.py", "configs/experiments/subj02_exp1.yaml")
    if not _ready(ROOT / "outputs" / "exp3" / "subj02" / "summary.json"):
        _run("train_decode.py", "configs/experiments/subj02_exp3.yaml")
    if not _ready(ROOT / "outputs" / "exp4" / "subj02" / "summary.json"):
        _run("train_decode.py", "configs/experiments/subj02_exp4.yaml")
    (status_dir / "status.json").write_text(
        json.dumps({"state": "finished", "subject": "subj02"}, indent=2) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Subject 2 replication finished. Experiment 7 summary: %s", status_dir / "summary.json")


if __name__ == "__main__":
    main()
