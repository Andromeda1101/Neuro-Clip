"""Run stage-2 preparation, semantic comparison, and reconstruction."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
LOGGER = logging.getLogger(__name__)


def _run(script: str, config: str | None = None) -> None:
    command = [PYTHON, "-u", str(ROOT / "scripts" / script)]
    if config is not None:
        command.extend(["--config", config])
    LOGGER.info("Starting %s", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True)


def _subject_ready(subject: str) -> bool:
    beta_dir = ROOT / "data" / "nsd" / "nsddata_betas" / "ppdata" / subject / "func1pt8mm" / "betas_fithrf_GLMdenoise_RR"
    processed = ROOT / "data" / "processed" / subject / "split.npz"
    return processed.is_file() or (beta_dir.is_dir() and any(beta_dir.glob("betas_session*.nii.gz")))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _run("prepare_semantics.py", "configs/data.yaml")
    summary = ROOT / "outputs" / "exp5" / "subj01" / "semantic_summary.json"
    if not summary.is_file():
        _run("eval_semantics.py", "configs/experiments/exp5_semantics.yaml")
    else:
        LOGGER.info("Reusing %s", summary)
    _run("reconstruct.py", "configs/experiments/exp6_recon.yaml")
    _run("eval_recon.py", "configs/experiments/exp6_recon.yaml")
    skip = ROOT / "outputs" / "exp7"
    skip.mkdir(parents=True, exist_ok=True)
    if (skip / "summary.json").is_file():
        LOGGER.info("Stage 2 finished. Experiment 7 summary already exists.")
        return
    available = [subject for subject in ("subj02", "subj05") if _subject_ready(subject)]
    payload = {
        "experiment": "exp7",
        "ran": False,
        "reason": (
            "Subject 2 and Subject 5 betas are not on disk, so the semantic replication was not started."
            if not available
            else f"Prepared subjects exist ({available}) but this runner does not refit them automatically."
        ),
    }
    (skip / "skipped.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Stage 2 finished. Experiment 7: %s", payload["reason"])


if __name__ == "__main__":
    main()
