"""Score semantic decoding for each visual ROI."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.experiments.common import load_configs  # noqa: E402
from neuroclip.semantics.run import run_exp5  # noqa: E402
from neuroclip.utils.io import resolve_path  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run experiment 5 semantic comparison")
    parser.add_argument("--config", default="configs/experiments/exp5_semantics.yaml")
    args = parser.parse_args()
    experiment, data_cfg = load_configs(resolve_path(args.config))
    run_exp5(experiment, data_cfg)


if __name__ == "__main__":
    main()
