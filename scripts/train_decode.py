"""Train and evaluate one protocol experiment from its YAML config."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.experiments.run import run_experiment  # noqa: E402
from neuroclip.utils.io import resolve_path  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run a Neuro-Clip decoding experiment")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    payload = run_experiment(resolve_path(args.config))
    logging.info("Finished %s", payload.get("experiment", "experiment"))


if __name__ == "__main__":
    main()
