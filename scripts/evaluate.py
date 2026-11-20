"""Recompute retrieval metrics from a saved prediction archive."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.eval.stats import gallery_bootstrap, permutation_test  # noqa: E402
from neuroclip.experiments.common import score_pair  # noqa: E402
from neuroclip.utils.io import to_jsonable  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a saved retrieval prediction")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--permutation", action="store_true")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    archive = np.load(args.predictions)
    scores = score_pair(archive["pred_test"], archive["gallery_Z"], archive["subset_index"])
    payload = {"scores": scores}
    if args.bootstrap or args.permutation:
        subset = archive["subset_index"]
        pred = archive["pred_test"][subset]
        gallery = archive["gallery_Z"][subset]
        if args.bootstrap:
            payload["bootstrap"] = gallery_bootstrap(pred, gallery, n_boot=args.n_boot, seed=args.seed)
        if args.permutation:
            payload["permutation"] = permutation_test(pred, gallery, n_perm=args.n_perm, seed=args.seed)
    print(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
