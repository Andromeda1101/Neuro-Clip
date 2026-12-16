"""Build session-zscored ROI matrices and an image-identity split."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.data.nsd import (  # noqa: E402
    beta_dir,
    discover_sessions,
    expdesign_path,
    iter_roi_sessions,
    load_expdesign,
    load_roi_mask,
)
from neuroclip.data.preprocess import average_by_image
from neuroclip.data.rois import REFERENCE_NSDGENERAL_VOXELS
from neuroclip.data.splits import (
    assert_trials_follow_split,
    build_split_from_design,
    choose_gallery,
    trial_indices_for_images,
)
from neuroclip.eval.reliability import select_voxels_by_reliability
from neuroclip.utils.io import dump_json, load_yaml, resolve_path

LOGGER = logging.getLogger(__name__)


def _session_number(path: Path) -> int:
    import re

    match = re.search(r"session(\d+)", path.name)
    if match is None:
        raise ValueError(f"Cannot parse session number from {path.name}")
    return int(match.group(1))


def _ordered_sessions(directory: Path) -> list[Path]:
    files = sorted(discover_sessions(directory), key=_session_number)
    numbers = [_session_number(path) for path in files]
    expected = list(range(1, len(numbers) + 1))
    if numbers != expected:
        raise ValueError(f"Session files must be contiguous from 1, got {numbers}")
    return files


def _save_matrix(root: Path, name: str, responses: np.ndarray, image_ids: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    np.save(root / f"{name}_X.npy", np.asarray(responses, dtype=np.float32))
    np.save(root / f"{name}_image_ids.npy", np.asarray(image_ids, dtype=np.int64))


def prepare(config_path: Path, rois: list[str] | None = None) -> None:
    cfg = load_yaml(config_path)
    nsd_root = resolve_path(cfg["nsd_root"])
    subject = int(cfg["subject"])
    space = cfg["space"]
    scale = float(cfg.get("beta_scale", 300))
    trials_per_session = int(cfg.get("trials_per_session", 750))
    design = load_expdesign(expdesign_path(nsd_root))
    sessions = _ordered_sessions(
        beta_dir(nsd_root, subject, space, cfg.get("beta_version", "betas_fithrf_GLMdenoise_RR"))
    )
    split, trial_ids, report = build_split_from_design(
        design["subjectim"],
        design["masterordering"],
        subject=subject,
        n_sessions=len(sessions),
        n_val=int(cfg.get("n_val", 300)),
        seed=int(cfg.get("split_seed", 0)),
        min_test_repeats=int(cfg.get("min_test_repeats", 3)),
        trials_per_session=trials_per_session,
    )
    assert_trials_follow_split(trial_ids, split)
    gallery_ids = choose_gallery(
        split.test_ids,
        size=int(cfg.get("gallery_size", 300)),
        seed=int(cfg.get("gallery_seed", 0)),
    )
    subject_dir = resolve_path(cfg["processed_dir"]) / f"subj{subject:02d}"
    subject_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        subject_dir / "split.npz",
        train_ids=split.train_ids,
        val_ids=split.val_ids,
        test_ids=split.test_ids,
        gallery_ids=gallery_ids,
    )
    excluded = report.pop("excluded_shared_ids")
    LOGGER.info(
        "Split images train/val/test = %s/%s/%s (reference 8640/300/1000, delta %+d/%+d/%+d)",
        report["n_train_images"],
        report["n_val_images"],
        report["n_test_images"],
        report["delta_train_images"],
        report["delta_val_images"],
        report["delta_test_images"],
    )

    screening_cfg = cfg.get("voxel_screening", {})
    roi_meta = {}
    selected_rois = list(rois) if rois else list(cfg["rois"])
    for roi_name in selected_rois:
        mask, ctab_status = load_roi_mask(nsd_root, subject, space, roi_name)
        chunks = []
        for session_index, responses in iter_roi_sessions(
            sessions,
            mask,
            scale=scale,
            trials_per_session=trials_per_session,
        ):
            chunks.append(responses)
            LOGGER.info("ROI %s session %s: %s", roi_name, session_index + 1, responses.shape)
        responses = np.concatenate(chunks, axis=0)
        if responses.shape[0] != trial_ids.shape[0]:
            raise RuntimeError(
                f"{roi_name} produced {responses.shape[0]} trials, design has {trial_ids.shape[0]}"
            )
        train_rows = trial_indices_for_images(trial_ids, split.train_ids)
        val_rows = trial_indices_for_images(trial_ids, split.val_ids)
        test_rows = trial_indices_for_images(trial_ids, split.test_ids)
        train_x = responses[train_rows]
        train_image_ids = trial_ids[train_rows]
        val_x, val_image_ids = average_by_image(responses[val_rows], trial_ids[val_rows])
        test_x, test_image_ids = average_by_image(responses[test_rows], trial_ids[test_rows])
        roi_root = subject_dir / "rois" / roi_name
        roi_root.mkdir(parents=True, exist_ok=True)
        screening_summary = {"enabled": False}
        if screening_cfg.get("enabled", False):
            columns, screening_summary = select_voxels_by_reliability(
                train_x,
                train_image_ids,
                top_fraction=float(screening_cfg.get("top_fraction", 0.5)),
                seed=int(screening_cfg.get("seed", 0)),
            )
            screening_summary["enabled"] = True
            train_x = train_x[:, columns]
            val_x = val_x[:, columns]
            test_x = test_x[:, columns]
            np.save(roi_root / "voxel_index.npy", columns)
        _save_matrix(roi_root, "train", train_x, train_image_ids)
        _save_matrix(roi_root, "val", val_x, val_image_ids)
        _save_matrix(roi_root, "test", test_x, test_image_ids)
        n_voxels = int(train_x.shape[1])
        roi_meta[roi_name] = {
            "n_voxels": n_voxels,
            "n_train_trials": int(train_x.shape[0]),
            "n_val_images": int(val_x.shape[0]),
            "n_test_images": int(test_x.shape[0]),
            "ctab_status": ctab_status,
            "voxel_screening": screening_summary,
        }
        if roi_name == "nsdgeneral":
            delta = n_voxels - REFERENCE_NSDGENERAL_VOXELS
            roi_meta[roi_name]["reference_voxels"] = REFERENCE_NSDGENERAL_VOXELS
            roi_meta[roi_name]["delta_voxels"] = int(delta)
            LOGGER.info(
                "nsdgeneral voxels = %s (reference %s, delta %+d)",
                n_voxels,
                REFERENCE_NSDGENERAL_VOXELS,
                delta,
            )

    report["excluded_shared_ids"] = excluded.tolist()
    meta_path = subject_dir / "meta.json"
    if meta_path.is_file():
        import json

        previous = json.loads(meta_path.read_text(encoding="utf-8")).get("rois", {})
        if isinstance(previous, dict):
            previous.update(roi_meta)
            roi_meta = previous
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "subject": subject,
        "space": space,
        "beta_scale": scale,
        "session_zscore": True,
        "train_keeps_repeats": True,
        "val_test_averaged": True,
        "n_sessions": len(sessions),
        "gallery_size": int(gallery_ids.size),
        "split": report,
        "rois": roi_meta,
    }
    dump_json(subject_dir / "meta.json", payload)
    LOGGER.info("Wrote %s", subject_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Prepare NSD betas for CLIP decoding")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument(
        "--rois",
        nargs="+",
        default=None,
        help="ROI names to prepare. Defaults to the rois list in the config.",
    )
    args = parser.parse_args()
    prepare(resolve_path(args.config), rois=args.rois)


if __name__ == "__main__":
    main()
