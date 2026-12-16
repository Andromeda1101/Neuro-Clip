"""Paths and loaders for the official NSD directory layout."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from neuroclip.data.preprocess import session_zscore
from neuroclip.data.rois import ROI_SPECS, roi_mask, verify_ctab

SESSION_RE = re.compile(r"betas_session(\d+)\.nii\.gz$", re.IGNORECASE)
OFFICIAL_STIMULI_BYTES = 39_556_877_048
STIMULI_RELATIVE = Path("nsddata_stimuli") / "stimuli" / "nsd" / "nsd_stimuli.hdf5"


def subject_tag(subject: int) -> str:
    return f"subj{int(subject):02d}"


def expdesign_path(nsd_root: str | Path) -> Path:
    return Path(nsd_root) / "nsddata" / "experiments" / "nsd" / "nsd_expdesign.mat"


def stimuli_path(nsd_root: str | Path) -> Path:
    """Official 73,000-image ``imgBrick`` HDF5, not a session subset."""
    return Path(nsd_root) / STIMULI_RELATIVE


def stimuli_part_path(nsd_root: str | Path) -> Path:
    return stimuli_path(nsd_root).with_name("nsd_stimuli.hdf5.part")


def beta_dir(nsd_root: str | Path, subject: int, space: str, beta_version: str) -> Path:
    return (
        Path(nsd_root)
        / "nsddata_betas"
        / "ppdata"
        / subject_tag(subject)
        / space
        / beta_version
    )


def roi_volume_path(nsd_root: str | Path, subject: int, space: str, filename: str) -> Path:
    return Path(nsd_root) / "nsddata" / "ppdata" / subject_tag(subject) / space / "roi" / filename


def ctab_path(nsd_root: str | Path, subject: int, filename: str) -> Path:
    return Path(nsd_root) / "nsddata" / "freesurfer" / subject_tag(subject) / "label" / filename


def discover_sessions(directory: str | Path) -> list[Path]:
    root = Path(directory)
    files = [path for path in root.glob("betas_session*.nii.gz") if SESSION_RE.search(path.name)]
    return sorted(files, key=lambda path: int(SESSION_RE.search(path.name).group(1)))


def load_expdesign(path: str | Path) -> dict[str, np.ndarray]:
    payload = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    if "subjectim" not in payload or "masterordering" not in payload:
        raise KeyError(f"{path} must contain subjectim and masterordering")
    return {
        "subjectim": np.asarray(payload["subjectim"], dtype=np.int64),
        "masterordering": np.asarray(payload["masterordering"], dtype=np.int64).reshape(-1),
    }


def apply_volume_mask(volume: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Take ``(X, Y, Z, trials)`` to ``(trials, voxels)`` with C-order voxel columns."""
    data = np.asarray(volume)
    binary = np.asarray(mask, dtype=bool)
    if data.ndim != 4:
        raise ValueError(f"Expected a 4D volume (X, Y, Z, trials), got {data.shape}")
    if binary.shape != data.shape[:3]:
        raise ValueError(f"mask shape {binary.shape} does not match volume {data.shape[:3]}")
    return np.asarray(data[binary], dtype=np.float32).T


def _header_slope(image) -> float:
    raw = image.header.get("scl_slope", 1)
    values = np.asanyarray(raw).reshape(-1)
    if values.size == 0:
        return 1.0
    value = float(values[0])
    # Unused NIfTI slopes are stored as NaN; that is not a second scale factor.
    if not np.isfinite(value):
        return 1.0
    return value


def load_beta_session(path: str | Path, mask: np.ndarray, scale: float, trials_per_session: int) -> np.ndarray:
    import nibabel as nib

    image = nib.load(str(path))
    slope = _header_slope(image)
    if slope not in (0.0, 1.0):
        raise RuntimeError(
            f"{path} has scl_slope={slope}; refusing to scale twice. "
            "Read the NIfTI raw values and divide by beta_scale only."
        )
    raw = np.asanyarray(image.dataobj)
    if raw.ndim != 4 or raw.shape[3] != int(trials_per_session):
        raise ValueError(f"{path} has shape {raw.shape}, expected last axis {trials_per_session}")
    responses = apply_volume_mask(raw, mask) / float(scale)
    return session_zscore(responses)


def iter_roi_sessions(
    sessions: list[Path],
    mask: np.ndarray,
    scale: float,
    trials_per_session: int,
):
    """Yield ``(session_index, z-scored trials x voxels)`` in file order."""
    binary = np.asarray(mask, dtype=bool)
    for session_index, path in enumerate(sessions):
        yield session_index, load_beta_session(path, binary, scale, trials_per_session)


def load_roi_mask(
    nsd_root: str | Path,
    subject: int,
    space: str,
    roi_name: str,
) -> tuple[np.ndarray, str]:
    if roi_name not in ROI_SPECS:
        raise KeyError(f"Unknown ROI {roi_name!r}. Known: {sorted(ROI_SPECS)}")
    spec = ROI_SPECS[roi_name]
    import nibabel as nib

    volume_path = roi_volume_path(nsd_root, subject, space, spec["volume"])
    volume = np.asanyarray(nib.load(str(volume_path)).dataobj)
    if spec["ctab"] is None:
        status = "missing"
    else:
        status = verify_ctab(ctab_path(nsd_root, subject, spec["ctab"]), spec["names"])
    return roi_mask(volume, spec["labels"]), status
