"""Volume ROI masks, FreeSurfer ctab checks, and voxel-count matching."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

REFERENCE_NSDGENERAL_VOXELS = 15724

ROI_SPECS: dict[str, dict] = {
    "early_v1v3": {
        "volume": "prf-visualrois.nii.gz",
        "labels": (1, 2, 3, 4, 5, 6),
        "ctab": "prf-visualrois.mgz.ctab",
        "names": {1: "V1v", 2: "V1d", 3: "V2v", 4: "V2d", 5: "V3v", 6: "V3d"},
    },
    "midventral": {
        "volume": "streams.nii.gz",
        "labels": (2,),
        "ctab": "streams.mgz.ctab",
        "names": {2: "midventral"},
    },
    "ventral": {
        "volume": "streams.nii.gz",
        "labels": (5,),
        "ctab": "streams.mgz.ctab",
        "names": {5: "ventral"},
    },
    "nsdgeneral": {
        "volume": "nsdgeneral.nii.gz",
        "labels": (1,),
        "ctab": None,
        "names": {1: "nsdgeneral"},
    },
}

_CTAB_LINE = re.compile(r"^\s*(-?\d+)\s+(\S+)")


def roi_mask(volume: np.ndarray, labels: list[int] | tuple[int, ...]) -> np.ndarray:
    """Boolean mask for voxels whose integer label is in ``labels``."""
    data = np.asarray(volume)
    wanted = np.asarray(list(labels), dtype=np.int64)
    return np.isin(data.astype(np.int64, copy=False), wanted)


def read_ctab(path: str | Path) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = _CTAB_LINE.match(line)
        if match is None:
            continue
        mapping[int(match.group(1))] = match.group(2)
    return mapping


def verify_ctab(path: str | Path, expected: dict[int, str]) -> str:
    """Return ``ok`` or ``missing``. Raise if a present ctab disagrees."""
    destination = Path(path)
    if not destination.is_file():
        return "missing"
    found = read_ctab(destination)
    mismatches = []
    for label, name in expected.items():
        got = found.get(int(label))
        if got != name:
            mismatches.append(f"{label}: expected {name!r}, found {got!r}")
    if mismatches:
        raise ValueError(f"{destination} does not match expected labels: " + "; ".join(mismatches))
    return "ok"


def match_voxel_count(
    n_voxels: dict[str, int],
    n_repeats: int,
    base_seed: int,
) -> dict[str, list[np.ndarray]]:
    """Sample ``V_min`` columns without replacement for each ROI, ``n_repeats`` times.

    The smallest ROI keeps every voxel on every repeat.
    """
    if not n_voxels:
        raise ValueError("n_voxels is empty")
    vmin = min(int(count) for count in n_voxels.values())
    if vmin < 1:
        raise ValueError("each ROI must have at least one voxel")
    draws: dict[str, list[np.ndarray]] = {}
    for name, count in n_voxels.items():
        width = int(count)
        repeats: list[np.ndarray] = []
        for repeat in range(n_repeats):
            if width == vmin:
                repeats.append(np.arange(width, dtype=np.int64))
                continue
            rng = np.random.default_rng(_stable_seed(base_seed, name, repeat))
            chosen = rng.choice(width, size=vmin, replace=False)
            repeats.append(np.sort(chosen.astype(np.int64, copy=False)))
        draws[name] = repeats
    return draws


def _stable_seed(base_seed: int, name: str, repeat: int) -> int:
    payload = f"{int(base_seed)}:{name}:{int(repeat)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**32)
