"""Download one NSD subject's beta sessions and ROI volumes."""

from __future__ import annotations

import argparse
import logging
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://natural-scenes-dataset.s3.amazonaws.com"
LOGGER = logging.getLogger(__name__)
_ATTEMPTS = 40


def _curl(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["curl.exe", "--ssl-no-revoke", "--noproxy", "*", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _pause(attempt: int) -> None:
    time.sleep(min(30, 2 ** min(attempt, 5)))


def _remote_size(url: str) -> int:
    last_error = "no response"
    for attempt in range(1, _ATTEMPTS + 1):
        result = _curl(["-sI", "-L", "--fail", "--connect-timeout", "30", "--retry", "3", "--retry-all-errors", url])
        length = None
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if line.lower().startswith("content-length:"):
                    length = int(line.split(":", 1)[1].strip())
            if length is not None and length > 0:
                return length
            last_error = "missing Content-Length"
        else:
            last_error = (result.stderr or result.stdout or "HEAD failed").strip()
        LOGGER.warning("HEAD failed for %s (%s); attempt %s", url, last_error[-300:], attempt)
        _pause(attempt)
    raise RuntimeError(f"HEAD {url} failed: {last_error}")


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = _remote_size(url)
    if dest.is_file() and dest.stat().st_size == expected:
        LOGGER.info("Reusing %s (%s bytes)", dest.name, expected)
        return
    if dest.is_file() and dest.stat().st_size > expected:
        dest.unlink()
    last_error = "not started"
    for attempt in range(1, _ATTEMPTS + 1):
        have = dest.stat().st_size if dest.is_file() else 0
        LOGGER.info("Downloading %s attempt %s (%s/%s bytes)", dest.name, attempt, have, expected)
        result = _curl(
            [
                "-sS",
                "-L",
                "--fail",
                "--connect-timeout",
                "30",
                "--retry",
                "5",
                "--retry-all-errors",
                "--retry-delay",
                "2",
                "--speed-limit",
                "10240",
                "--speed-time",
                "90",
                "-C",
                "-",
                "-o",
                str(dest),
                url,
            ]
        )
        got = dest.stat().st_size if dest.is_file() else 0
        if result.returncode == 0 and got == expected:
            LOGGER.info("Wrote %s (%s bytes)", dest.name, got)
            return
        last_error = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        LOGGER.warning("Stopped %s at %s/%s: %s", dest.name, got, expected, last_error[-400:])
        if got > expected and dest.is_file():
            dest.unlink()
        _pause(attempt)
    raise RuntimeError(f"Download failed for {url}: {last_error}")


def download_subject(subject: int, n_sessions: int) -> None:
    tag = f"subj{int(subject):02d}"
    beta_dir = (
        ROOT
        / "data"
        / "nsd"
        / "nsddata_betas"
        / "ppdata"
        / tag
        / "func1pt8mm"
        / "betas_fithrf_GLMdenoise_RR"
    )
    for session in range(1, n_sessions + 1):
        name = f"betas_session{session:02d}.nii.gz"
        url = (
            f"{BASE}/nsddata_betas/ppdata/{tag}/func1pt8mm/"
            f"betas_fithrf_GLMdenoise_RR/{name}"
        )
        _fetch(url, beta_dir / name)
    roi_dir = ROOT / "data" / "nsd" / "nsddata" / "ppdata" / tag / "func1pt8mm" / "roi"
    for name in ("nsdgeneral.nii.gz", "prf-visualrois.nii.gz", "streams.nii.gz"):
        _fetch(f"{BASE}/nsddata/ppdata/{tag}/func1pt8mm/roi/{name}", roi_dir / name)
    label_dir = ROOT / "data" / "nsd" / "nsddata" / "freesurfer" / tag / "label"
    for name in ("prf-visualrois.mgz.ctab", "streams.mgz.ctab"):
        _fetch(f"{BASE}/nsddata/freesurfer/{tag}/label/{name}", label_dir / name)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Download NSD betas and ROI volumes")
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--sessions", type=int, default=40)
    args = parser.parse_args()
    download_subject(args.subject, args.sessions)


if __name__ == "__main__":
    main()
