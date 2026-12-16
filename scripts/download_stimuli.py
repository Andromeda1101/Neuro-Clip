"""Download the official 73k-image NSD stimulus HDF5 as a detached worker.

The live ``nsd_stimuli.hdf5`` path used by ``neuroclip.data.nsd.stimuli_path``
is not overwritten until the full object is on disk. Bytes land in
``nsd_stimuli.hdf5.part`` so a compact subset can keep serving CLIP until
the swap.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuroclip.data.nsd import (  # noqa: E402
    OFFICIAL_STIMULI_BYTES,
    stimuli_part_path,
    stimuli_path,
)
from neuroclip.utils.io import load_yaml, resolve_path  # noqa: E402

STIMULI_URL = (
    "https://natural-scenes-dataset.s3.us-east-2.amazonaws.com/"
    "nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5"
)


def _paths(config: str) -> tuple[Path, Path, Path, Path]:
    cfg = load_yaml(resolve_path(config))
    nsd_root = resolve_path(cfg["nsd_root"])
    dest = stimuli_path(nsd_root)
    part = stimuli_part_path(nsd_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    log = dest.with_name("download_stimuli.log")
    pid_path = dest.with_name("download_stimuli.pid")
    return dest, part, log, pid_path


def _pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        # os.kill(pid, 0) on Windows calls TerminateProcess. Query only.
        process_query_limited = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(process_query_limited, False, int(pid))
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_pid(pid_path: Path) -> int | None:
    if not pid_path.is_file():
        return None
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return None
    return pid if _pid_running(pid) else None


def _log(log: Path, message: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    with log.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _complete(dest: Path) -> bool:
    return dest.is_file() and dest.stat().st_size == OFFICIAL_STIMULI_BYTES


def spawn_daemon(config: str) -> int:
    dest, part, log, pid_path = _paths(config)
    live = _read_pid(pid_path)
    if live is not None:
        print(f"download already running pid={live} part={part}")
        return live
    if _complete(dest):
        print(f"already complete {dest} ({dest.stat().st_size} bytes)")
        return 0

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = log.open("a", encoding="utf-8")
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--config", config]
    proc = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=handle,
        stderr=subprocess.STDOUT,
        close_fds=True,
        creationflags=creationflags,
        start_new_session=os.name != "nt",
    )
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    print(f"started pid={proc.pid} log={log} part={part}")
    return proc.pid


def _curl_download(part: Path, log: Path) -> None:
    curl = "curl.exe" if os.name == "nt" else "curl"
    command = [
        curl,
        "-fL",
        "--retry",
        "50",
        "--retry-delay",
        "5",
        "--retry-all-errors",
        "-C",
        "-",
        "--progress-bar",
        "-o",
        str(part),
        STIMULI_URL,
    ]
    _log(log, "curl " + " ".join(command[1:]))
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"curl exited {completed.returncode}")


def _swap_into_place(dest: Path, part: Path, log: Path) -> None:
    size = part.stat().st_size
    if size != OFFICIAL_STIMULI_BYTES:
        raise RuntimeError(f"downloaded {size} bytes, expected {OFFICIAL_STIMULI_BYTES}")
    if dest.is_file() and dest.stat().st_size != OFFICIAL_STIMULI_BYTES:
        backup = dest.with_name("nsd_stimuli.subset.hdf5")
        if backup.exists():
            backup.unlink()
        dest.replace(backup)
        _log(log, f"moved subset aside -> {backup}")
    os.replace(part, dest)
    _log(log, f"installed official stimuli {dest} ({dest.stat().st_size} bytes)")


def worker(config: str) -> None:
    dest, part, log, pid_path = _paths(config)
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    _log(log, f"worker pid={os.getpid()} dest={dest}")
    try:
        if _complete(dest):
            _log(log, "destination already complete")
            return
        _curl_download(part, log)
        _swap_into_place(dest, part, log)
    except Exception as exc:
        _log(log, f"FAILED {type(exc).__name__}: {exc}")
        raise
    finally:
        if pid_path.is_file():
            try:
                if int(pid_path.read_text(encoding="utf-8").strip()) == os.getpid():
                    pid_path.unlink()
            except ValueError:
                pass


def status(config: str) -> None:
    dest, part, log, pid_path = _paths(config)
    live = _read_pid(pid_path)
    dest_size = dest.stat().st_size if dest.is_file() else 0
    part_size = part.stat().st_size if part.is_file() else 0
    print(f"dest={dest} bytes={dest_size} complete={dest_size == OFFICIAL_STIMULI_BYTES}")
    print(f"part={part} bytes={part_size} frac={part_size / OFFICIAL_STIMULI_BYTES:.4f}")
    print(f"pid={live} log={log}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official nsd_stimuli.hdf5")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--daemon", action="store_true", default=True)
    args = parser.parse_args()
    if args.worker:
        worker(args.config)
        return
    if args.status:
        status(args.config)
        return
    spawn_daemon(args.config)


if __name__ == "__main__":
    main()
