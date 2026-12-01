"""Bonus B: process new delivery folders automatically.

    python scripts/watch.py                # keep watching data/ (Ctrl-C to stop)
    python scripts/watch.py --once         # one scan, for cron: */5 * * * * cd /app && python scripts/watch.py --once

A folder data/delivery_* is processed once its files have not changed for --settle seconds (default 10),
by running `python main.py <folder>` (one folder at a time, in name order: delivery_2 before
delivery_10). A folder already in the database with the same files is skipped, so restarts and cron
runs never process a delivery twice; a folder whose files were replaced is processed again (the load is
idempotent). If one folder fails, the watcher logs it and carries on; that folder is tried again when its
files change or after --retry-after seconds (a database outage is temporary).

Uses polling from the standard library, so it works the same on macOS, Linux, Docker volumes and
network drives.
"""
from __future__ import annotations

import argparse
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import select  # noqa: E402

from insights import db  # noqa: E402
from insights.extract import files_hash  # noqa: E402

PATTERN = "delivery_*"
CONFIG_ERROR = 2          # main.py: loaded, but no LLM credentials


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} watch: {msg}", flush=True)


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def signature(folder: Path) -> tuple:
    """(name, size, mtime) of every file: changes whenever a file is added, grows or is rewritten."""
    out = []
    for f in sorted(folder.iterdir()):
        if f.is_file():
            st = f.stat()
            out.append((f.name, st.st_size, st.st_mtime_ns))
    return tuple(out)


def run_main(folder: Path, out: Path = ROOT / "output") -> int:
    log(f"processing {folder.name}")
    try:
        cmd = [sys.executable, str(ROOT / "main.py"), str(folder), "--out", str(out)]
        return subprocess.run(cmd, cwd=ROOT, check=False).returncode   # a failure is reported, not raised
    except OSError as e:
        log(f"could not start main.py: {e}")
        return -1


def loaded_in_db(folder: Path, engine=None) -> bool:
    """True when the database already has this folder with exactly these files."""
    engine = engine or db.get_engine()
    with engine.connect() as conn:
        stored = conn.execute(select(db.deliveries.c.files_hash)
                              .where(db.deliveries.c.name == folder.resolve().name)).scalar_one_or_none()
    return stored is not None and stored == files_hash(folder)


@dataclass
class Watcher:
    data_dir: Path
    settle: float = 10.0
    retry_after: float = 300.0
    runner: Callable[[Path], int] = run_main
    is_done: Callable[[Path], bool] = loaded_in_db
    clock: Callable[[], float] = time.time
    seen: dict = field(default_factory=dict)       # folder -> (signature, time first seen unchanged)
    done: dict = field(default_factory=dict)       # folder -> signature processed (or already in the DB)
    failed: dict = field(default_factory=dict)     # folder -> (signature, time of failure)

    def folders(self) -> list[Path]:
        if not self.data_dir.is_dir():
            return []
        return sorted((p for p in self.data_dir.glob(PATTERN) if p.is_dir()), key=natural_key)

    def ready(self, folder: Path, sig: tuple, once: bool) -> bool:
        now = self.clock()
        if not (folder / "comments.csv").exists():
            return False                                    # still being copied
        if once:                                            # no memory between cron runs: use file times
            newest = max((m for _, _, m in sig), default=0) / 1e9
            return now - newest >= self.settle
        prev = self.seen.get(folder)
        if prev is None or prev[0] != sig:
            self.seen[folder] = (sig, now)
            return False
        return now - prev[1] >= self.settle

    def tick(self, once: bool = False, stop: Callable[[], bool] = lambda: False) -> dict[str, int]:
        """One scan; returns {folder name: exit code} for every folder processed."""
        results = {}
        for folder in self.folders():
            if stop():
                break
            try:
                sig = signature(folder)
            except OSError:
                continue                                    # folder vanished mid-scan
            if self.done.get(folder) == sig:
                continue
            fail = self.failed.get(folder)
            if fail and fail[0] == sig and self.clock() - fail[1] < self.retry_after:
                continue
            if not self.ready(folder, sig, once):
                continue
            try:
                if self.is_done(folder):
                    self.done[folder] = sig
                    continue
            except Exception as e:  # noqa: BLE001 - database not reachable yet: try again next scan
                log(f"cannot check {folder.name} in the database ({type(e).__name__}: {e}); retrying later")
                continue
            try:
                code = self.runner(folder)
            except Exception as e:  # noqa: BLE001 - one bad folder must not stop the watcher
                log(f"{folder.name}: crashed: {type(e).__name__}: {e}")
                code = -1
            results[folder.name] = code
            if code in (0, CONFIG_ERROR):
                log(f"{folder.name}: done" if code == 0 else
                    f"{folder.name}: loaded, but not classified (no LLM key?); pending texts run with the next delivery")
                self.done[folder] = sig
                self.failed.pop(folder, None)
            else:
                log(f"{folder.name}: failed (exit {code}); retried when its files change or in {self.retry_after:.0f} s")
                self.failed[folder] = (sig, self.clock())
        return results


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Process new data/delivery_* folders automatically.")
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="folder to watch (default: data/)")
    ap.add_argument("--settle", type=float, default=10.0, help="seconds without file changes before processing")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between scans")
    ap.add_argument("--retry-after", type=float, default=300.0, help="seconds before a failed folder is retried")
    ap.add_argument("--out", type=Path, default=ROOT / "output", help="where main.py writes the CSV and report")
    ap.add_argument("--once", action="store_true", help="scan once and exit (for cron)")
    args = ap.parse_args(argv)

    engine = db.get_engine()
    for attempt in range(30):                               # the database container may still be starting
        try:
            db.init_db(engine)
            break
        except Exception as e:  # noqa: BLE001
            if args.once or attempt == 29:
                log(f"database not reachable: {type(e).__name__}: {e}")
                return 1
            log("waiting for the database...")
            time.sleep(2)

    watcher = Watcher(args.data, args.settle, args.retry_after, runner=lambda f: run_main(f, args.out),
                      is_done=lambda f: loaded_in_db(f, engine))
    if args.once:
        results = watcher.tick(once=True)
        if not results:
            log("nothing new")
        return 1 if any(code not in (0, CONFIG_ERROR) for code in results.values()) else 0

    stopping = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.append(True))
    log(f"watching {args.data} for {PATTERN} (settle {args.settle:.0f} s, scan every {args.interval:.0f} s)")
    while not stopping:
        watcher.tick(stop=lambda: bool(stopping))
        deadline = time.monotonic() + args.interval
        while not stopping and time.monotonic() < deadline:
            time.sleep(0.2)
    log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
