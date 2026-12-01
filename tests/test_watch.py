"""scripts/watch.py with a fake clock and a fake runner (no subprocess), plus one real --once run."""
import os
import shutil
from pathlib import Path

from sqlalchemy import func, select

from conftest import ROOT, load_script
from insights import db

watch = load_script("watch")


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def make_folder(data, name, text="a"):
    folder = data / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comments.csv").write_text(text)
    return folder


def watcher(data, clock, runner=None, done=lambda f: False, **kw):
    calls = []

    def record(folder):
        calls.append(folder.name)
        return runner(folder) if runner else 0

    w = watch.Watcher(data, settle=10, retry_after=300, runner=record, is_done=done, clock=clock, **kw)
    return w, calls


def test_waits_until_files_stop_changing(tmp_path):
    clock = Clock()
    folder = make_folder(tmp_path, "delivery_3")
    w, calls = watcher(tmp_path, clock)
    w.tick()
    clock.now += 9
    w.tick()
    assert calls == []                                   # 9 s unchanged: not yet
    (folder / "comments.csv").write_text("a, more")      # still being copied
    os.utime(folder / "comments.csv", ns=(1, 1))
    clock.now += 5
    w.tick()
    assert calls == []                                   # changed: the 10 s start again
    clock.now += 10
    assert w.tick() == {"delivery_3": 0}
    clock.now += 100
    w.tick()
    assert calls == ["delivery_3"]                       # processed once


def test_needs_comments_csv_and_ignores_other_folders(tmp_path):
    clock = Clock()
    (tmp_path / "delivery_1").mkdir()                    # no comments.csv yet
    make_folder(tmp_path, "archive")
    (tmp_path / "delivery_9.csv").write_text("x")        # a file, not a folder
    w, calls = watcher(tmp_path, clock)
    w.tick()
    clock.now += 60
    w.tick()
    assert calls == []


def test_natural_order_and_skip_already_loaded(tmp_path):
    clock = Clock()
    for name in ("delivery_10", "delivery_2", "delivery_1"):
        make_folder(tmp_path, name)
    w, calls = watcher(tmp_path, clock, done=lambda f: f.name == "delivery_1")
    w.tick()
    clock.now += 10
    w.tick()
    assert calls == ["delivery_2", "delivery_10"]


def test_one_failure_does_not_stop_the_others_and_is_retried(tmp_path):
    clock = Clock()
    bad = make_folder(tmp_path, "delivery_1")
    make_folder(tmp_path, "delivery_2")

    def runner(folder):
        if folder.name == "delivery_1":
            raise RuntimeError("boom")
        return 0

    w, calls = watcher(tmp_path, clock, runner)
    w.tick()
    clock.now += 10
    assert w.tick() == {"delivery_1": -1, "delivery_2": 0}
    clock.now += 60
    w.tick()
    assert calls == ["delivery_1", "delivery_2"]         # not retried while unchanged...
    clock.now += 300
    w.tick()
    assert calls == ["delivery_1", "delivery_2", "delivery_1"]    # ...until --retry-after

    (bad / "comments.csv").write_text("fixed export")    # or when its files change
    os.utime(bad / "comments.csv", ns=(2, 2))
    w.tick()
    clock.now += 10
    w.tick()
    assert calls[-1] == "delivery_1" and len(calls) == 4


def test_config_error_counts_as_loaded(tmp_path):
    clock = Clock()
    make_folder(tmp_path, "delivery_1")
    w, calls = watcher(tmp_path, clock, runner=lambda f: 2)
    w.tick()
    clock.now += 10
    w.tick()
    clock.now += 1000
    w.tick()
    assert calls == ["delivery_1"]


def test_database_down_means_try_again_later(tmp_path):
    clock = Clock()
    make_folder(tmp_path, "delivery_1")
    state = {"up": False}

    def done(folder):
        if not state["up"]:
            raise ConnectionError("db starting")
        return False

    w, calls = watcher(tmp_path, clock, done=done)
    w.tick()
    clock.now += 10
    w.tick()
    assert calls == []
    state["up"] = True
    w.tick()
    assert calls == ["delivery_1"]


def test_once_uses_file_times(tmp_path):
    folder = make_folder(tmp_path, "delivery_1")
    mtime = (folder / "comments.csv").stat().st_mtime
    w, calls = watcher(tmp_path, Clock(mtime + 3))
    assert w.tick(once=True) == {}                       # written 3 s ago: next cron run
    w, calls = watcher(tmp_path, Clock(mtime + 11))
    assert w.tick(once=True) == {"delivery_1": 0}


def test_loaded_in_db_compares_the_files(tmp_path):
    engine = db.get_engine(f"sqlite:///{tmp_path}/t.db")
    db.init_db(engine)
    folder = make_folder(tmp_path / "data", "delivery_1", "comment_id,comment_text\n")
    assert not watch.loaded_in_db(folder, engine)
    from insights.extract import files_hash
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    with engine.begin() as conn:
        conn.execute(db.deliveries.insert().values(name="delivery_1", folder=str(folder), files_hash=files_hash(folder),
                                                   first_loaded_at=now, last_loaded_at=now))
    assert watch.loaded_in_db(folder, engine)
    (folder / "comments.csv").write_text("comment_id,comment_text\nCMT-1,neu\n")
    assert not watch.loaded_in_db(folder, engine)        # replaced files: process again


def test_real_once_run_processes_new_folders_once(tmp_path, monkeypatch):
    data = tmp_path / "data"
    shutil.copytree(ROOT / "data" / "delivery_2", data / "delivery_2")
    old = 1_600_000_000
    for f in (data / "delivery_2").iterdir():
        os.utime(f, (old, old))
    url = f"sqlite:///{tmp_path}/w.db"
    env = {"DATABASE_URL": url, "OPENFDA_OFFLINE": "1", "LLM_PROVIDER": "offline"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    out = tmp_path / "output"
    assert watch.main(["--data", str(data), "--out", str(out), "--once"]) == 0
    assert (out / "report.html").exists() and (out / "classified_comments.csv").exists()
    engine = db.get_engine(url)
    with engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(db.deliveries)).scalar_one() == 1
        comments = conn.execute(select(func.count()).select_from(db.comments)).scalar_one()
    assert comments > 0

    calls = []
    monkeypatch.setattr(watch, "run_main", lambda f, out: calls.append(f) or 0)
    assert watch.main(["--data", str(data), "--out", str(out), "--once"]) == 0
    assert calls == []                                   # already in the database

    shutil.copytree(data / "delivery_2", data / "delivery_3")
    for f in (data / "delivery_3").iterdir():
        os.utime(f, (old, old))
    assert watch.main(["--data", str(data), "--out", str(out), "--once"]) == 0
    assert [f.name for f in calls] == ["delivery_3"]     # only the new one
