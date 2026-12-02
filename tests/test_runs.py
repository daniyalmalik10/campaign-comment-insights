"""The runs table: every main.py run is recorded with its numbers, whatever way it ends."""
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import select

import main
from conftest import engine_url, make_engine
from insights import classify, db, openfda
from insights.classify import ConfigError, OfflineProvider
from test_classify import comment, write_delivery


@pytest.fixture
def setup(tmp_path, monkeypatch):
    engine = make_engine(tmp_path)
    monkeypatch.setenv("DATABASE_URL", engine_url(engine))
    monkeypatch.setenv("OPENFDA_OFFLINE", "1")
    monkeypatch.setattr(openfda, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("no network in tests")))
    monkeypatch.setattr(classify, "make_provider", lambda name=None: OfflineProvider())
    folder = write_delivery(tmp_path / "delivery_1", [comment("CMT-1", "Mir ist schwindelig"),
                                                      comment("CMT-2", "Hilft super")])
    return engine, folder, tmp_path / "out"


def runs(engine):
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(select(db.runs).order_by(db.runs.c.run_id)).mappings()]


def test_a_delivery_run_is_recorded_and_shown_in_its_own_report(setup):
    engine, folder, out = setup
    assert main.main([str(folder), "--out", str(out)]) == 0
    [run] = runs(engine)
    stats = json.loads(run["stats"])
    assert run["exit_code"] == 0 and run["delivery_id"] == 1 and run["model"] == "offline-keywords"
    assert run["command"] == f"main.py {folder} --out {out}"
    assert run["finished_at"] >= run["started_at"]
    assert stats["load"]["delivery_id"] == 1 and stats["classification"]["sent"] == 2
    assert stats["outputs"] == {"rows": 2, "flagged": 1, "review": 1}
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Run history" in html and f"main.py {folder}" in html        # the run lists itself


def test_report_only_and_a_rerun_add_one_row_each(setup):
    engine, folder, out = setup
    main.main([str(folder), "--out", str(out)])
    main.main([str(folder), "--out", str(out)])
    main.main(["--report-only", "--out", str(out)])
    rows = runs(engine)
    assert [r["exit_code"] for r in rows] == [0, 0, 0]
    assert json.loads(rows[1]["stats"])["classification"]["pending"] == 0   # a re-run sends nothing
    assert "classification" not in json.loads(rows[2]["stats"])


def test_a_failed_load_is_recorded(setup, tmp_path):
    engine, _, out = setup
    assert main.main([str(tmp_path / "missing"), "--out", str(out)]) == 1
    [run] = runs(engine)
    assert run["exit_code"] == 1 and run["delivery_id"] is None and json.loads(run["stats"])["error"]


def test_no_llm_is_recorded_with_exit_code_2(setup, monkeypatch):
    engine, folder, out = setup
    def no_llm(name=None):
        raise ConfigError("no LLM available")
    monkeypatch.setattr(classify, "make_provider", no_llm)
    assert main.main([str(folder), "--out", str(out)]) == 2
    [run] = runs(engine)
    assert run["exit_code"] == 2 and json.loads(run["stats"])["error"] == "no LLM available"


def test_ctrl_c_during_classification_is_recorded_with_its_stats(setup, monkeypatch):
    engine, folder, out = setup
    def interrupted(*args, **kwargs):
        raise classify.Interrupted({"pending": 2, "sent": 1, "ok": 1})
    monkeypatch.setattr(classify, "run", interrupted)
    assert main.main([str(folder), "--out", str(out)]) == 130
    [run] = runs(engine)
    assert run["exit_code"] == 130 and json.loads(run["stats"])["classification"]["ok"] == 1


def test_ctrl_c_during_the_load_is_still_recorded(setup, monkeypatch):
    engine, folder, out = setup
    def ctrl_c(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(main, "load_delivery", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        main.main([str(folder), "--out", str(out)])
    assert [r["exit_code"] for r in runs(engine)] == [130]


def test_a_broken_run_history_never_hides_the_result(setup, monkeypatch, capsys):
    engine, folder, out = setup
    def broken(*args, **kwargs):
        raise ValueError("cannot encode")
    monkeypatch.setattr(main, "json", SimpleNamespace(dumps=broken))   # any error while saving the run
    assert main.main([str(folder), "--out", str(out)]) == 0
    assert "run history not saved" in capsys.readouterr().err
