"""ChainProvider (--llm auto): Gemini first, Ollama for whatever Gemini cannot do. Fake sessions, no network."""
import pytest

import main
from insights import classify
from insights.classify import ChainProvider, ConfigError, run
from test_classify import by_comment, comment, label
from test_gemini import FakeResponse, FakeSession, FakeTime, answer, daily_quota, error, gemini
from test_gemini import ok_all as gemini_ok
from test_ollama import MODEL as OLLAMA_API_MODEL
from test_ollama import OllamaSession, chat, ollama
from test_ollama import ok_all as ollama_ok

GEMINI_MODEL = "gemini-3.5-flash"
OLLAMA_MODEL = f"ollama/{OLLAMA_API_MODEL}"         # as stored with each label
OVERLOADED = error(503, "UNAVAILABLE", "This model is currently experiencing high demand.")


def chain(gemini_session, ollama_session, t=None, gemini_batch=80, ollama_batch=None):
    return ChainProvider([gemini(gemini_session, fake_time=t or FakeTime(), batch_size=gemini_batch),
                          ollama(ollama_session, batch_size=ollama_batch)])


def many(n):
    return [comment(f"CMT-{i}", f"Kommentar Nummer {i}") for i in range(1, n + 1)]


def test_503_falls_back_to_ollama_then_paused_gemini_is_skipped(engine, load, capsys):
    load("d1", many(100))                                   # Gemini batches: 80 + 20
    g, o = FakeSession(OVERLOADED), OllamaSession(ollama_ok)
    p = chain(g, o)
    stats = run(engine, p, concurrency=1)

    assert len(g.calls) == 3                                # 1 try + 2 retries for batch 1; batch 2: no request
    assert p.providers[0].paused()
    assert [len(c["items"]) for c in o.calls] == [1] * 100  # 80 + 20, one text per Ollama request
    assert stats["ok"] == 100 and stats.get("failed", 0) == 0
    assert stats["fallback_from_gemini"] == 80 and stats["skipped_gemini"] == 20
    assert stats["by_model"] == {OLLAMA_MODEL: 100}
    rows = by_comment(engine)
    assert {(r["provider"], r["model"], r["status"]) for r in rows.values()} == {("ollama", OLLAMA_MODEL, "ok")}

    main.print_classification(p, stats)
    out = capsys.readouterr().out
    assert f"labelled by: {OLLAMA_MODEL} (100 texts)" in out and "gemini paused or out of quota: 20 texts" in out


def test_paused_gemini_gets_no_request(engine, load):
    load("d1", many(5))
    g, o = FakeSession(gemini_ok), OllamaSession(ollama_ok)
    p = chain(g, o)
    p.providers[0]._start_cooldown()
    assert run(engine, p)["ok"] == 5
    assert g.calls == [] and len(o.calls) == 5


def test_working_gemini_does_everything_and_labels_are_tagged(engine, load):
    load("d1", many(30))
    g, o = FakeSession(gemini_ok), OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o))
    assert stats["by_model"] == {GEMINI_MODEL: 30} and o.calls == [] and len(g.calls) == 1
    assert {(r["provider"], r["model"]) for r in by_comment(engine).values()} == {("gemini", GEMINI_MODEL)}


def test_daily_quota_switches_gemini_off_without_stopping_the_run(engine, load):
    load("d1", many(100))
    g, o = FakeSession(gemini_ok, daily_quota()), OllamaSession(ollama_ok)
    p = chain(g, o, gemini_batch=25)
    stats = run(engine, p, concurrency=1)
    assert len(g.calls) == 2                                # one ok, one 429; then Gemini is off
    assert p.providers[0].quota_exhausted.is_set()
    assert stats["ok"] == 100 and "quota_stopped" not in stats
    assert stats["by_model"] == {GEMINI_MODEL: 25, OLLAMA_MODEL: 75}


def test_text_missing_from_geminis_answer_goes_to_ollama(engine, load):
    load("d1", many(3))
    g = FakeSession(lambda items: FakeResponse(200, gemini_ok(items[:2])._data))   # answers only 2 of 3
    o = OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o))
    rows = by_comment(engine)
    assert stats["ok"] == 3 and len(o.sent) == 1
    assert rows["CMT-000003"]["model"] == OLLAMA_MODEL and rows["CMT-000001"]["model"] == GEMINI_MODEL


def test_when_every_provider_fails_the_texts_are_flagged_and_retried(engine, load):
    load("d1", many(12))
    g, o = FakeSession(OVERLOADED), OllamaSession(FakeResponse(500, {"error": "llama runner crashed"}))
    stats = run(engine, chain(g, o))
    rows = by_comment(engine)
    assert stats["failed"] == stats["flagged"] == 12 and stats.get("ok", 0) == 0
    assert all(r["status"] == "failed" and r["side_effect_flag"] and r["topic"] == "side_effect"
               and r["reason"].startswith("Classification failed") and r["provider"] == "ollama" for r in rows.values())

    o2 = OllamaSession(ollama_ok)                           # next run: Ollama works again
    t = FakeTime()
    p2 = chain(FakeSession(OVERLOADED), o2, t=t)
    p2.providers[0]._start_cooldown()
    assert run(engine, p2)["ok"] == 12 and len(o2.sent) == 12


def test_gemini_config_error_stops_the_chain(engine, load):
    load("d1", many(3))
    o = OllamaSession(ollama_ok)
    with pytest.raises(ConfigError, match="403"):
        run(engine, chain(FakeSession(error(403, "PERMISSION_DENIED", "API key not valid")), o))
    assert o.calls == []


def test_ollama_answer_is_validated_like_geminis(engine, load):
    load("d1", many(2))
    o = OllamaSession(lambda items: chat([label(items[0]["id"]), dict(label(items[1]["id"]), sentiment="angry")]))
    stats = run(engine, chain(FakeSession(OVERLOADED), o, ollama_batch=2))
    rows = by_comment(engine)
    assert stats["ok"] == 1 and stats["failed"] == 1 and "sentiment" in rows["CMT-000002"]["error"]


def test_gemini_answer_under_an_unknown_id_goes_to_ollama(engine, load):
    load("d1", many(3))
    def mixed_up(items):                                    # third answer carries an id from nowhere
        return [label(items[0]["id"]), label(items[1]["id"]), label("CMT-999999")]
    g = FakeSession(lambda items: answer(mixed_up(items)))
    o = OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o))
    assert stats["ok"] == 3 and stats["fallback_from_gemini"] == 3     # none of Gemini's answers kept
    assert stats["by_model"] == {OLLAMA_MODEL: 3}


# ---------------------------------------------------------------- --llm auto

@pytest.fixture
def ollama_up(monkeypatch):
    monkeypatch.setattr(classify, "OllamaProvider", lambda: ollama(OllamaSession(ollama_ok)))


@pytest.fixture
def ollama_down(monkeypatch):
    def down():
        raise ConfigError("Ollama is not running at http://localhost:11434: ... run 'ollama pull qwen2.5:7b'")
    monkeypatch.setattr(classify, "OllamaProvider", down)


def test_auto_is_the_default_and_chains_gemini_then_ollama(monkeypatch, ollama_up):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    p = classify.make_provider()
    assert isinstance(p, ChainProvider) and [q.name for q in p.providers] == ["gemini", "ollama"]
    assert p.batch_size == 80 and p.notes == []


def test_auto_without_a_key_uses_ollama_only(monkeypatch, ollama_up):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    p = classify.make_provider("auto")
    assert [q.name for q in p.providers] == ["ollama"] and p.batch_size == 1
    assert "GEMINI_API_KEY" in p.notes[0]


def test_auto_without_ollama_uses_gemini_and_says_why(monkeypatch, ollama_down):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    p = classify.make_provider("auto")
    assert [q.name for q in p.providers] == ["gemini"] and "ollama pull" in p.notes[0]


def test_auto_with_nothing_available_is_a_clear_error(monkeypatch, ollama_down):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="no LLM available") as e:
        classify.make_provider("auto")
    assert "GEMINI_API_KEY" in str(e.value) and "ollama pull qwen2.5:7b" in str(e.value)


def test_main_with_nothing_available_still_loads_and_flags(monkeypatch, ollama_down, tmp_path, capsys):
    from conftest import engine_url, make_engine
    from test_classify import write_delivery

    engine = make_engine(tmp_path)
    monkeypatch.setenv("DATABASE_URL", engine_url(engine))
    monkeypatch.setenv("OPENFDA_OFFLINE", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(main, "load_dotenv", lambda: None)
    folder = write_delivery(tmp_path / "d1", [comment("CMT-1", "Mir ist schwindelig")])
    assert main.main([str(folder), "--out", str(tmp_path / "out")]) == 2
    err = capsys.readouterr().err
    assert "no LLM available" in err and "ollama pull" in err
    import csv
    with open(tmp_path / "out" / "classified_comments.csv", encoding="utf-8", newline="") as f:
        (row,) = list(csv.DictReader(f))
    assert (row["topic"], row["sentiment"], row["side_effect_flag"]) == ("side_effect", "neutral", "true")


def test_report_shows_which_model_labelled_each_comment(engine, load, tmp_path):
    from insights import report
    from insights import results as R

    load("d1", [comment("CMT-1", "Mir ist schwindelig seit ich das nehme"), comment("CMT-2", "Hilft super"),
                comment("CMT-3", "Seit gestern Kopfweh")])
    answered = {"CMT-000001"}                                # Gemini answers only the first text
    g = FakeSession(lambda items: FakeResponse(200, gemini_ok([i for i in items if i["id"] in answered])._data))
    run(engine, chain(g, OllamaSession(lambda items: chat(
        [label(i["id"], "side_effect", True, "negative", effects=["HEADACHE"]) for i in items]))))
    with engine.connect() as conn:
        rows = R.comment_rows(conn)
        review = {i.comment_id: i for i in R.review_items(conn, rows)}
        head = R.headline(conn, rows, list(review.values()))
    assert head["by_model"] == {OLLAMA_MODEL: 2, GEMINI_MODEL: 1}
    assert review["CMT-000003"].model == OLLAMA_MODEL and review["CMT-000003"].why == ["LLM"]
    report.write_outputs(engine, tmp_path)
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert f"<dt>Model</dt><dd>{OLLAMA_MODEL}</dd>" in html and f"{GEMINI_MODEL} (1 comment)" in html


def test_chain_records_gemini_for_the_first_batch_and_ollama_for_the_rest(engine, load):
    load("d1", many(60))                                    # Gemini batches of 20: 3 batches
    g = FakeSession(gemini_ok, daily_quota())               # batch 1 works, then the daily cap
    run(engine, chain(g, OllamaSession(ollama_ok), gemini_batch=20), concurrency=1)
    rows = by_comment(engine)
    first = {f"CMT-{n:06d}" for n in range(1, 21)}
    assert {rows[c]["model"] for c in first} == {GEMINI_MODEL}
    assert {r["model"] for c, r in rows.items() if c not in first} == {OLLAMA_MODEL}
    assert {r["provider"] for c, r in rows.items() if c not in first} == {"ollama"}


def test_old_local_model_names_are_qualified_once(engine, load):
    from sqlalchemy import select, update

    from insights import db
    load("d1", many(2))
    run(engine, ollama(OllamaSession(ollama_ok)))
    cl = db.classifications
    with engine.begin() as conn:                            # rows written before labels were qualified
        conn.execute(update(cl).values(model=OLLAMA_API_MODEL))
    db.init_db(engine)
    db.init_db(engine)                                      # idempotent
    with engine.connect() as conn:
        assert set(conn.execute(select(cl.c.model)).scalars()) == {OLLAMA_MODEL}


def test_label_source_column_is_added_and_filled_for_old_databases(engine):
    from sqlalchemy import insert, inspect, select, text

    from insights import db
    cl = db.classifications
    with engine.begin() as conn:                            # a database from before label_source existed
        conn.execute(text("ALTER TABLE classifications DROP COLUMN label_source"))
        for h, status in (("a", "ok"), ("b", "rule"), ("c", "failed")):
            conn.execute(insert(cl).values(text_hash=h, topic="other", sentiment="neutral",
                                           side_effect_flag=False, status=status, attempts=0))
    assert "label_source" not in {c["name"] for c in inspect(engine).get_columns("classifications")}
    db.init_db(engine)
    db.init_db(engine)                                      # idempotent
    with engine.connect() as conn:
        assert dict(conn.execute(select(cl.c.text_hash, cl.c.label_source)).all()) == \
            {"a": "llm", "b": "empty", "c": "llm"}


def test_new_rows_record_their_label_source(engine, load):
    load("d1", [comment("CMT-1", "Hilft gut"), comment("CMT-2", "   ")])
    run(engine, ollama(OllamaSession(ollama_ok)))
    rows = by_comment(engine)
    assert (rows["CMT-000001"]["label_source"], rows["CMT-000002"]["label_source"]) == ("llm", "empty")
