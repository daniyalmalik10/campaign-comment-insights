"""--relabel-model PREFIX: re-send texts labelled by a matching model to the other models only, and
never replace a label with anything but a new successful one. Fake sessions, no network."""
import pytest
from sqlalchemy import select, update

import main
from conftest import engine_url
from insights import classify, db
from insights.classify import ConfigError, pending, run
from test_chain import GEMINI_MODEL, OLLAMA_MODEL, OVERLOADED, chain, many
from test_classify import by_comment, comment, label
from test_gemini import FakeSession, daily_quota, gemini
from test_gemini import ok_all as gemini_ok
from test_ollama import OllamaSession, chat, ollama
from test_ollama import ok_all as ollama_ok

FIRST = {f"CMT-{n:06d}" for n in range(1, 11)}              # labelled by Gemini in labelled_mix()


def labelled_mix(engine, load, n=30):
    """n texts: the first 10 labelled by Gemini, the rest by Ollama (Gemini hit its daily quota)."""
    load("d1", many(n))
    run(engine, chain(FakeSession(gemini_ok, daily_quota()), OllamaSession(ollama_ok), gemini_batch=10),
        concurrency=1)
    models = {c: r["model"] for c, r in by_comment(engine).items()}
    assert {models[c] for c in FIRST} == {GEMINI_MODEL}
    assert {m for c, m in models.items() if c not in FIRST} == {OLLAMA_MODEL}


def sent_ids(session):
    return sorted(i["id"] for i in session.sent)


def test_relabel_sends_only_local_labels_and_only_to_gemini(engine, load):
    labelled_mix(engine, load)
    g, o = FakeSession(gemini_ok), OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o), concurrency=1, relabel="ollama")

    assert sent_ids(g) == [f"CMT-{n:06d}" for n in range(11, 31)]   # Gemini labels are not re-sent
    assert o.calls == []
    assert (stats["relabel"], stats["relabelled"], stats.get("relabel_kept", 0)) == (20, 20, 0)
    assert {r["model"] for r in by_comment(engine).values()} == {GEMINI_MODEL}


def test_without_the_flag_ok_labels_are_never_resent(engine, load):
    labelled_mix(engine, load)
    g, o = FakeSession(gemini_ok), OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o))
    assert g.calls == [] and o.calls == [] and stats["pending"] == 0 and "relabel" not in stats


@pytest.mark.parametrize("gemini_answer", [OVERLOADED, daily_quota()], ids=["overloaded", "daily-quota"])
def test_gemini_failing_keeps_the_local_labels(engine, load, gemini_answer):
    labelled_mix(engine, load)
    before = by_comment(engine)
    g, o = FakeSession(gemini_answer), OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o), concurrency=1, relabel="ollama")

    assert o.calls == []                                     # never relabelled with the same model
    assert stats["relabel_kept"] == 20 and stats.get("failed", 0) == 0 and stats.get("relabelled", 0) == 0
    assert "fallback_from_gemini" not in stats or stats["fallback_from_gemini"] == 0
    assert by_comment(engine) == before                      # not downgraded to failed, not even touched


def test_new_texts_still_use_the_whole_chain_while_relabel_texts_wait(engine, load):
    labelled_mix(engine, load)
    load("d2", [comment("CMT-99", "Ganz neuer Kommentar")])
    g, o = FakeSession(OVERLOADED), OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o), concurrency=1, relabel="ollama")

    assert sent_ids(o) == ["CMT-000099"]                     # the new text falls back to Ollama
    assert stats["ok"] == 1 and stats["relabel_kept"] == 20
    assert by_comment(engine)["CMT-000099"]["model"] == OLLAMA_MODEL


def test_single_gemini_provider_relabels_and_keeps_on_failure(engine, load):
    labelled_mix(engine, load)
    before = by_comment(engine)
    stats = run(engine, gemini(FakeSession(daily_quota()), batch_size=10), concurrency=1, relabel="ollama")
    assert stats["relabel_kept"] == 20 and stats.get("failed", 0) == 0 and "quota_stopped" not in stats
    assert by_comment(engine) == before

    g = FakeSession(gemini_ok)
    stats = run(engine, gemini(g, batch_size=10), relabel="ollama")
    assert stats["relabelled"] == 20 and len(g.sent) == 20


def test_relabel_with_only_the_same_model_is_a_clear_error(engine, load):
    labelled_mix(engine, load)
    o = OllamaSession(ollama_ok)
    with pytest.raises(ConfigError, match="relabelling needs another model"):
        run(engine, ollama(o), relabel="ollama")
    assert o.calls == []


def test_prefix_is_matched_literally(engine, load):
    labelled_mix(engine, load, n=12)
    cl = db.classifications
    with engine.begin() as conn:                             # a model name with LIKE wildcards in it
        conn.execute(update(cl).where(cl.c.model == OLLAMA_MODEL).values(model="lo_cal%model"))

    def relabel(prefix):
        with engine.connect() as conn:
            return len(pending(conn, classify.OfflineProvider(), prefix)[3])
    assert relabel("%") == 0 and relabel("_") == 0 and relabel("l_cal") == 0
    assert relabel("lo_cal%") == 2 and relabel("lo") == 2 and relabel("gemini") == 10
    with engine.connect() as conn:
        assert set(conn.execute(select(cl.c.status)).scalars()) == {"ok"}


def test_main_classify_only_relabel(engine, load, tmp_path, monkeypatch, capsys):
    labelled_mix(engine, load)
    monkeypatch.setenv("DATABASE_URL", engine_url(engine))
    g, o = FakeSession(gemini_ok), OllamaSession(ollama_ok)
    monkeypatch.setattr(classify, "make_provider", lambda name=None: chain(g, o))
    assert main.main(["--classify-only", "--relabel-model", "ollama", "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "relabel: 20 texts with a label from ollama*, 20 upgraded, 0 kept their label" in out
    assert f"labelled by: {GEMINI_MODEL} (20 texts)" in out and o.calls == []


@pytest.mark.parametrize("argv", [["--report-only", "--relabel-model", "ollama"],
                                  ["--classify-only", "--relabel-model", " "]])
def test_relabel_usage_errors(argv):
    with pytest.raises(SystemExit) as e:
        main.main(argv)
    assert e.value.code == 2


# ---------------------------------------------------------------- --redo-model

def test_redo_sends_local_labels_back_to_the_local_model(engine, load):
    """After a fix to the local setup (one text per request), its own labels are made again with it."""
    labelled_mix(engine, load)
    o = OllamaSession(lambda items: chat([label(items[0]["id"], reason="Labelled again.")]))
    stats = run(engine, ollama(o), concurrency=1, relabel="ollama", redo=True)

    assert sent_ids(o) == [f"CMT-{n:06d}" for n in range(11, 31)]     # Gemini labels are not re-sent
    assert (stats["relabel"], stats["relabelled"], stats.get("relabel_kept", 0)) == (20, 20, 0)
    rows = by_comment(engine)
    assert {rows[c]["reason"] for c in rows if c not in FIRST} == {"Labelled again."}
    assert {rows[c]["reason"] for c in FIRST} == {"Model says so."}


def test_redo_in_a_chain_may_use_every_model(engine, load):
    labelled_mix(engine, load)
    g, o = FakeSession(OVERLOADED), OllamaSession(ollama_ok)          # Gemini down: Ollama takes them
    stats = run(engine, chain(g, o), concurrency=1, relabel="ollama", redo=True)
    assert len(o.sent) == 20 and stats["relabelled"] == 20


def test_redo_failing_keeps_the_earlier_labels(engine, load):
    labelled_mix(engine, load)
    before = by_comment(engine)
    o = OllamaSession(lambda items: chat([label("CMT-999999")]))       # every answer under a wrong id
    stats = run(engine, ollama(o), concurrency=1, relabel="ollama", redo=True)
    assert stats["relabel_kept"] == 20 and stats.get("relabelled", 0) == 0 and stats.get("failed", 0) == 0
    assert by_comment(engine) == before


def test_main_redo_model(engine, load, tmp_path, monkeypatch, capsys):
    labelled_mix(engine, load)
    monkeypatch.setenv("DATABASE_URL", engine_url(engine))
    o = OllamaSession(ollama_ok)
    monkeypatch.setattr(classify, "make_provider", lambda name=None: ollama(o))
    assert main.main(["--classify-only", "--llm", "ollama", "--redo-model", "ollama",
                      "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "relabel: 20 texts with a label from ollama*, 20 labelled again, 0 kept their label" in out
    assert len(o.sent) == 20


@pytest.mark.parametrize("argv", [["--report-only", "--redo-model", "ollama"],
                                  ["--classify-only", "--redo-model", " "],
                                  ["--classify-only", "--redo-model", "ollama", "--relabel-model", "ollama"]])
def test_redo_usage_errors(argv):
    with pytest.raises(SystemExit) as e:
        main.main(argv)
    assert e.value.code == 2
