"""scripts/compare_models.py: model B on texts model A already labelled. Fake sessions, no network,
and the database must stay exactly as it was."""
import pytest
from sqlalchemy import select

from conftest import engine_url, load_script
from insights import db
from insights.classify import run
from test_chain import OLLAMA_MODEL
from test_classify import comment, label
from test_gemini import FakeResponse, FakeSession, answer, gemini
from test_ollama import OllamaSession, chat, ollama

cm = load_script("compare_models")

TEXTS = {   # comment -> (text, A flags it)
    "CMT-1": ("Mir ist schwindelig", True),                 # B misses it, the net catches it
    "CMT-2": ("Fühle mich seitdem komisch", True),          # B misses it, the net does not
    "CMT-3": ("Kopfweh seit gestern", True),                # both flag
    "CMT-4": ("Seltsames Gefühl seit der Einnahme", False),  # only B flags
    "CMT-5": ("Hilft super", False),
    "CMT-6": ("Preis ist zu hoch", False),
}
A_FLAGS = {f"CMT-{int(k[4:]):06d}" for k, (_, f) in TEXTS.items() if f}
B_FLAGS = {"CMT-000003", "CMT-000004"}


def gemini_answer(items):
    return answer([label(i["id"], "side_effect" if i["id"] in A_FLAGS else "effect", i["id"] in A_FLAGS,
                         "negative" if i["id"] in A_FLAGS else "positive", reason="Gemini reason.") for i in items])


def b_answer(items):
    return chat([label(i["id"], "side_effect" if i["id"] in B_FLAGS else "other", i["id"] in B_FLAGS,
                       "negative", reason=f"B says {i['id']}.") for i in items])


@pytest.fixture
def labelled(engine, load, monkeypatch):
    load("d1", [comment(c, t) for c, (t, _) in TEXTS.items()]
         + [comment("CMT-7", "😍😍")])                       # a rule label: never a candidate
    run(engine, gemini(FakeSession(gemini_answer)))
    monkeypatch.setenv("DATABASE_URL", engine_url(engine))
    return engine


def snapshot(engine):
    with engine.connect() as conn:
        return sorted(tuple(r) for r in conn.execute(select(db.classifications)))


def test_report_agreement_and_flag_lists_without_writing(labelled, tmp_path, capsys):
    before = snapshot(labelled)
    session = OllamaSession(b_answer)
    out = tmp_path / "cmp.md"
    assert cm.main(["--n", "6", "--out", str(out)], provider=ollama(session)) == 0
    assert snapshot(labelled) == before                     # read-only

    sent = {i["id"]: i for i in session.sent}
    assert sorted(sent) == [f"CMT-00000{n}" for n in range(1, 7)]   # not the rule-labelled emoji text
    assert sent["CMT-000001"]["text"] == "Mir ist schwindelig" and sent["CMT-000001"]["indication"] == "Sleep aid"

    md = out.read_text(encoding="utf-8")
    assert "**Model A:** gemini-3.5-flash" in md and f"**Model B:** {OLLAMA_MODEL}" in md
    assert "6 texts: 3 flagged by A's model, 3 not flagged" in md and "stratified" in md
    assert "| Side-effect flag, models alone | 3/6 (50%) | 1/3 (33%) | 2/3 (67%) |" in md
    # after the net A flags 1, 2, 3 and B flags 1 (net), 3, 4: they differ on CMT-2 and CMT-4
    assert "| Side-effect flag after the safety net | 4/6 (67%) |" in md
    assert "| Models alone | 1 | 2 | 1 | 2 |" in md
    a_only = md.split("## Flagged by A only (2)")[1].split("## Flagged by B only")[0]
    assert "| CMT-000001 | Mir ist schwindelig | other | B says CMT-000001. | yes |" in a_only
    assert "| CMT-000002 | Fühle mich seitdem komisch | other | B says CMT-000002. | **no** |" in a_only
    b_only = md.split("## Flagged by B only (1)")[1]
    assert "| CMT-000004 | Seltsames Gefühl seit der Einnahme | side_effect | B says CMT-000004. | yes |" in b_only
    assert "B failed" not in md
    assert "flagged by A only: 2, by B only: 1" in capsys.readouterr().out


def test_sample_is_half_flagged_and_repeatable(labelled):
    with labelled.connect() as conn:
        pool = cm.candidates(conn, "gemini")
    assert len(pool) == 6
    s = cm.sample(pool, 4, seed=1)
    assert sum(c.a.side_effect_flag for c in s) == 2
    assert [c.item.comment_id for c in s] == [c.item.comment_id for c in cm.sample(pool, 4, seed=1)]
    assert len(cm.sample(pool, 100, seed=1)) == 6           # more than the pool: everything
    assert sum(c.a.side_effect_flag for c in cm.sample(pool, 5, seed=1)) == 2   # n // 2 flagged


def test_short_side_is_filled_from_the_other(labelled):
    with labelled.connect() as conn:
        pool = [c for c in cm.candidates(conn, "gemini") if c.item.comment_id != "CMT-000005"]
    assert sum(not c.a.side_effect_flag for c in cm.sample(pool, 5, seed=3)) == 2   # only 2 unflagged exist
    assert len(cm.sample(pool, 5, seed=3)) == 5


def test_failed_b_batch_is_reported_not_counted_as_disagreement(labelled, tmp_path):
    out = tmp_path / "cmp.md"
    session = OllamaSession(FakeResponse(500, {"error": "boom"}))
    assert cm.main(["--n", "6", "--out", str(out)], provider=ollama(session)) == 0
    md = out.read_text(encoding="utf-8")
    assert "B answered 0, failed on 6" in md and "## B failed (6)" in md and "HTTP 500" in md
    assert "| Topic | n/a |" in md and "## Flagged by A only (0)" in md


def test_unknown_a_prefix_and_same_model_are_errors(labelled, tmp_path, capsys):
    out = tmp_path / "cmp.md"
    assert cm.main(["--a", "claude", "--out", str(out)], provider=ollama(OllamaSession(b_answer))) == 1
    assert "no labels from a model starting with 'claude'" in capsys.readouterr().err
    assert cm.main(["--a", "ollama", "--out", str(out)], provider=ollama(OllamaSession(b_answer))) == 1  # none yet
    session = FakeSession(gemini_answer)
    assert cm.main(["--out", str(out)], provider=gemini(session)) == 2
    assert "also starts with 'gemini'" in capsys.readouterr().err and session.calls == [] and not out.exists()
