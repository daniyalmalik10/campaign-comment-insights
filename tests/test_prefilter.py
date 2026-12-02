"""Fewer texts to the model: rules for comments that need none, and near-duplicates labelled once.
The side-effect rule must hold for every text: no rule on anything the lexicon finds, the safety net on
every copy, and a failed batch flags every near-duplicate."""
import pytest

from insights.classify import run
from insights.prefilter import label_key, rule_label
from test_chain import chain
from test_classify import by_comment, comment, label
from test_gemini import FakeResponse, FakeSession
from test_gemini import ok_all as gemini_ok
from test_ollama import OllamaSession, chat, ollama
from test_ollama import ok_all as ollama_ok

SLEEP, HEARTBURN = "Sleep aid", "Heartburn relief"


# ---------------------------------------------------------------- label_key

@pytest.mark.parametrize("a, b", [("Danke!!", "danke"), ("DANKE .", "danke"), ("Hilft  super ,", "hilft super"),
                                  ("Schöne Bilder! 😍", "schöne bilder 😍"), ("❤️", "❤")])
def test_label_key_ignores_case_punctuation_and_spacing(a, b):
    assert label_key(a) == label_key(b)


@pytest.mark.parametrize("a, b", [("danke 👍", "danke ❤️"), ("hilft gut", "hilft nicht gut"),
                                  ("Ich bin müde", "ich bin müder"), ("2 Tabletten", "3 Tabletten"),
                                  ("hilft", "hilft 😍"), ("Danke", "Danke lg")])
def test_label_key_keeps_every_word_digit_and_emoji(a, b):
    assert label_key(a) != label_key(b)


# ---------------------------------------------------------------- rule_label

@pytest.mark.parametrize("text, sentiment", [
    ("❤️❤️", "positive"), ("👍😍", "positive"), ("😍😍😍", "positive"), ("👎", "negative"), ("👍👎", "neutral"),
    ("@anna @ben", "neutral"), ("Danke!", "positive"), ("Danke schön 🙏", "positive"), ("Erster!", "neutral"),
    ("Erster! 💯", "positive"), ("Schöne Bilder 😍", "positive"), ("Danke für die Tipps! xD", "positive"),
    ("Update: Erster!", "neutral"), ("@anna danke", "positive"), ("Thanks!!", "positive"),
])
def test_rules_label_emoji_mentions_and_pleasantries(text, sentiment):
    r = rule_label(text, SLEEP)
    assert r is not None and (r["topic"], r["sentiment"], r["side_effect_flag"]) == ("other", sentiment, False)


@pytest.mark.parametrize("text", [
    "Danke, aber mir ist übel", "Danke?", "Super", "Danke 2x", "Erster 1", "🤢", "❤️🤮", "😷", "😴",
    "@anna mir ist schwindelig", "@schwindelig_anna", "@kopfschmerzen",
    "Danke 👎", "Danke für nichts", "Erster und schon müde", "Gibt es Rabattcodes? 😅",
    "Hilft mir richtig gut 👍", "Danke!! Kopfschmerzen sind weg", "", "   ", "!!!", "Erster？",
])
def test_rules_never_fire_on_questions_digits_symptoms_or_unknown_content(text):
    assert rule_label(text, SLEEP) is None
    assert rule_label(text, HEARTBURN) is None


# ---------------------------------------------------------------- in run()

def test_rules_and_empty_texts_need_no_call(engine, load):
    load("d1", [comment("CMT-1", "😍😍😍"), comment("CMT-2", "Danke!"), comment("CMT-3", "   "),
                comment("CMT-4", "Hilft gut"), comment("CMT-5", "Danke, aber mir ist übel")])
    session = OllamaSession(ollama_ok)
    stats = run(engine, ollama(session))
    assert sorted(i["id"] for i in session.sent) == ["CMT-000004", "CMT-000005"]
    rows = by_comment(engine)
    assert {c: r["label_source"] for c, r in rows.items()} == {
        "CMT-000001": "rule", "CMT-000002": "rule", "CMT-000003": "empty", "CMT-000004": "llm", "CMT-000005": "llm"}
    rule = rows["CMT-000001"]
    assert (rule["status"], rule["provider"], rule["model"], rule["side_effect_flag"], rule["sentiment"]) == \
        ("rule", "rules", None, False, "positive")
    assert rule["llm_topic"] is None and rule["reason"].startswith("Rule (emoji only)")
    assert rows["CMT-000005"]["side_effect_flag"]              # the safety net still catches "übel"
    assert stats["rules"] == 2 and stats["rule"] == 1


def test_near_duplicates_in_one_run_are_sent_once(engine, load):
    load("d1", [comment("CMT-1", "Hilft super!!"), comment("CMT-2", "hilft super"), comment("CMT-3", "HILFT, super.")])
    session = OllamaSession(ollama_ok)
    stats = run(engine, ollama(session))
    assert [i["id"] for i in session.sent] == ["CMT-000001"]
    rows = by_comment(engine)
    assert [rows[f"CMT-00000{n}"]["label_source"] for n in (1, 2, 3)] == ["llm", "dedup", "dedup"]
    assert {r["status"] for r in rows.values()} == {"ok"} and {r["model"] for r in rows.values()} == {"ollama/qwen2.5:7b"}
    assert (stats["ok"], stats["dedup"], stats["sent"]) == (3, 2, 1)


def test_different_products_are_never_merged(engine, load):
    load("d1", [comment("CMT-1", "Macht müde"), comment("CMT-2", "macht müde!", post="PST-0002")])
    session = OllamaSession(ollama_ok)
    run(engine, ollama(session))
    assert sorted(i["id"] for i in session.sent) == ["CMT-000001", "CMT-000002"]


def test_near_duplicate_of_an_earlier_delivery_makes_no_call(engine, load):
    load("d1", [comment("CMT-1", "Mir ist schwindelig")])
    no_flag = lambda items: chat([label(i["id"], topic="other", flag=False) for i in items])  # noqa: E731
    run(engine, ollama(OllamaSession(no_flag)))
    load("d2", [comment("CMT-2", "mir ist   schwindelig!!")])
    session = OllamaSession(ollama_ok)
    stats = run(engine, ollama(session))

    assert session.calls == [] and stats["dedup_earlier"] == 1 and stats.get("sent", 0) == 0
    src, copy = by_comment(engine)["CMT-000001"], by_comment(engine)["CMT-000002"]
    assert copy["label_source"] == "dedup" and copy["model"] == src["model"] and copy["llm_flag"] is False
    # the safety net ran on the copy's own text: flagged although the model said no
    assert copy["side_effect_flag"] and copy["safety_added"] and copy["topic"] == "side_effect"


def test_a_failed_batch_flags_every_near_duplicate_and_retries_them(engine, load):
    load("d1", [comment("CMT-1", "Hilft super!!"), comment("CMT-2", "hilft super"), comment("CMT-3", "Hilft super.")])
    stats = run(engine, ollama(OllamaSession(FakeResponse(500, {"error": "boom"}))))
    rows = by_comment(engine)
    assert {(r["status"], r["side_effect_flag"]) for r in rows.values()} == {("failed", True)}
    assert stats["failed"] == 3 and stats["flagged"] == 3

    session = OllamaSession(ollama_ok)
    run(engine, ollama(session))                             # retried next run, again one text sent
    assert len(session.sent) == 1
    assert {r["status"] for r in by_comment(engine).values()} == {"ok"}


def test_requests_saved(engine, load):
    load("d1", [comment("CMT-0", "Hilft gut")] + [comment(f"CMT-{n}", "Danke" + "!" * n) for n in range(1, 11)])
    stats = run(engine, ollama(OllamaSession(ollama_ok)))     # one text per Ollama request
    assert stats["rules"] == 10 and stats["sent"] == 1 and stats["requests_saved"] == 10


def test_relabel_never_copies_from_the_label_it_replaces(engine, load):
    load("d1", [comment("CMT-1", "Hilft super")])
    run(engine, ollama(OllamaSession(ollama_ok)))           # labelled by the local model
    load("d2", [comment("CMT-2", "hilft super!!")])

    g, o = FakeSession(gemini_ok), OllamaSession(ollama_ok)
    stats = run(engine, chain(g, o), relabel="ollama")
    assert sorted(i["id"] for i in g.sent) == ["CMT-000001", "CMT-000002"] and o.calls == []
    assert stats.get("dedup_earlier", 0) == 0
    assert {r["model"] for r in by_comment(engine).values()} == {"gemini-3.5-flash"}


def test_without_relabel_a_local_label_is_copied(engine, load):
    load("d1", [comment("CMT-1", "Hilft super")])
    run(engine, ollama(OllamaSession(ollama_ok)))
    load("d2", [comment("CMT-2", "hilft super!!")])
    g, o = FakeSession(gemini_ok), OllamaSession(ollama_ok)
    assert run(engine, chain(g, o))["dedup_earlier"] == 1 and g.calls == [] and o.calls == []


# ---------------------------------------------------------------- savings in the summary and the report

def test_savings_in_run_summary_headline_and_delivery_table(engine, load, tmp_path, capsys):
    import main
    from insights import report
    from insights import results as R

    load("d1", [comment("CMT-1", "Hilft gut"), comment("CMT-2", "hilft gut!!"), comment("CMT-3", "😍😍"),
                comment("CMT-4", "  ")])
    p = ollama(OllamaSession(ollama_ok))
    main.print_classification(p, run(engine, p))
    load("d2", [comment("CMT-5", "HILFT GUT"), comment("CMT-6", "Mir ist übel")])
    p = ollama(OllamaSession(ollama_ok))
    stats = run(engine, p)
    main.print_classification(p, stats)
    out = capsys.readouterr().out
    assert "without a model call: 1 by rules, 1 near-duplicates (0 of them from earlier labels), 1 empty; " \
           "texts sent: 1; requests saved: 2" in out
    assert "without a model call: 0 by rules, 1 near-duplicates (1 of them from earlier labels)" in out

    with engine.connect() as conn:
        rows = R.comment_rows(conn)
        head = R.headline(conn, rows, R.review_items(conn, rows))
        history = {d["name"]: d for d in R.delivery_history(conn)}
    assert head["no_model_call"] == {"dedup": 2, "rule": 1, "empty": 1}
    assert (history["d1"]["sent_to_model"], history["d1"]["no_model_call"]) == (1, 3)
    assert (history["d2"]["sent_to_model"], history["d2"]["no_model_call"]) == (1, 1)
    report.write_outputs(engine, tmp_path / "out")
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "<b>4</b><span>comments labelled without a model call</span>" in html
    assert "Without a model call: 1 by rules" in html and "<th class=\"num\">Without a model call</th>" in html
