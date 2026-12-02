"""The quote check in the shared validation: an answer must quote the start of its own comment, for every
provider, so answers swapped between comments are caught. Fake sessions, no network."""
import pytest

import main
from insights.classify import Item, Label, QuoteMismatch, _validate, quote_matches, run
from test_chain import chain
from test_classify import by_comment, comment, label
from test_gemini import FakeSession, FakeTime, answer, gemini
from test_ollama import OllamaSession, chat, ollama

DIZZY = "Mir ist seit der Einnahme total schwindelig"
PRICE = "Viel zu teuer für so eine kleine Packung"


def right(item):
    """The answer that belongs to this comment, quote included."""
    if "schwindelig" in item["text"]:
        return dict(label(item["id"], "side_effect", True, "negative", effects=["DIZZINESS"]),
                    quote=" ".join(item["text"].split()[:5]))
    return dict(label(item["id"], "price_availability", False, "negative"), quote=" ".join(item["text"].split()[:5]))


def swapped(items):
    """Each answer (with its quote) under the other comment's id: the ids are all valid, only the
    pairing is wrong, so the id check alone cannot see it."""
    a, b = right(items[0]), right(items[1])
    a["id"], b["id"] = b["id"], a["id"]
    return [a, b]


@pytest.fixture
def two(load):
    load("d1", [comment("CMT-000001", DIZZY), comment("CMT-000002", PRICE)])


def test_swapped_gemini_answers_go_to_ollama_without_a_gemini_retry(engine, two, capsys):
    g = FakeSession(lambda items: answer(swapped(items)))
    o = OllamaSession(lambda items: chat([right(i) for i in items]))
    p = chain(g, o)
    stats = run(engine, p, concurrency=1)

    assert len(g.calls) == 1                                    # the batch is not sent to Gemini again
    assert [len(c["items"]) for c in o.calls] == [1, 1]         # Ollama: one text per request
    assert stats["quote_mismatch_gemini"] == 2 and stats["quote_batches_gemini"] == 1
    assert stats["ok"] == 2 and stats.get("failed", 0) == 0
    rows = by_comment(engine)
    assert (rows["CMT-000001"]["topic"], rows["CMT-000001"]["side_effect_flag"]) == ("side_effect", True)
    assert (rows["CMT-000002"]["topic"], rows["CMT-000002"]["side_effect_flag"]) == ("price_availability", False)
    assert {r["model"] for r in rows.values()} == {"ollama/qwen2.5:7b"}

    main.print_classification(p, stats)
    assert "quote check: gemini put 2 answers under the wrong comment in 1 batch" in capsys.readouterr().out


def test_gemini_alone_flags_the_batch_and_does_not_spend_quota_on_a_retry(engine, two):
    g = FakeSession(lambda items: answer(swapped(items)))
    stats = run(engine, gemini(g, fake_time=FakeTime()), concurrency=1)

    assert len(g.calls) == 1
    assert stats["quote_mismatch_gemini"] == 2 and stats["failed"] == stats["flagged"] == 2
    rows = by_comment(engine)
    assert all(r["status"] == "failed" and r["side_effect_flag"] and "QuoteMismatch" in r["error"]
               for r in rows.values())


def test_ollama_alone_resends_a_mismatched_batch_one_text_at_a_time(engine, two):
    o = OllamaSession(lambda items: chat(swapped(items) if len(items) > 1 else [right(items[0])]))
    stats = run(engine, ollama(o, batch_size=2), concurrency=1)

    assert [len(c["items"]) for c in o.calls] == [2, 1, 1]
    assert stats["quote_mismatch_ollama"] == 2 and stats["ok"] == 2 and stats.get("failed", 0) == 0
    assert by_comment(engine)["CMT-000001"]["side_effect_flag"]


def test_no_mismatch_says_so(engine, two, capsys):
    p = chain(FakeSession(lambda items: answer([right(i) for i in items])), OllamaSession(lambda items: chat([])))
    stats = run(engine, p, concurrency=1)
    assert not any(k.startswith("quote_") for k in stats)
    main.print_classification(p, stats)
    assert "quote check: every answer matched its comment" in capsys.readouterr().out


def item(cid, text):
    return Item("h" + cid, cid, text, None, None, None)


def test_missing_quote_is_a_mismatch():
    raw = [{k: v for k, v in right({"id": "A", "text": DIZZY}).items() if k != "quote"}]
    with pytest.raises(QuoteMismatch) as e:
        _validate([item("A", DIZZY)], raw)
    assert e.value.ids == ["A"]


def test_quote_may_differ_in_case_spacing_and_punctuation():
    raw = [dict(right({"id": "A", "text": DIZZY}), quote="mir  ist SEIT der einnahme!")]
    assert isinstance(_validate([item("A", DIZZY)], raw)["A"], Label)


@pytest.mark.parametrize("quote, text, ok", [
    ("Viel zu teuer", PRICE, True),
    ("teuer", PRICE, False),                  # too short to prove anything
    ("Top!", "Top! 👍", True),                # a short text: the whole text is enough
    ("Mir ist seit", PRICE, False),
    ("", PRICE, False),
])
def test_quote_matches(quote, text, ok):
    assert quote_matches(quote, text) is ok
