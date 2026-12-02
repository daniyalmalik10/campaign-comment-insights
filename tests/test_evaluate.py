"""scripts/evaluate.py: matching sample rows to our labels, metrics and the Markdown report."""
import csv

from conftest import engine_url, load_script
from insights.classify import run
from test_classify import FakeClient, comment, label, provider

evaluate = load_script("evaluate")

SICK = "Wirkt super, nur am nächsten Morgen bin ich total benommen"     # model misses it, the net does not


def write_sample(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comment_id", "comment_text", "topic", "sentiment", "side_effect_flag"])
        w.writerows(rows)
    return path


def test_metrics_with_and_without_the_safety_net(engine, load, tmp_path):
    load("d1", [comment("CMT-1", SICK), comment("CMT-2", "Viel zu teuer"), comment("CMT-3", "Hilft gut"),
                comment("CMT-4", "Original text")])
    answers = {"CMT-000002": label("CMT-000002", "price_availability", sentiment="negative"),
               "CMT-000003": label("CMT-000003", "side_effect", True, "neutral", effects=["X"])}   # false alarm
    client = FakeClient(lambda items: {"results": [answers.get(i["id"], label(i["id"])) for i in items]})
    run(engine, provider(client))
    load("d2", [comment("CMT-4", "Edited text", edited="2026-02-01T10:00:00Z")])    # not classified again
    sample = write_sample(tmp_path / "s.csv", [
        ["CMT-000001", SICK, "side_effect", "positive", "true"],
        ["CMT-000002", "Viel zu teuer", "price_availability", "negative", "false"],
        ["CMT-000003", "Hilft gut", "effect", "positive", "false"],
        ["CMT-000004", "Original text", "effect", "positive", "false"],           # found by its own text
        ["CMT-000009", "Unknown", "other", "neutral", "false"],                 # not in the data
    ])
    with engine.connect() as conn:
        pairs = evaluate.match_labels(conn, evaluate.read_sample(sample))
    by_id = {p.comment_id: p for p in pairs}
    assert by_id["CMT-000004"].source == evaluate.OWN_TEXT and by_id["CMT-000009"].ours is None

    m = evaluate.metrics(pairs)
    assert (m["total"], m["classified"], m["team_side_effects"]) == (5, 4, 1)
    assert m["without_net"]["recall"]["n"] == 0 and m["with_net"]["recall"]["pct"] == 100.0
    assert (m["with_net"]["tp"], m["with_net"]["fp"], m["with_net"]["fn"]) == (1, 1, 0)
    assert m["with_net"]["precision"]["pct"] == 50.0
    assert m["net_caught"] == ["CMT-000001"]
    assert m["agreement"]["topic"] == {"n": 3, "of": 4, "pct": 75.0}
    assert m["topic_confusion"][("effect", "side_effect")] == 1

    md = evaluate.render_markdown(pairs, m)
    assert "| model alone (without the safety net) | 0/1 (0.0%)" in md
    assert "| final (with the safety net) | 1/1 (100.0%)" in md
    assert "Caught only by the safety net: CMT-000001." in md
    assert "| CMT-000003 | Hilft gut | topic, sentiment, flag |" in md
    assert "| CMT-000009 | Unknown | not classified |" in md


def test_later_version_fallback(engine, load, tmp_path):
    load("d1", [comment("CMT-1", "Hilft gut")])
    run(engine, provider(FakeClient()))
    sample = write_sample(tmp_path / "s.csv", [["CMT-000001", "Text the team saw before an edit", "effect",
                                                "positive", "false"]])
    with engine.connect() as conn:
        (pair,) = evaluate.match_labels(conn, evaluate.read_sample(sample))
    assert pair.source == evaluate.LATER_VERSION and pair.ours["topic"] == "effect"
    md = evaluate.render_markdown([pair], evaluate.metrics([pair]))
    assert "later version" in md and "None: every sample comment matches the sample's label." in md


def test_cli_writes_the_report(engine, load, tmp_path, monkeypatch):
    load("d1", [comment("CMT-1", "Hilft gut")])
    run(engine, provider(FakeClient()))
    monkeypatch.setenv("DATABASE_URL", engine_url(engine))
    sample = write_sample(tmp_path / "s.csv", [["CMT-000001", "Hilft gut", "effect", "positive", "false"]])
    out = tmp_path / "out" / "evaluation.md"
    assert evaluate.main(["--sample", str(sample), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("# Evaluation against the labelled sample")


def test_agreement_per_labelling_model():
    def pair(cid, model, topic, status="ok"):
        ours = {"topic": topic, "sentiment": "neutral", "side_effect_flag": topic == "side_effect", "llm_flag": False,
                "status": status, "model": model, "provider": "x", "prompt_hash": "abc", "safety_added": False,
                "reason": "r", "reported_effects": "[]", "llm_reason": "r", "llm_topic": topic}
        return evaluate.Pair(cid, "t", "side_effect", "neutral", True, ours, evaluate.OWN_TEXT)
    pairs = [pair("1", "gemini-3.5-flash", "side_effect"), pair("2", "qwen2.5:7b", "side_effect"),
             pair("3", "qwen2.5:7b", "effect"), pair("4", None, "side_effect", status="failed")]
    m = evaluate.metrics(pairs)
    assert set(m["by_model"]) == {"gemini-3.5-flash", "qwen2.5:7b"}           # failed rows have no model answer
    assert m["by_model"]["qwen2.5:7b"]["flag"] == {"n": 1, "of": 2, "pct": 50.0}
    md = evaluate.render_markdown(pairs, m)
    assert "| qwen2.5:7b | 1/2 (50.0%) | 2/2 (100.0%) | 1/2 (50.0%) |" in md
