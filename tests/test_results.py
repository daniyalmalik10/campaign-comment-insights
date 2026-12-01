"""CSV export, review list (sticky + orphans), aggregates, HTML report and main.py --report-only."""
import csv
import re
from datetime import date, datetime, timezone

import pytest

import main
from conftest import engine_url
from insights import classify, db, report
from insights import results as R
from insights.classify import OfflineProvider, run
from test_classify import FakeClient, comment, engine, label, load, provider  # noqa: F401 - fixtures

SICK = "Mir ist schwindelig seit ich das nehme"


def rows_and_review(engine):
    with engine.connect() as conn:
        rows = R.comment_rows(conn)
        return rows, {i.comment_id: i for i in R.review_items(conn, rows)}


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


# ---------------------------------------------------------------- CSV

def test_csv_has_exact_columns_one_row_per_comment(engine, load, tmp_path):
    load("d1", [comment("CMT-1", SICK), comment("CMT-2", "Viel zu teuer"), comment("CMT-3", "[deleted]"),
                comment("CMT-4", "Viel zu teuer")])                          # shares a text with CMT-2
    run(engine, OfflineProvider(prompt="PROMPT"))
    load("d2", [comment("CMT-5", "Neu, noch nicht klassifiziert")])            # loaded, not classified
    with engine.connect() as conn:
        assert R.export_csv(conn, tmp_path / "out.csv") == 5
    header, *body = read_csv(tmp_path / "out.csv")
    assert header == ["comment_id", "topic", "sentiment", "side_effect_flag", "reason"]
    got = {r[0]: r[1:] for r in body}
    assert [r[0] for r in body] == sorted(got)
    assert got["CMT-000001"][:3] == ["side_effect", "neutral", "true"]
    assert got["CMT-000002"][2] == got["CMT-000004"][2] == "false"
    assert got["CMT-000003"][:3] == ["other", "neutral", "false"]
    assert got["CMT-000005"] == ["side_effect", "neutral", "true", R.NOT_CLASSIFIED_REASON]
    assert {r[3] for r in body} <= {"true", "false"}


# ---------------------------------------------------------------- review list

def test_review_reasons(engine, load):
    load("d1", [comment("CMT-1", SICK), comment("CMT-2", "Fühle mich irgendwie komisch"),
                comment("CMT-3", "Wirkt super, nur am nächsten Morgen bin ich total benommen"),
                comment("CMT-4", "Viel zu teuer")])
    flagged_by_model = {"CMT-000001", "CMT-000002"}
    client = FakeClient(lambda items: {"results": [
        label(i["id"], "side_effect", True, "negative", effects=["DIZZINESS"]) if i["id"] in flagged_by_model
        else label(i["id"]) for i in items]})
    run(engine, provider(client))
    _, review = rows_and_review(engine)
    assert review["CMT-000001"].why == ["LLM"]
    assert review["CMT-000002"].why == ["LLM"]
    assert review["CMT-000003"].why == ["safety net"]                  # model missed it, the net did not
    assert "CMT-000004" not in review
    item = review["CMT-000001"]
    assert (item.product, item.campaign, item.post) == ("Calmeryn Night", "Sleep", "PST-0001")
    assert item.reported_effects == ["DIZZINESS"] and item.created_at.date() == date(2026, 1, 3)


def test_failed_and_offline_reasons(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    run(engine, provider(FakeClient(lambda items: RuntimeError("boom"))))
    _, review = rows_and_review(engine)
    assert review["CMT-000001"].why == ["failure"]

    load("d2", [comment("CMT-2", SICK)])
    run(engine, OfflineProvider(prompt="PROMPT"))
    _, review = rows_and_review(engine)
    assert review["CMT-000002"].why == ["offline rules"]


@pytest.mark.parametrize("classify_between", [True, False])
def test_sticky_review_after_the_author_edits_the_effect_away(engine, load, classify_between):
    load("d1", [comment("CMT-1", SICK)])
    if classify_between:
        run(engine, OfflineProvider(prompt="PROMPT"))
    load("d2", [comment("CMT-1", "Alles gut jetzt, danke", edited="2026-02-01T10:00:00Z")])
    run(engine, OfflineProvider(prompt="PROMPT"))
    rows, review = rows_and_review(engine)
    (row,) = rows
    assert row.text == "Alles gut jetzt, danke" and not row.label["side_effect_flag"]   # current text is clean
    item = review["CMT-000001"]
    assert item.why == ["earlier version"]
    (old,) = item.earlier
    assert old.text == SICK and old.seen_in == "d1" and "DIZZINESS" in old.terms


def test_unedited_comment_has_no_earlier_version(engine, load):
    load("d1", [comment("CMT-1", SICK)])
    load("d2", [comment("CMT-1", SICK)])
    run(engine, OfflineProvider(prompt="PROMPT"))
    _, review = rows_and_review(engine)
    assert review["CMT-000001"].earlier == []


def test_comment_on_unknown_post_is_listed(engine, load):
    load("d1", [comment("CMT-1", "Hilft super", post="PST-9999")])
    run(engine, OfflineProvider(prompt="PROMPT"))
    _, review = rows_and_review(engine)
    item = review["CMT-000001"]
    assert item.why == ["unknown post"]
    assert (item.post, item.campaign, item.product) == ("post PST-9999 not in data", "unknown", "unknown")


def test_review_text_is_masked(engine, load):
    load("d1", [comment("CMT-1", SICK + ", schreib mir: anna@example.com")])
    run(engine, OfflineProvider(prompt="PROMPT"))
    _, review = rows_and_review(engine)
    assert "anna@example.com" not in review["CMT-000001"].text and "[email]" in review["CMT-000001"].text


# ---------------------------------------------------------------- aggregates

def test_side_effects_per_product_highlights_shared_terms(engine, load):
    load("d1", [comment("CMT-1", SICK), comment("CMT-2", "Hilft gut", post="PST-0002")])
    run(engine, OfflineProvider(prompt="PROMPT"))
    now = datetime(2026, 11, 30, tzinfo=timezone.utc)
    with engine.begin() as conn:
        conn.execute(db.openfda_reactions.insert(), [
            {"ingredient": "DOXYLAMINE SUCCINATE", "term": t, "count": n, "rank": i, "is_use_term": use,
             "source": "api", "last_updated": date(2026, 10, 28), "fetched_at": now}
            for i, (t, n, use) in enumerate([("OFF LABEL USE", 900, True), ("DIZZINESS", 300, False),
                                             ("FATIGUE", 200, False)], start=1)])
    with engine.connect() as conn:
        products = {p["product"]: p for p in R.side_effects_per_product(conn, R.comment_rows(conn))}
    calm = products["Calmeryn Night"]
    assert calm["flagged"] == 1 and calm["comments"] == 1 and calm["overlap"] == ["DIZZINESS"]
    assert calm["ours"] == [{"term": "DIZZINESS", "count": 1, "shared": True}]
    assert [(t["term"], t["shared"], t["use"]) for t in calm["openfda"]] == [
        ("OFF LABEL USE", False, True), ("DIZZINESS", True, False), ("FATIGUE", False, False)]
    assert products["Gastrelle"]["flagged"] == 0 and products["Gastrelle"]["openfda"] == []


def test_sentiment_and_topics_count_comments_on_known_campaigns(engine, load):
    load("d1", [comment("CMT-1", "Hilft super 👍"), comment("CMT-2", "Hilft super 👍"),
                comment("CMT-3", "Viel zu teuer"), comment("CMT-4", "[deleted]"),
                comment("CMT-5", "Hilft super 👍", post="PST-9999")])
    run(engine, OfflineProvider(prompt="PROMPT"))
    with engine.connect() as conn:
        rows = R.comment_rows(conn)
    (camp,) = R.sentiment_per_campaign(rows)
    assert camp["campaign_id"] == "CMP-001" and camp["total"] == 3              # no deleted, no orphan
    assert sum(p["count"] for p in camp["parts"]) == 3
    (topics,) = R.topics_per_product(rows)
    assert topics["total"] == 3 and sum(topics["counts"]) == 3


# ---------------------------------------------------------------- report

def test_report_is_self_contained_and_escapes_text(engine, load, tmp_path):
    load("d1", [comment("CMT-1", SICK + " <script>alert(1)</script>"), comment("CMT-2", "Hilft", post="PST-9999")])
    run(engine, OfflineProvider(prompt="PROMPT"))
    out = report.write_outputs(engine, tmp_path / "out", now=datetime(2026, 12, 1, tzinfo=timezone.utc))
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert out["rows"] == 2 and out["review"] == 2 and (tmp_path / "out" / "classified_comments.csv").exists()
    assert "<script>alert(1)" not in html and "&lt;script&gt;alert(1)" in html
    assert not re.search(r'(src|href)\s*=\s*"(https?:)?//', html)                   # nothing external
    assert "<link" not in html and "@import" not in html
    for section in ('id="overview"', 'id="sentiment"', 'id="side-effects"', 'id="review"', 'id="topics"',
                    'id="quality"', 'id="deliveries"', "prefers-color-scheme: dark", 'name="viewport"'):
        assert section in html
    assert '<option value="Calmeryn Night">' in html and '<option value="unknown">' in html
    assert "post PST-9999 not in data" in html


def test_report_renders_an_empty_database(engine, tmp_path):
    out = report.write_outputs(engine, tmp_path)
    assert out["rows"] == 0 and "Nothing to review." in (tmp_path / "report.html").read_text(encoding="utf-8")


# ---------------------------------------------------------------- main.py

def test_report_only_needs_no_folder_and_makes_no_llm_call(engine, load, tmp_path, monkeypatch, capsys):
    load("d1", [comment("CMT-1", SICK)])
    monkeypatch.setenv("DATABASE_URL", engine_url(engine))
    monkeypatch.setattr(classify, "make_provider", lambda *a: pytest.fail("no LLM in --report-only"))
    assert main.main(["--report-only", "--out", str(tmp_path / "o")]) == 0
    assert "needs human review: 1" in capsys.readouterr().out
    assert read_csv(tmp_path / "o" / "classified_comments.csv")[1][3] == "true"     # not classified -> flagged


def test_main_needs_a_folder_or_report_only():
    with pytest.raises(SystemExit) as e:
        main.main([])
    assert e.value.code == 2
