from datetime import datetime, timezone

import pandas as pd

from insights.extract import ALIASES, LINE_COL, FileFrame
from insights.transform import Issue, all_issues, transform_comments, transform_delivery, transform_posts


def frame(kind: str, rows: list[dict]) -> FileFrame:
    """In-memory FileFrame; rows start at file line 2 (after the header)."""
    cols = list(ALIASES[kind])
    data = [[r.get(c, "") for c in cols] + [i + 2] for i, r in enumerate(rows)]
    return FileFrame(kind, f"{kind}.csv", pd.DataFrame(data, columns=cols + [LINE_COL]), "utf-8", ",")


def comment(cid="CMT-000001", text="Gut", likes="0", edited="", post="PST-0001"):
    return {"comment_id": cid, "post_id": post, "author_handle": "anna", "comment_text": text,
            "created_at": "2026-01-01T10:00:00Z", "like_count": likes, "edited_at": edited}


def codes(tr, code):
    return [i for i in tr.issues if i.issue_code == code]


def test_exact_duplicate_dropped_even_with_different_spelling():
    tr = transform_comments(frame("comments", [comment(), comment(cid=" cmt-1 ", text="  Gut \n")]))
    assert len(tr.records) == 1
    [dup] = codes(tr, "exact_duplicate")
    assert (dup.table, dup.record_id, dup.source_row) == ("comments", "CMT-000001", 3)


def test_conflict_keeps_latest_edited_at():
    tr = transform_comments(frame("comments", [
        comment(text="Neu", likes="1", edited="2026-02-01T00:00:00Z"),
        comment(text="Alt", likes="50", edited=""),
    ]))
    [rec] = tr.records
    assert rec["text_clean"] == "Neu" and rec["like_count"] == 1 and rec["line"] == 2
    [c] = codes(tr, "conflicting_duplicate")
    assert c.source_row == 3 and "kept row 2 (latest edited_at)" in c.action


def test_conflict_same_edit_keeps_most_likes():
    tr = transform_comments(frame("comments", [comment(text="A", likes="1.2k"), comment(text="B", likes="3")]))
    [rec] = tr.records
    assert rec["text_clean"] == "A" and rec["like_count"] == 1200
    assert "most likes" in codes(tr, "conflicting_duplicate")[0].action


def test_conflict_unknown_likes_lose_to_zero():
    tr = transform_comments(frame("comments", [comment(text="A", likes="N/A"), comment(text="B", likes="0")]))
    assert tr.records[0]["text_clean"] == "B"


def test_conflict_full_tie_keeps_later_row():
    tr = transform_comments(frame("comments", [comment(text="A"), comment(text="B")]))
    assert tr.records[0]["text_clean"] == "B"
    assert "later row" in codes(tr, "conflicting_duplicate")[0].action


def test_posts_conflict_uses_likes():
    row = {"post_id": "PST-0001", "campaign_id": "CMP-001", "channel": "IG",
           "published_at": "2026-01-17T09:00:00Z", "caption": "x", "shares": "1"}
    tr = transform_posts(frame("posts", [dict(row, likes="4.5k"), dict(row, likes="900")]))
    [rec] = tr.records
    assert rec["likes"] == 4500 and rec["channel"] == "Instagram"


def test_empty_and_deleted_comments_are_marked():
    tr = transform_comments(frame("comments", [
        comment(cid="CMT-1", text="   <br>"), comment(cid="CMT-2", text="[deleted]"),
        comment(cid="CMT-3", text="[removed]"), comment(cid="CMT-4", text="👍"),
    ]))
    assert {r["comment_id"]: r["is_empty"] for r in tr.records} == {
        "CMT-000001": True, "CMT-000002": True, "CMT-000003": True, "CMT-000004": False}
    assert len(codes(tr, "empty_comment")) == 3


def test_pii_logged_without_copying_it():
    tr = transform_comments(frame("comments", [comment(text="Schwindel! Meldet euch: +49 151 23456789")]))
    [p] = codes(tr, "pii_detected")
    assert p.raw_value is None and "phone" in p.action
    assert "+49" in tr.records[0]["text_clean"]          # original kept for the safety reviewer


def test_cleaned_values_and_issue_shape():
    tr = transform_comments(frame("comments", [
        comment(text="gÃ¼nstiger<br>", likes="N/A", edited="16.02.2026 22:00", post=" pst-12 "),
    ]))
    [rec] = tr.records
    assert rec["post_ref"] == "PST-0012"
    assert rec["text_clean"] == "günstiger"
    assert rec["like_count"] is None
    assert rec["edited_at"] == datetime(2026, 2, 16, 22, 0, tzinfo=timezone.utc)
    issue = codes(tr, "mojibake")[0]
    assert isinstance(issue, Issue)
    assert (issue.table, issue.record_id, issue.source_row, issue.action) == \
        ("comments", "CMT-000001", 2, "re-decoded as UTF-8")
    row = issue.as_db_row()
    assert row["table_name"] == "comments" and row["row_number"] == 2 and row["issue_type"] == "mojibake"


def test_transform_delivery_and_all_issues():
    files = {
        "products": frame("products", [{"product_id": "p001", "product_name": "DERMOLYX"}]),
        "comments": frame("comments", [comment()]),
    }
    out = transform_delivery(files)
    assert out["products"].records[0] == {"product_id": "P001", "product_name": "Dermolyx", "line": 2,
                                          "active_ingredient": None, "indication": None, "brand_owner": None}
    assert {i.table for i in all_issues(out)} == {"products"}
