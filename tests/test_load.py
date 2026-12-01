import csv

import pytest
from sqlalchemy import func, select

from conftest import make_engine
from insights import db, load
from insights.extract import ALIASES
from insights.load import load_delivery

PRODUCT = {"product_id": "P001", "product_name": "Calmeryn Night", "active_ingredient": "Doxylamine",
           "indication": "Sleep aid", "brand_owner": "Halvoria"}
CAMPAIGN = {"campaign_id": "CMP-001", "product_id": "P001", "campaign_name": "Sleep", "channel": "IG",
            "start_date": "2026-01-01", "end_date": "2026-02-01", "budget_eur": "1000"}
POST = {"post_id": "PST-0001", "campaign_id": "CMP-001", "channel": "IG",
        "published_at": "2026-01-02T10:00:00Z", "caption": "Hi", "likes": "10", "shares": "1"}


def comment(cid="CMT-000001", text="Hatte Schwindel", edited="", likes="3", author="anna", post="PST-0001"):
    return {"comment_id": cid, "post_id": post, "author_handle": author, "comment_text": text,
            "created_at": "2026-01-03T10:00:00Z", "like_count": likes, "edited_at": edited}


@pytest.fixture
def engine(tmp_path):
    e = make_engine(tmp_path)
    db.init_db(e)
    return e


@pytest.fixture
def delivery(tmp_path):
    """delivery("d1", comments=[...], posts=[...]) writes CSVs and returns the folder."""
    def make(name, comments, products=(PRODUCT,), campaigns=(CAMPAIGN,), posts=(POST,)):
        folder = tmp_path / name
        folder.mkdir()
        for kind, rows in (("products", products), ("campaigns", campaigns), ("posts", posts), ("comments", comments)):
            if rows is None:
                continue
            with open(folder / f"{kind}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(ALIASES[kind]))
                w.writeheader()
                w.writerows(rows)
        return folder
    return make


def rows(engine, table, *where):
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(select(table).where(*where)).mappings()]


def count(engine, table):
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(table)).scalar_one()


def issue_codes(engine):
    return [r["issue_type"] for r in rows(engine, db.data_quality_issues)]


def test_same_delivery_twice_changes_nothing(engine, delivery):
    d1 = delivery("d1", [comment(), comment(cid="CMT-000002", text="gÃ¼nstiger", post="PST-0099")])
    first = load_delivery(engine, d1)
    snapshot = {t.name: rows(engine, t) for t in (db.products, db.campaigns, db.posts, db.comments,
                                                   db.comment_versions, db.data_quality_issues)}
    second = load_delivery(engine, d1)
    assert first["comments"]["inserted"] == 2
    assert second["comments"] == {"unchanged": 2, "orphan": 1, "relinked": 0}
    assert second["products"] == {"unchanged": 1, "skipped": 0}
    assert second["issues_new"] == 0
    for t in (db.products, db.campaigns, db.posts, db.comments, db.comment_versions, db.data_quality_issues):
        assert rows(engine, t) == snapshot[t.name], t.name


def test_text_change_adds_a_version(engine, delivery):
    load_delivery(engine, delivery("d1", [comment(text="Gut")]))
    stats = load_delivery(engine, delivery("d2", [comment(text="Doch Kopfweh", edited="2026-01-05T10:00:00Z")]))
    assert stats["comments"]["text_changed"] == 1
    [c] = rows(engine, db.comments)
    assert c["current_version_no"] == 2
    versions = rows(engine, db.comment_versions)
    assert [v["version_no"] for v in versions] == [1, 2]
    assert c["current_text_hash"] == versions[1]["text_hash"]


def test_edited_at_or_whitespace_only_is_not_a_text_change(engine, delivery):
    load_delivery(engine, delivery("d1", [comment(text="Hatte Schwindel")]))
    stats = load_delivery(engine, delivery("d2", [comment(text="  Hatte\nSchwindel ", edited="2026-01-05T10:00:00Z")]))
    assert stats["comments"]["unchanged"] == 1 and "text_changed" not in stats["comments"]
    [c] = rows(engine, db.comments)
    assert c["current_version_no"] == 1 and c["edited_at"] is not None
    assert count(engine, db.comment_versions) == 1
    assert "edit_without_text_change" in issue_codes(engine)


def test_older_export_never_overwrites_newer_edit(engine, delivery):
    load_delivery(engine, delivery("d1", [comment(text="Neu", edited="2026-02-01T00:00:00Z")]))
    stats = load_delivery(engine, delivery("d2", [comment(text="Alt", edited="2026-01-10T00:00:00Z")]))
    assert stats["comments"]["stale"] == 1
    [v] = rows(engine, db.comment_versions)
    assert v["text_clean"] == "Neu"
    assert "stale_version" in issue_codes(engine)


def test_reloading_an_older_delivery_keeps_newer_values(engine, delivery):
    d1 = delivery("d1", [comment(text="Alt")], campaigns=[dict(CAMPAIGN, campaign_name="Old name")])
    load_delivery(engine, d1)
    load_delivery(engine, delivery("d2", [comment(text="Neu")], campaigns=[dict(CAMPAIGN, campaign_name="New name")]))
    stats = load_delivery(engine, d1)
    assert stats["comments"]["stale"] == 1
    assert rows(engine, db.campaigns)[0]["campaign_name"] == "New name"
    assert rows(engine, db.comment_versions)[-1]["text_clean"] == "Neu"


def test_empty_fields_keep_known_values(engine, delivery):
    load_delivery(engine, delivery("d1", [comment(likes="7", author="anna")],
                                   posts=[dict(POST, caption="Hi", likes="1.2k")]))
    load_delivery(engine, delivery("d2", [comment(likes="N/A", author="", text="")],
                                   posts=[dict(POST, caption="", likes="")]))
    [c] = rows(engine, db.comments)
    assert c["like_count"] == 7 and c["author_handle"] == "anna" and c["current_version_no"] == 1
    [p] = rows(engine, db.posts)
    assert p["caption"] == "Hi" and p["likes"] == 1200
    assert "empty_text_ignored" in issue_codes(engine)


def test_deleted_text_is_a_real_change(engine, delivery):
    load_delivery(engine, delivery("d1", [comment(text="Gut")]))
    load_delivery(engine, delivery("d2", [comment(text="[deleted]")]))
    [c] = rows(engine, db.comments)
    assert c["is_empty"] is True and c["current_version_no"] == 2


def test_orphan_kept_and_relinked_when_post_arrives(engine, delivery):
    stats = load_delivery(engine, delivery("d1", [comment(post=" pst-2 ")]))
    [c] = rows(engine, db.comments)
    assert c["post_id"] is None and c["missing_post_ref"] == "PST-0002"
    assert stats["comments"]["orphan"] == 1 and stats["orphans_open"] == 1
    assert "orphan_post" in issue_codes(engine)

    # The post arrives later, in a delivery that does not repeat the comment.
    stats = load_delivery(engine, delivery("d2", [comment(cid="CMT-000009")],
                                           posts=[POST, dict(POST, post_id="PST-0002")]))
    c = rows(engine, db.comments, db.comments.c.comment_id == "CMT-000001")[0]
    assert c["post_id"] == "PST-0002" and c["missing_post_ref"] is None
    assert stats["comments"]["relinked"] == 1 and stats["orphans_open"] == 0
    assert "orphan_relinked" in issue_codes(engine)


def test_unknown_parents_are_skipped_and_logged(engine, delivery):
    stats = load_delivery(engine, delivery(
        "d1", [comment()],
        campaigns=[CAMPAIGN, dict(CAMPAIGN, campaign_id="CMP-002", product_id="P999")],
        posts=[POST, dict(POST, post_id="PST-0002", campaign_id="CMP-002")],
    ))
    assert [r["campaign_id"] for r in rows(engine, db.campaigns)] == ["CMP-001"]
    assert [r["post_id"] for r in rows(engine, db.posts)] == ["PST-0001"]
    assert stats["campaigns"]["skipped"] == 1 and stats["posts"]["skipped"] == 1
    skipped = rows(engine, db.data_quality_issues, db.data_quality_issues.c.issue_type == "unknown_parent_skipped")
    assert {(i["table_name"], i["record_id"], i["raw_value"]) for i in skipped} == {
        ("campaigns", "CMP-002", "P999"), ("posts", "PST-0002", "CMP-002")}
    assert all(i["row_number"] == 3 for i in skipped)


def test_issue_log_not_duplicated_on_rerun(engine, delivery):
    d1 = delivery("d1", [comment(text="gÃ¼nstiger<br>", likes="N/A"), comment(text="gÃ¼nstiger<br>", likes="N/A")])
    first = load_delivery(engine, d1)
    n = count(engine, db.data_quality_issues)
    second = load_delivery(engine, d1)
    assert first["issues_new"] == n > 0
    assert second["issues_new"] == 0 and count(engine, db.data_quality_issues) == n


def test_failure_rolls_back_the_whole_delivery(engine, delivery, monkeypatch):
    def boom(*_):
        raise RuntimeError("boom")
    monkeypatch.setattr(load, "_relink_orphans", boom)
    with pytest.raises(RuntimeError):
        load_delivery(engine, delivery("d1", [comment()]))
    for t in (db.deliveries, db.products, db.posts, db.comments, db.comment_versions, db.data_quality_issues):
        assert count(engine, t) == 0, t.name


def test_long_values_load_on_every_database(engine, delivery):
    """Unknown ID shapes and channels are kept as delivered, so their length is not ours to choose.
    PostgreSQL enforces VARCHAR(n) (SQLite does not): the schema uses TEXT so both accept them."""
    long_comment_id = "LEGACY-EXPORT-COMMENT-" + "7" * 40
    long_post_id = "LEGACY-POST-" + "9" * 30
    long_channel = "Instagram Reels via Agentur-Partnernetzwerk (Kampagnen-Sonderformat 2026)"
    campaign = dict(CAMPAIGN, channel=long_channel)
    load_delivery(engine, delivery("d1", [comment(cid=long_comment_id, post=long_post_id)], campaigns=(campaign,)))
    (row,) = rows(engine, db.comments)
    assert row["comment_id"] == long_comment_id.upper() and row["missing_post_ref"] == long_post_id
    assert rows(engine, db.campaigns)[0]["channel"] == long_channel
    assert "unexpected_id_format" in issue_codes(engine)
