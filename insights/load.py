"""Load one delivery into the database, idempotently.

Running the same delivery again changes nothing. For comments, every incoming row is one of:
  new        - ID not seen before: insert comment + version 1
  unchanged  - same normalised text hash: only metadata is refreshed
  changed    - different hash and not older than what we have: new version, new current hash
  stale      - different hash but older than the stored edit: kept text stays, logged
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import and_, bindparam, select
from sqlalchemy.engine import Connection, Engine

from . import db
from .clean import as_utc
from .extract import read_delivery
from .transform import Transformed, transform_delivery

CHUNK = 900  # stay below the SQLite bound-parameter limit


def _chunks(items: list, n: int = CHUNK): # what this does is it splits a long list into pieces of at most 900, so SQL 'IN (...)' queries stay below the database's parameter limit.
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _register_delivery(conn: Connection, folder: Path, files_hash: str, row_counts: dict) -> int: # what this does is it records the delivery in the deliveries table, or reuses its row on a re-run. On a re-run it also deletes that delivery's old issue log, so the log is not duplicated.
    now = datetime.now(timezone.utc)
    name = folder.resolve().name
    t = db.deliveries
    existing = conn.execute(select(t.c.delivery_id).where(t.c.name == name)).scalar()
    if existing is None:
        return conn.execute(t.insert().values(
            name=name, folder=str(folder), files_hash=files_hash, first_loaded_at=now,
            last_loaded_at=now, row_counts=json.dumps(row_counts),
        )).inserted_primary_key[0]
    conn.execute(t.update().where(t.c.delivery_id == existing).values(
        folder=str(folder), files_hash=files_hash, last_loaded_at=now, row_counts=json.dumps(row_counts)))
    # The issue log is derived from the files, so a re-run replaces it instead of adding to it.
    conn.execute(db.data_quality_issues.delete().where(db.data_quality_issues.c.delivery_id == existing))
    return existing


def _existing_ids(conn: Connection, column) -> set[str]: # what this does is it returns all IDs already stored in the given column, e.g. every post_id in posts.
    return set(conn.execute(select(column)).scalars())


def _check_parent(records: list[dict], fk: str, known: set[str], file: str, issues: list[dict], id_col: str) -> None: # what this does is it checks that every reference (campaign -> product, post -> campaign) points to a record we have. Unknown references are set to empty and logged.
    for r in records:
        if r[fk] is not None and r[fk] not in known:
            issues.append({"file": file, "row_number": None, "record_id": r[id_col], "column_name": fk,
                           "issue_type": f"unknown_{fk.removesuffix('_id')}",
                           "raw_value": r[fk], "action": "reference not found; stored as empty"})
            r[fk] = None


def _upsert_master(conn: Connection, tr: Transformed | None, table, key: str, delivery_id: int) -> dict: # what this does is it inserts or updates products, campaigns or posts and counts how many were new and how many already existed.
    if tr is None:
        return {}
    before = _existing_ids(conn, table.c[key])
    rows = [dict(r, last_delivery_id=delivery_id) for r in tr.records]
    db.upsert(conn, table, rows, [key])
    ids = {r[key] for r in rows}
    return {"inserted": len(ids - before), "updated": len(ids & before)}


def _load_comments(conn: Connection, tr: Transformed, delivery_id: int, issues: list[dict]) -> Counter: # what this does is it decides for each comment whether it is new, unchanged, changed or stale (older than what we have), saves new text versions, updates likes and dates, and links it to its post if that post exists.
    stats: Counter = Counter()
    c, v = db.comments, db.comment_versions
    now = datetime.now(timezone.utc)
    known_posts = _existing_ids(conn, db.posts.c.post_id)
    file = tr.issues[0]["file"] if tr.issues else "comments.csv"

    existing: dict[str, dict] = {}
    ids = [r["comment_id"] for r in tr.records]
    for chunk in _chunks(ids):
        for row in conn.execute(select(c).where(c.c.comment_id.in_(chunk))).mappings():
            existing[row["comment_id"]] = dict(row)

    def log(rec, issue_type, action, raw=None, column="comment_text"): # what this does is it adds a comment-level issue (e.g. orphan post, stale text) to the issue list.
        issues.append({"file": file, "row_number": rec["line"], "record_id": rec["comment_id"],
                       "column_name": column, "issue_type": issue_type, "raw_value": raw, "action": action})

    new_comments, new_versions, updates = [], [], []
    for rec in tr.records:
        post_id = rec["post_ref"] if rec["post_ref"] in known_posts else None
        if rec["post_ref"] and post_id is None:
            log(rec, "orphan_post", "post not delivered (yet); comment kept, linked when the post arrives",
                rec["post_ref"], "post_id")
            stats["orphan"] += 1
        version = {"comment_id": rec["comment_id"], "text_raw": rec["text_raw"], "text_clean": rec["text_clean"],
                   "text_hash": rec["text_hash"], "edited_at": rec["edited_at"], "delivery_id": delivery_id,
                   "seen_at": now}
        old = existing.get(rec["comment_id"])

        if old is None:
            stats["new"] += 1
            new_comments.append({
                "comment_id": rec["comment_id"], "post_ref": rec["post_ref"], "post_id": post_id,
                "author_handle": rec["author_handle"], "created_at": rec["created_at"],
                "like_count": rec["like_count"], "edited_at": rec["edited_at"],
                "current_text_hash": rec["text_hash"], "current_version_no": 1, "is_empty": rec["is_empty"],
                "first_delivery_id": delivery_id, "last_delivery_id": delivery_id,
            })
            new_versions.append(dict(version, version_no=1))
            continue

        old_edit, new_edit = as_utc(old["edited_at"]), as_utc(rec["edited_at"])
        likes = [x for x in (old["like_count"], rec["like_count"]) if x is not None]
        upd = {
            "b_comment_id": rec["comment_id"],
            "post_ref": rec["post_ref"] or old["post_ref"],
            "post_id": old["post_id"] or post_id,
            "author_handle": rec["author_handle"] or old["author_handle"],
            "created_at": old["created_at"] or rec["created_at"],
            "like_count": max(likes) if likes else None,   # likes only grow; N/A never erases
            "edited_at": old["edited_at"],
            "current_text_hash": old["current_text_hash"],
            "current_version_no": old["current_version_no"],
            "is_empty": old["is_empty"],
            "last_delivery_id": delivery_id,
        }
        if rec["text_hash"] == old["current_text_hash"]:
            stats["unchanged"] += 1
            if new_edit and (old_edit is None or new_edit > old_edit):
                upd["edited_at"] = new_edit
                stats["edited_same_text"] += 1
                log(rec, "edit_without_text_change",
                    "edited_at updated; normalised text identical (e.g. whitespace only), no new version",
                    rec["text_raw"])
        elif old_edit is not None and (new_edit is None or new_edit <= old_edit):
            stats["stale"] += 1
            log(rec, "stale_text", "older text than the stored edit; newer text kept", rec["text_raw"])
        else:
            stats["changed"] += 1
            if new_edit is None:
                log(rec, "changed_without_edited_at", "text changed but edited_at empty; stored as new version")
            n = old["current_version_no"] + 1
            new_versions.append(dict(version, version_no=n))
            upd.update(current_text_hash=rec["text_hash"], current_version_no=n,
                       edited_at=new_edit or old["edited_at"], is_empty=rec["is_empty"])
        updates.append(upd)

    if new_comments:
        conn.execute(c.insert(), new_comments)
    if updates:
        values = {k: bindparam(k) for k in updates[0] if k != "b_comment_id"}
        conn.execute(c.update().where(c.c.comment_id == bindparam("b_comment_id")).values(values), updates)
    if new_versions:
        conn.execute(v.insert(), new_versions)
    return stats


def _orphan_ids(conn: Connection) -> set[str]: # what this does is it returns the IDs of all comments that are not linked to a post yet.
    c = db.comments
    return set(conn.execute(select(c.c.comment_id).where(c.c.post_id.is_(None))).scalars())


def _relink_orphans(conn: Connection) -> int: # what this does is it links comments to their post once that post has arrived in a later delivery.
    c = db.comments
    stmt = c.update().where(and_(c.c.post_id.is_(None), c.c.post_ref.in_(select(db.posts.c.post_id)))) \
        .values(post_id=c.c.post_ref)
    return conn.execute(stmt).rowcount or 0


def load_delivery(engine: Engine, folder: str | Path) -> dict: # what this does is it runs the main load step: it reads and cleans one delivery folder and writes everything to the database in one transaction, then returns the statistics.
    """Extract, transform and load one delivery folder in a single transaction. Returns stats."""
    folder = Path(folder)
    delivery = read_delivery(folder)
    transformed = transform_delivery(delivery.files)
    row_counts = {k: len(f.df) for k, f in delivery.files.items()}
    issues: list[dict] = [i for tr in transformed.values() for i in tr.issues]
    stats: dict = {"rows_read": row_counts}

    with engine.begin() as conn:
        delivery_id = _register_delivery(conn, folder, delivery.fingerprint, row_counts)

        stats["products"] = _upsert_master(conn, transformed.get("products"), db.products, "product_id", delivery_id)
        if "campaigns" in transformed:
            _check_parent(transformed["campaigns"].records, "product_id",
                          _existing_ids(conn, db.products.c.product_id), "campaigns.csv", issues, "campaign_id")
        stats["campaigns"] = _upsert_master(conn, transformed.get("campaigns"), db.campaigns, "campaign_id", delivery_id)
        if "posts" in transformed:
            _check_parent(transformed["posts"].records, "campaign_id",
                          _existing_ids(conn, db.campaigns.c.campaign_id), "posts.csv", issues, "post_id")
        stats["posts"] = _upsert_master(conn, transformed.get("posts"), db.posts, "post_id", delivery_id)

        orphans_before = _orphan_ids(conn)
        if "comments" in transformed:
            stats["comments"] = dict(_load_comments(conn, transformed["comments"], delivery_id, issues))
        _relink_orphans(conn)
        orphans_after = _orphan_ids(conn)
        stats["orphans_relinked"] = len(orphans_before - orphans_after)
        stats["orphans_open"] = len(orphans_after)

        if issues:
            conn.execute(db.data_quality_issues.insert(), [dict(i, delivery_id=delivery_id) for i in issues])
        stats["issues"] = dict(Counter(i["issue_type"] for i in issues).most_common())
        stats["delivery_id"] = delivery_id
    return stats
