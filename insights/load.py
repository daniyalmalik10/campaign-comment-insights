"""Load one delivery into the database, idempotently, in a single transaction.

Rules:
  * Running the same delivery again changes nothing (rows are written only when a value differs,
    issues are de-duplicated by issue_key).
  * An empty field in an export never erases a known value.
  * Campaigns and posts whose parent is unknown are skipped and logged.
  * Comments: every incoming row is one of
      inserted      ID not seen before: comment + version 1
      unchanged     same text hash (a newer edited_at alone is not a text change)
      text_changed  different hash and not older than the stored text: version + 1
      stale         different hash but older than the stored text: stored text kept (stale_version)
      empty_text    empty text for a comment with known text: known text kept
    "Older" means an earlier edited_at; when edited_at cannot decide, the earlier delivery is older.
  * A comment whose post is unknown is kept with post_id NULL and the reference in
    missing_post_ref, and is linked as soon as the post arrives.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import and_, bindparam, func, select
from sqlalchemy.engine import Connection, Engine

from . import db
from .clean import as_utc
from .extract import read_delivery
from .transform import Issue, Transformed, all_issues, transform_delivery

CHUNK = 900  # stay below the SQLite bound-parameter limit
PARENTS = {"campaigns": ("campaign_id", "product_id", db.products), "posts": ("post_id", "campaign_id", db.campaigns)}


def _chunks(items: list, n: int = CHUNK):
    for i in range(0, len(items), n):
        yield items[i:i + n]


def _same(a, b) -> bool:
    if isinstance(a, datetime) and isinstance(b, datetime):
        return as_utc(a) == as_utc(b)
    return a == b


def _register_delivery(conn: Connection, folder: Path, files_hash: str, row_counts: dict) -> int:
    now = datetime.now(timezone.utc)
    name = folder.resolve().name
    t = db.deliveries
    existing = conn.execute(select(t.c.delivery_id, t.c.files_hash).where(t.c.name == name)).first()
    if existing is None:
        return conn.execute(t.insert().values(
            name=name, folder=str(folder), files_hash=files_hash, first_loaded_at=now,
            last_loaded_at=now, row_counts=json.dumps(row_counts),
        )).inserted_primary_key[0]
    delivery_id, old_hash = existing
    if old_hash != files_hash:
        # Same folder name, different files: the old issue log no longer describes them.
        conn.execute(db.data_quality_issues.delete().where(db.data_quality_issues.c.delivery_id == delivery_id))
    conn.execute(t.update().where(t.c.delivery_id == delivery_id).values(
        folder=str(folder), files_hash=files_hash, last_loaded_at=now, row_counts=json.dumps(row_counts)))
    return delivery_id


def _existing_ids(conn: Connection, column) -> set[str]:
    return set(conn.execute(select(column)).scalars())


def _fetch(conn: Connection, stmt_for_chunk, key: str, ids: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for chunk in _chunks(ids):
        for row in conn.execute(stmt_for_chunk(chunk)).mappings():
            out[row[key]] = dict(row)
    return out


def _skip_unknown_parent(conn: Connection, tr: Transformed, file: str, issues: list[Issue]) -> int:
    """Drop records whose parent ID is not in the database; an empty parent ID is kept as NULL."""
    key, fk, parent_table = PARENTS[tr.kind]
    known = _existing_ids(conn, parent_table.c[fk])
    kept, skipped = [], 0
    for r in tr.records:
        if r[fk] is None:
            issues.append(Issue(tr.kind, r[key], r["line"], "missing_parent",
                                f"no {fk}; loaded without parent", fk, None, file))
            kept.append(r)
        elif r[fk] not in known:
            issues.append(Issue(tr.kind, r[key], r["line"], "unknown_parent_skipped",
                                f"{fk} not found; record not loaded", fk, r[fk], file))
            skipped += 1
        else:
            kept.append(r)
    tr.records = kept
    return skipped


def _upsert_master(conn: Connection, tr: Transformed | None, table, key: str, delivery_id: int) -> Counter:
    """Insert new rows, update changed ones (empty values keep the known value), skip identical ones."""
    stats: Counter = Counter()
    if tr is None:
        return stats
    data_cols = [c.name for c in table.c if c.name not in (key, "last_delivery_id")]
    stored = _fetch(conn, lambda ids: select(table).where(table.c[key].in_(ids)), key, [r[key] for r in tr.records])
    writes = []
    for r in tr.records:
        old = stored.get(r[key])
        if old is None:
            stats["inserted"] += 1
            writes.append({key: r[key], **{c: r.get(c) for c in data_cols}, "last_delivery_id": delivery_id})
            continue
        if (old["last_delivery_id"] or 0) > delivery_id:
            # Older delivery than the stored values: it may only fill empty fields.
            merged = {c: old[c] if old[c] is not None else r.get(c) for c in data_cols}
        else:
            merged = {c: r.get(c) if r.get(c) is not None else old[c] for c in data_cols}
        changed = not all(_same(merged[c], old[c]) for c in data_cols)
        stats["updated" if changed else "unchanged"] += 1
        last = max(old["last_delivery_id"] or 0, delivery_id)
        if changed or old["last_delivery_id"] != last:
            writes.append({key: r[key], **merged, "last_delivery_id": last})
    db.upsert(conn, table, writes, [key])
    return stats


def _is_newer(rec: dict, old: dict, delivery_id: int) -> bool:
    """Is the incoming text newer than the stored one? edited_at first, then delivery order."""
    new_edit, old_edit = as_utc(rec["edited_at"]), as_utc(old["edited_at"])
    if new_edit and old_edit and new_edit != old_edit:
        return new_edit > old_edit
    if new_edit and not old_edit:
        return True
    if old_edit and not new_edit:
        return False
    return delivery_id >= old["text_delivery_id"]


def _load_comments(conn: Connection, tr: Transformed, file: str, delivery_id: int, issues: list[Issue]) -> Counter:
    stats: Counter = Counter()
    c, v = db.comments, db.comment_versions
    now = datetime.now(timezone.utc)
    known_posts = _existing_ids(conn, db.posts.c.post_id)

    def stored_stmt(ids):
        current = and_(v.c.comment_id == c.c.comment_id, v.c.version_no == c.c.current_version_no)
        return select(c, v.c.delivery_id.label("text_delivery_id")).join(v, current).where(c.c.comment_id.in_(ids))

    stored = _fetch(conn, stored_stmt, "comment_id", [r["comment_id"] for r in tr.records])

    def log(rec, code, action, raw=None, column="comment_text"):
        issues.append(Issue("comments", rec["comment_id"], rec["line"], code, action, column, raw, file))

    def version(rec, n):
        return {"comment_id": rec["comment_id"], "version_no": n, "text_raw": rec["text_raw"],
                "text_clean": rec["text_clean"], "text_hash": rec["text_hash"], "edited_at": rec["edited_at"],
                "delivery_id": delivery_id, "seen_at": now}

    new_comments, new_versions, updates = [], [], []
    for rec in tr.records:
        ref = rec["post_ref"]
        post_id = ref if ref in known_posts else None
        old = stored.get(rec["comment_id"])

        if old is None:
            stats["inserted"] += 1
            if ref and post_id is None:
                stats["orphan"] += 1
                log(rec, "orphan_post", "post not delivered (yet); comment kept, linked when the post arrives",
                    ref, "post_id")
            new_comments.append({
                "comment_id": rec["comment_id"], "post_id": post_id,
                "missing_post_ref": ref if post_id is None else None,
                "author_handle": rec["author_handle"], "created_at": rec["created_at"],
                "like_count": rec["like_count"], "edited_at": rec["edited_at"],
                "current_text_hash": rec["text_hash"], "current_version_no": 1, "is_empty": rec["is_empty"],
                "first_delivery_id": delivery_id, "last_delivery_id": delivery_id,
            })
            new_versions.append(version(rec, 1))
            continue

        # Metadata: an empty value never erases a known one; likes only grow.
        likes = [x for x in (old["like_count"], rec["like_count"]) if x is not None]
        new = {
            "post_id": old["post_id"] or post_id,
            "missing_post_ref": None,
            "author_handle": old["author_handle"] or rec["author_handle"],
            "created_at": old["created_at"] or rec["created_at"],
            "like_count": max(likes) if likes else None,
            "edited_at": old["edited_at"],
            "current_text_hash": old["current_text_hash"],
            "current_version_no": old["current_version_no"],
            "is_empty": old["is_empty"],
            "last_delivery_id": max(old["last_delivery_id"] or 0, delivery_id),
        }
        if new["post_id"] is None:
            new["missing_post_ref"] = old["missing_post_ref"] or ref
            if new["missing_post_ref"]:
                stats["orphan"] += 1
                log(rec, "orphan_post", "post still unknown; comment kept without post", new["missing_post_ref"], "post_id")
        elif old["post_id"] is None:
            stats["relinked"] += 1
            log(rec, "orphan_relinked", f"post {new['post_id']} arrived; comment linked", new["post_id"], "post_id")

        newer = _is_newer(rec, old, delivery_id)
        if rec["text_hash"] == old["current_text_hash"]:
            stats["unchanged"] += 1
            new_edit, old_edit = as_utc(rec["edited_at"]), as_utc(old["edited_at"])
            if new_edit and (old_edit is None or new_edit > old_edit):
                new["edited_at"] = new_edit
                log(rec, "edit_without_text_change",
                    "edited_at updated; normalised text identical (e.g. whitespace only), no new version",
                    rec["text_raw"])
        elif rec["text_clean"] == "" and not old["is_empty"]:
            stats["empty_text"] += 1
            log(rec, "empty_text_ignored", "export has no text; known text kept", rec["text_raw"])
        elif not newer:
            stats["stale"] += 1
            log(rec, "stale_version", "older than the stored text (edited_at / delivery); stored text kept",
                rec["text_raw"])
        else:
            stats["text_changed"] += 1
            if rec["edited_at"] is None:
                log(rec, "changed_without_edited_at", "text changed but edited_at empty; stored as new version")
            n = old["current_version_no"] + 1
            new_versions.append(version(rec, n))
            new.update(current_text_hash=rec["text_hash"], current_version_no=n, is_empty=rec["is_empty"],
                       edited_at=as_utc(rec["edited_at"]) or old["edited_at"])

        if not all(_same(new[k], old[k]) for k in new):
            updates.append(dict(new, b_comment_id=rec["comment_id"]))

    if new_comments:
        conn.execute(c.insert(), new_comments)
    if updates:
        values = {k: bindparam(k) for k in updates[0] if k != "b_comment_id"}
        conn.execute(c.update().where(c.c.comment_id == bindparam("b_comment_id")).values(values), updates)
    if new_versions:
        conn.execute(v.insert(), new_versions)
    return stats


def _relink_orphans(conn: Connection, issues: list[Issue]) -> int:
    """Link comments from earlier deliveries whose post has arrived since."""
    c = db.comments
    waiting = and_(c.c.post_id.is_(None), c.c.missing_post_ref.in_(select(db.posts.c.post_id)))
    rows = conn.execute(select(c.c.comment_id, c.c.missing_post_ref).where(waiting)).all()
    for comment_id, ref in rows:
        issues.append(Issue("comments", comment_id, None, "orphan_relinked",
                            f"post {ref} arrived; comment linked", "post_id", ref))
    if rows:
        conn.execute(c.update().where(waiting).values(post_id=c.c.missing_post_ref, missing_post_ref=None))
    return len(rows)


def _issue_rows(issues: list[Issue], delivery_id: int) -> list[dict]:
    rows: dict[str, dict] = {}
    for i in issues:
        row = i.as_db_row()
        parts = (delivery_id, row["table_name"], row["record_id"], row["row_number"], row["column_name"],
                 row["issue_type"], row["raw_value"])
        key = hashlib.sha256("\x1f".join("" if p is None else str(p) for p in parts).encode()).hexdigest()
        rows.setdefault(key, dict(row, issue_key=key, delivery_id=delivery_id))
    return list(rows.values())


def load_delivery(engine: Engine, folder: str | Path) -> dict:
    """Extract, transform and load one delivery folder in a single transaction. Returns stats."""
    folder = Path(folder)
    delivery = read_delivery(folder)
    transformed = transform_delivery(delivery.files)
    row_counts = {k: len(f.df) for k, f in delivery.files.items()}
    file_of = {kind: fr.file for kind, fr in delivery.files.items()}
    issues: list[Issue] = all_issues(transformed)
    stats: dict = {"rows_read": row_counts}

    with engine.begin() as conn:
        delivery_id = _register_delivery(conn, folder, delivery.fingerprint, row_counts)

        for kind, table, key in (("products", db.products, "product_id"),
                                 ("campaigns", db.campaigns, "campaign_id"),
                                 ("posts", db.posts, "post_id")):
            tr = transformed.get(kind)
            if tr is None:
                continue
            skipped = _skip_unknown_parent(conn, tr, file_of[kind], issues) if kind in PARENTS else 0
            stats[kind] = dict(_upsert_master(conn, tr, table, key, delivery_id), skipped=skipped)

        comment_stats = _load_comments(conn, transformed["comments"], file_of["comments"], delivery_id, issues)
        comment_stats["relinked"] += _relink_orphans(conn, issues)
        stats["comments"] = dict(comment_stats)
        c = db.comments
        stats["orphans_open"] = conn.execute(
            select(func.count()).select_from(c).where(c.c.post_id.is_(None), c.c.missing_post_ref.is_not(None))
        ).scalar_one()

        rows = _issue_rows(issues, delivery_id)
        stats["issues_found"] = len(rows)
        stats["issues_new"] = db.insert_ignore(conn, db.data_quality_issues, rows, ["issue_key"])
        stats["issue_codes"] = dict(Counter(r["issue_type"] for r in rows).most_common())
        stats["delivery_id"] = delivery_id
    return stats
