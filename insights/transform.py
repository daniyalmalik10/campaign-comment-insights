"""Turn raw rows into clean records per table and collect every cleaning decision as an Issue.

Within one file:
  * every value is cleaned with the functions in clean.py;
  * rows that are identical after cleaning are exact duplicates: all but the first are dropped;
  * rows that share an ID but differ are conflicting duplicates: the row with the latest
    edited_at wins, then the most likes, then the later row in the file;
  * empty and [deleted]/[removed] comments are kept and marked is_empty.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from . import clean as C
from .extract import LINE_COL, FileFrame


@dataclass(frozen=True)
class Issue:
    table: str
    record_id: str | None
    source_row: int | None          # line in the source file where the row starts
    issue_code: str
    action: str
    column: str | None = None
    raw_value: str | None = None
    file: str | None = None

    def as_db_row(self) -> dict:
        """Columns of db.data_quality_issues (without delivery_id)."""
        return {"table_name": self.table, "file": self.file, "row_number": self.source_row,
                "record_id": self.record_id, "column_name": self.column, "issue_type": self.issue_code,
                "raw_value": None if self.raw_value is None else str(self.raw_value)[:500],
                "action": self.action}


@dataclass
class Transformed:
    kind: str
    records: list[dict]
    issues: list[Issue] = field(default_factory=list)


class _Log:
    """Collects issues for one file."""

    def __init__(self, fr: FileFrame):
        self.table, self.file, self.issues = fr.kind, fr.file, []
        for code, raw, action in fr.notes:
            self.add(None, None, (code, action), raw=raw)

    def add(self, line, record_id, note: C.Note, column=None, raw=None) -> None:
        if note is not None:
            self.issues.append(Issue(self.table, record_id, line, note[0], note[1], column, raw, self.file))


def _rows(fr: FileFrame):
    for rec in fr.df.to_dict("records"):
        line = int(rec.pop(LINE_COL))
        yield line, rec


def _id(log: _Log, line: int, values: dict, col: str, kind: str) -> str | None:
    raw = values.get(col, "")
    value, note = C.clean_id(raw, kind)
    log.add(line, value or raw, note, col, raw)
    return value


def _optional_id(log, line, values, col, kind):
    return _id(log, line, values, col, kind) if values.get(col, "").strip() else None


def _field(log: _Log, line: int, values: dict, record_id: str, col: str, fn, *args):
    raw = values.get(col, "")
    value, note = fn(raw, *args)
    log.add(line, record_id, note, col, raw)
    return value


def _ts(dt: datetime | None) -> float:
    return dt.timestamp() if dt else float("-inf")


def _num(n: int | None) -> int:
    return -1 if n is None else n


def _deduplicate(log: _Log, rows: list[tuple[int, dict]], key: str, edited: str | None = None,
                 likes: str | None = None, ignore: tuple[str, ...] = ()) -> list[tuple[int, dict]]:
    """Drop exact duplicates, then keep one row per ID: latest edited_at, most likes, later row."""
    groups: dict[str, list[tuple[int, dict]]] = {}
    seen: set[tuple] = set()
    for line, rec in rows:
        signature = tuple((k, v) for k, v in rec.items() if k not in ignore)
        if signature in seen:
            log.add(line, rec[key], ("exact_duplicate", "identical row (after cleaning) dropped"))
            continue
        seen.add(signature)
        groups.setdefault(rec[key], []).append((line, rec))

    def rank(item):
        line, rec = item
        return (_ts(rec.get(edited)) if edited else 0, _num(rec.get(likes)) if likes else 0, line)

    out = []
    for record_id, candidates in groups.items():
        winner = max(candidates, key=rank)
        w_line, w_rec = winner
        for line, rec in candidates:
            if line == w_line:
                continue
            if edited and _ts(rec.get(edited)) != _ts(w_rec.get(edited)):
                rule = "latest edited_at"
            elif likes and _num(rec.get(likes)) != _num(w_rec.get(likes)):
                rule = "most likes"
            else:
                rule = "later row"
            log.add(line, record_id, ("conflicting_duplicate", f"same ID, other values; kept row {w_line} ({rule})"))
        out.append(winner)
    return out


def transform_products(fr: FileFrame) -> Transformed:
    log, rows = _Log(fr), []
    for line, v in _rows(fr):
        pid = _id(log, line, v, "product_id", "product")
        if pid is None:
            continue
        rows.append((line, {
            "product_id": pid,
            "product_name": _field(log, line, v, pid, "product_name", C.clean_name),
            "active_ingredient": _field(log, line, v, pid, "active_ingredient", C.clean_name, True),
            "indication": _field(log, line, v, pid, "indication", C.clean_name),
            "brand_owner": _field(log, line, v, pid, "brand_owner", C.clean_name),
        }))
    kept = _deduplicate(log, rows, "product_id")
    return Transformed("products", [dict(r, line=line) for line, r in kept], log.issues)


def transform_campaigns(fr: FileFrame) -> Transformed:
    log, rows = _Log(fr), []
    for line, v in _rows(fr):
        cid = _id(log, line, v, "campaign_id", "campaign")
        if cid is None:
            continue
        rows.append((line, {
            "campaign_id": cid,
            "product_id": _optional_id(log, line, v, "product_id", "product"),
            "campaign_name": _field(log, line, v, cid, "campaign_name", C.clean_name),
            "channel": _field(log, line, v, cid, "channel", C.clean_channel),
            "start_date": _field(log, line, v, cid, "start_date", C.parse_date),
            "end_date": _field(log, line, v, cid, "end_date", C.parse_date),
            "budget_eur": _field(log, line, v, cid, "budget_eur", C.parse_money),
        }))
    kept = _deduplicate(log, rows, "campaign_id")
    return Transformed("campaigns", [dict(r, line=line) for line, r in kept], log.issues)


def transform_posts(fr: FileFrame) -> Transformed:
    log, rows = _Log(fr), []
    for line, v in _rows(fr):
        pid = _id(log, line, v, "post_id", "post")
        if pid is None:
            continue
        caption, notes = C.clean_text(v.get("caption"))
        for note in notes:
            log.add(line, pid, note, "caption", v.get("caption"))
        rows.append((line, {
            "post_id": pid,
            "campaign_id": _optional_id(log, line, v, "campaign_id", "campaign"),
            "channel": _field(log, line, v, pid, "channel", C.clean_channel),
            "published_at": _field(log, line, v, pid, "published_at", C.parse_datetime),
            "caption": caption or None,
            "likes": _field(log, line, v, pid, "likes", C.parse_count),
            "shares": _field(log, line, v, pid, "shares", C.parse_count),
        }))
    kept = _deduplicate(log, rows, "post_id", likes="likes")
    return Transformed("posts", [dict(r, line=line) for line, r in kept], log.issues)


def transform_comments(fr: FileFrame) -> Transformed:
    log, rows = _Log(fr), []
    for line, v in _rows(fr):
        cid = _id(log, line, v, "comment_id", "comment")
        if cid is None:
            continue
        post_ref = _optional_id(log, line, v, "post_id", "post")
        if post_ref is None:
            log.add(line, cid, ("missing_post_ref", "comment kept without post"), "post_id", "")
        raw_text = v.get("comment_text", "")
        text, notes = C.clean_text(raw_text)
        for note in notes:
            log.add(line, cid, note, "comment_text", raw_text)
        empty = C.is_empty_text(text)
        if empty:
            log.add(line, cid, ("empty_comment", "kept and marked empty; labelled 'other' by rule, not sent to the LLM"),
                    "comment_text", raw_text)
        _, pii = C.redact_pii(text)
        if pii:
            # raw_value stays empty so the issue log does not copy the personal data
            log.add(line, cid, ("pii_detected", f"{' and '.join(pii)} kept in database; masked before LLM and export"),
                    "comment_text")
        rows.append((line, {
            "comment_id": cid,
            "post_ref": post_ref,
            "author_handle": (v.get("author_handle") or "").strip() or None,
            "created_at": _field(log, line, v, cid, "created_at", C.parse_datetime),
            "like_count": _field(log, line, v, cid, "like_count", C.parse_count),
            "edited_at": _field(log, line, v, cid, "edited_at", C.parse_datetime),
            "text_raw": raw_text,
            "text_clean": text,
            "text_hash": C.text_hash(text),
            "is_empty": empty,
        }))
    kept = _deduplicate(log, rows, "comment_id", edited="edited_at", likes="like_count", ignore=("text_raw",))
    return Transformed("comments", [dict(r, line=line) for line, r in kept], log.issues)


TRANSFORMS = {
    "products": transform_products,
    "campaigns": transform_campaigns,
    "posts": transform_posts,
    "comments": transform_comments,
}


def transform_delivery(files: dict[str, FileFrame]) -> dict[str, Transformed]:
    return {kind: TRANSFORMS[kind](fr) for kind, fr in files.items()}


def all_issues(transformed: dict[str, Transformed]) -> list[Issue]:
    return [i for tr in transformed.values() for i in tr.issues]
