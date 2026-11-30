"""Turn raw rows into clean records per table and collect every cleaning decision.

Within one file: exact duplicate rows are dropped; rows sharing an ID are merged
(master data: the later row wins; comments: the highest like count and the newest text).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import NamedTuple

from . import clean as C
from .extract import LINE_COL, FileFrame


class _Row(NamedTuple): # what this does is it represents one raw row of a file: the line number where it starts and its values by standard column name.
    line: int                # line in the source file where the row starts
    values: dict[str, str]   # canonical column -> raw string


@dataclass
class Transformed: # what this does is it holds the clean records of one file and the list of cleaning decisions (issues) made for them.
    kind: str
    records: list[dict]
    issues: list[dict] = field(default_factory=list)


def _issue(issues: list[dict], row: _Row | None, file: str, record_id, column, issue, raw) -> None: # what this does is it adds one entry to the issue list (file, line, record, column, what was wrong and what we did). Does nothing when there is no issue.
    if issue is None:
        return
    issue_type, action = issue
    issues.append({
        "file": file, "row_number": row.line if row else None, "record_id": record_id,
        "column_name": column, "issue_type": issue_type,
        "raw_value": None if raw is None else str(raw)[:500], "action": action,
    })


def _rows(fr: FileFrame) -> list[_Row]: # what this does is it turns the DataFrame of a file into a list of _Row objects (line number + values).
    out = []
    for rec in fr.df.to_dict("records"):
        line = int(rec.pop(LINE_COL))
        out.append(_Row(line, rec))
    return out


def _drop_exact_duplicates(fr: FileFrame, issues: list[dict], id_col: str) -> list[_Row]: # what this does is it removes rows that are exact copies of an earlier row in the same file and logs each one.
    seen: set[tuple] = set()
    out = []
    for row in _rows(fr):
        key = tuple(row.values.values())
        if key in seen:
            _issue(issues, row, fr.file, row.values.get(id_col, "").strip(), None,
                   ("exact_duplicate", "identical row dropped"), None)
            continue
        seen.add(key)
        out.append(row)
    return out


def _last_wins(records: list[tuple[_Row, dict]], key: str, file: str, issues: list[dict]) -> list[dict]: # what this does is it keeps one record per ID for products, campaigns and posts. If an ID appears twice with different values, the later row wins and it is logged.
    by_id: dict[str, dict] = {}
    for row, rec in records:
        if rec[key] in by_id:
            _issue(issues, row, file, rec[key], key, ("duplicate_id", "same ID twice with different values; later row kept"), None)
        by_id[rec[key]] = rec
    return list(by_id.values())


def _file_notes(fr: FileFrame, issues: list[dict]) -> None: # what this does is it copies the file-level notes from extract (renamed columns, unknown columns, encoding fallback) into the issue list.
    for issue_type, raw, action in fr.notes:
        _issue(issues, None, fr.file, None, None, (issue_type, action), raw)


def _id(row, fr, issues, col, kind): # what this does is it cleans the ID in one column of a row and logs the change if the ID had to be normalised.
    raw = row.values.get(col, "")
    value, issue = C.clean_id(raw, kind)
    _issue(issues, row, fr.file, value or raw, col, issue, raw)
    return value


def _field(row, fr, issues, record_id, col, fn, *args): # what this does is it cleans one column of a row with the given cleaning function and logs the issue it returns, if any.
    raw = row.values.get(col, "")
    value, issue = fn(raw, *args)
    _issue(issues, row, fr.file, record_id, col, issue, raw)
    return value


def transform_products(fr: FileFrame) -> Transformed: # what this does is it cleans products.csv: IDs, names and ingredients, drops duplicates and returns one record per product.
    issues: list[dict] = []
    _file_notes(fr, issues)
    recs = []
    for row in _drop_exact_duplicates(fr, issues, "product_id"):
        pid = _id(row, fr, issues, "product_id", "product")
        if pid is None:
            continue
        recs.append((row, {
            "product_id": pid,
            "product_name": _field(row, fr, issues, pid, "product_name", C.clean_name),
            "active_ingredient": _field(row, fr, issues, pid, "active_ingredient", C.clean_name, True),
            "indication": _field(row, fr, issues, pid, "indication", C.clean_name),
            "brand_owner": _field(row, fr, issues, pid, "brand_owner", C.clean_name),
        }))
    return Transformed("products", _last_wins(recs, "product_id", fr.file, issues), issues)


def transform_campaigns(fr: FileFrame) -> Transformed: # what this does is it cleans campaigns.csv: IDs, product references, channel, start/end dates and budget, and returns one record per campaign.
    issues: list[dict] = []
    _file_notes(fr, issues)
    recs = []
    for row in _drop_exact_duplicates(fr, issues, "campaign_id"):
        cid = _id(row, fr, issues, "campaign_id", "campaign")
        if cid is None:
            continue
        product_id = None
        if row.values.get("product_id", "").strip():
            product_id = _id(row, fr, issues, "product_id", "product")
        recs.append((row, {
            "campaign_id": cid,
            "product_id": product_id,
            "campaign_name": _field(row, fr, issues, cid, "campaign_name", C.clean_name),
            "channel": _field(row, fr, issues, cid, "channel", C.clean_channel),
            "start_date": _field(row, fr, issues, cid, "start_date", C.parse_date),
            "end_date": _field(row, fr, issues, cid, "end_date", C.parse_date),
            "budget_eur": _field(row, fr, issues, cid, "budget_eur", C.parse_money),
        }))
    return Transformed("campaigns", _last_wins(recs, "campaign_id", fr.file, issues), issues)


def transform_posts(fr: FileFrame) -> Transformed: # what this does is it cleans posts.csv: IDs, campaign references, channel, publish time, caption and like/share counts, and returns one record per post.
    issues: list[dict] = []
    _file_notes(fr, issues)
    recs = []
    for row in _drop_exact_duplicates(fr, issues, "post_id"):
        pid = _id(row, fr, issues, "post_id", "post")
        if pid is None:
            continue
        campaign_id = None
        if row.values.get("campaign_id", "").strip():
            campaign_id = _id(row, fr, issues, "campaign_id", "campaign")
        caption, text_issues = C.clean_text(row.values.get("caption"))
        for issue in text_issues:
            _issue(issues, row, fr.file, pid, "caption", issue, row.values.get("caption"))
        recs.append((row, {
            "post_id": pid,
            "campaign_id": campaign_id,
            "channel": _field(row, fr, issues, pid, "channel", C.clean_channel),
            "published_at": _field(row, fr, issues, pid, "published_at", C.parse_datetime),
            "caption": caption or None,
            "likes": _field(row, fr, issues, pid, "likes", C.parse_count),
            "shares": _field(row, fr, issues, pid, "shares", C.parse_count),
        }))
    return Transformed("posts", _last_wins(recs, "post_id", fr.file, issues), issues)


def transform_comments(fr: FileFrame) -> Transformed: # what this does is it cleans comments.csv: IDs, post reference, dates, likes and the comment text (plus its hash). If a comment appears twice it keeps the newest text and the highest like count.
    issues: list[dict] = []
    _file_notes(fr, issues)
    by_id: dict[str, dict] = {}
    for row in _drop_exact_duplicates(fr, issues, "comment_id"):
        cid = _id(row, fr, issues, "comment_id", "comment")
        if cid is None:
            continue
        post_ref = None
        if row.values.get("post_id", "").strip():
            post_ref = _id(row, fr, issues, "post_id", "post")
        else:
            _issue(issues, row, fr.file, cid, "post_id", ("missing_post_ref", "comment kept without post"), "")
        raw_text = row.values.get("comment_text", "")
        text, text_issues = C.clean_text(raw_text)
        for issue in text_issues:
            _issue(issues, row, fr.file, cid, "comment_text", issue, raw_text)
        empty = C.is_empty_text(text)
        if empty:
            _issue(issues, row, fr.file, cid, "comment_text",
                   ("empty_comment", "kept; labelled 'other' by rule, not sent to the LLM"), raw_text)
        rec = {
            "comment_id": cid,
            "post_ref": post_ref,
            "author_handle": (row.values.get("author_handle") or "").strip() or None,
            "created_at": _field(row, fr, issues, cid, "created_at", C.parse_datetime),
            "like_count": _field(row, fr, issues, cid, "like_count", C.parse_count),
            "edited_at": _field(row, fr, issues, cid, "edited_at", C.parse_datetime),
            "text_raw": raw_text,
            "text_clean": text,
            "text_hash": C.text_hash(text),
            "is_empty": empty,
            "line": row.line,
        }
        prev = by_id.get(cid)
        if prev is None:
            by_id[cid] = rec
            continue
        # Same comment exported twice: newest text, highest like count.
        newer = rec if _ts(rec["edited_at"]) >= _ts(prev["edited_at"]) else prev
        likes = [x for x in (prev["like_count"], rec["like_count"]) if x is not None]
        merged = dict(newer, like_count=max(likes) if likes else None)
        _issue(issues, row, fr.file, cid, "like_count",
               ("duplicate_id_merged", "same comment twice; kept newest text and highest like count"),
               f"{prev['like_count']} / {rec['like_count']}")
        by_id[cid] = merged
    return Transformed("comments", list(by_id.values()), issues)


def _ts(dt: datetime | None) -> float: # what this does is it turns a datetime into a number for comparing; an empty date counts as the oldest possible.
    return dt.timestamp() if dt else float("-inf")


TRANSFORMS = {
    "products": transform_products,
    "campaigns": transform_campaigns,
    "posts": transform_posts,
    "comments": transform_comments,
}


def transform_delivery(files: dict[str, FileFrame]) -> dict[str, Transformed]: # what this does is it runs the right transform function for every file in the delivery.
    return {kind: TRANSFORMS[kind](fr) for kind, fr in files.items()}
