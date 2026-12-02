"""Read the results back out of the database: the CSV export and the data behind the report.

Queries are plain SQLAlchemy Core selects; counting happens in Python (a few thousand rows), so the
same code runs on SQLite and PostgreSQL. Nothing here calls an LLM or changes the database.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from sqlalchemy import and_, func, select
from sqlalchemy.engine import Connection

from . import db
from .clean import redact_pii
from .openfda import ingredient_key
from .safety import SENTIMENTS, scan
from .topics import TOPIC_NAMES

CSV_COLUMNS = ["comment_id", "topic", "sentiment", "side_effect_flag", "reason"]
NOT_CLASSIFIED_REASON = "Not classified yet; flagged for human review."

# Why a comment is on the review list (shown as chips, filterable)
WHY_LLM = "LLM"
WHY_NET = "safety net"
WHY_EARLIER = "earlier version"
WHY_FAILURE = "failure"
WHY_NOT_CLASSIFIED = "not classified"
WHY_UNKNOWN_POST = "unknown post"
WHY_OFFLINE = "offline rules"     # keyword labels from --llm offline (demo runs)
WHY_ORDER = [WHY_FAILURE, WHY_NOT_CLASSIFIED, WHY_LLM, WHY_OFFLINE, WHY_NET, WHY_EARLIER, WHY_UNKNOWN_POST]


@dataclass
class CommentRow:
    comment_id: str
    text: str                          # current cleaned text
    text_hash: str
    version_no: int
    is_empty: bool
    created_at: datetime | None
    edited_at: datetime | None
    post_id: str | None
    missing_post_ref: str | None
    campaign_id: str | None
    campaign_name: str | None
    product_id: str | None
    product_name: str | None
    ingredient: str | None
    indication: str | None
    cls: dict | None                   # classification row of the current text, None if not classified yet

    @property
    def label(self) -> dict:
        """Final label of the current text; a text not classified yet counts as a possible side effect."""
        if self.cls is None:
            return {"topic": "side_effect", "sentiment": "neutral", "side_effect_flag": True,
                    "reason": NOT_CLASSIFIED_REASON, "reported_effects": [], "status": None}
        c = self.cls
        return {"topic": c["topic"], "sentiment": c["sentiment"], "side_effect_flag": bool(c["side_effect_flag"]),
                "reason": c["reason"], "reported_effects": _json_list(c["reported_effects"]), "status": c["status"]}

    @property
    def on_known_post(self) -> bool:
        return self.post_id is not None


def _json_list(value) -> list:
    if not value:
        return []
    try:
        out = json.loads(value)
    except ValueError:
        return []
    return out if isinstance(out, list) else []


def comment_rows(conn: Connection) -> list[CommentRow]:
    c, v, cl = db.comments, db.comment_versions, db.classifications
    p, cp, pr = db.posts, db.campaigns, db.products
    stmt = (
        select(c.c.comment_id, c.c.current_text_hash, c.c.current_version_no, c.c.is_empty, c.c.created_at,
               c.c.edited_at, c.c.post_id, c.c.missing_post_ref, v.c.text_clean,
               cp.c.campaign_id, cp.c.campaign_name, pr.c.product_id, pr.c.product_name,
               pr.c.active_ingredient, pr.c.indication)
        .join(v, and_(v.c.comment_id == c.c.comment_id, v.c.version_no == c.c.current_version_no))
        .outerjoin(p, p.c.post_id == c.c.post_id)
        .outerjoin(cp, cp.c.campaign_id == p.c.campaign_id)
        .outerjoin(pr, pr.c.product_id == cp.c.product_id)
        .order_by(c.c.comment_id)
    )
    labels = {r["text_hash"]: dict(r) for r in conn.execute(select(cl)).mappings()}
    return [CommentRow(r.comment_id, r.text_clean or "", r.current_text_hash, r.current_version_no,
                       bool(r.is_empty), r.created_at, r.edited_at, r.post_id, r.missing_post_ref,
                       r.campaign_id, r.campaign_name, r.product_id, r.product_name, r.active_ingredient,
                       r.indication, labels.get(r.current_text_hash))
            for r in conn.execute(stmt)]


# ---------------------------------------------------------------- CSV

def export_csv(conn: Connection, path: Path | str, rows: list[CommentRow] | None = None) -> int:
    """output/classified_comments.csv: one row per comment, label of its current text."""
    rows = rows if rows is not None else comment_rows(conn)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for r in rows:
            lab = r.label
            w.writerow([r.comment_id, lab["topic"], lab["sentiment"],
                        "true" if lab["side_effect_flag"] else "false", lab["reason"]])
    return len(rows)


# ---------------------------------------------------------------- review list

@dataclass
class EarlierVersion:
    version_no: int
    text: str
    seen_in: str | None                # delivery name
    terms: list[str]                   # what flagged it (model effects and/or safety-net terms)


@dataclass
class ReviewItem:
    comment_id: str
    text: str                          # masked
    created_at: datetime | None
    edited_at: datetime | None
    reason: str
    reported_effects: list[str]
    why: list[str]
    post: str
    campaign: str
    product: str
    product_id: str | None
    earlier: list[EarlierVersion] = field(default_factory=list)
    model: str | None = None           # the model that labelled the current text (None: rule or none yet)


def _earlier_flagged(conn: Connection, rows: list[CommentRow]) -> dict[str, list[EarlierVersion]]:
    """Sticky review: earlier versions that were flagged (by classification or by the safety net)."""
    v, cl, d = db.comment_versions, db.classifications, db.deliveries
    by_id = {r.comment_id: r for r in rows}
    stmt = (select(v.c.comment_id, v.c.version_no, v.c.text_clean, v.c.text_hash, d.c.name,
                   cl.c.side_effect_flag, cl.c.reported_effects)
            .join(d, d.c.delivery_id == v.c.delivery_id)
            .outerjoin(cl, cl.c.text_hash == v.c.text_hash)
            .order_by(v.c.comment_id, v.c.version_no))
    out: dict[str, list[EarlierVersion]] = defaultdict(list)
    for r in conn.execute(stmt):
        cur = by_id.get(r.comment_id)
        if cur is None or r.version_no >= cur.version_no or r.text_hash == cur.text_hash:
            continue
        terms = [m.term for m in scan(r.text_clean or "", cur.indication)]
        if r.side_effect_flag:
            terms = list(dict.fromkeys(_json_list(r.reported_effects) + terms)) or ["flagged"]
        if terms:
            masked, _ = redact_pii(r.text_clean or "")
            out[r.comment_id].append(EarlierVersion(r.version_no, masked, r.name, terms))
    return out


def _labelled_by(r: CommentRow) -> str | None:
    """Model name of a successful label of the current text (Gemini, Ollama, ...)."""
    if r.cls is None or r.cls["status"] in ("failed", "rule"):
        return None
    return r.cls.get("model")


def review_items(conn: Connection, rows: list[CommentRow] | None = None) -> list[ReviewItem]:
    rows = rows if rows is not None else comment_rows(conn)
    earlier = _earlier_flagged(conn, rows)
    items = []
    for r in rows:
        lab, why = r.label, []
        if r.cls is None:
            why.append(WHY_NOT_CLASSIFIED)
        elif r.cls["status"] == "failed":
            why.append(WHY_FAILURE)
        elif lab["side_effect_flag"]:
            model = WHY_OFFLINE if r.cls["status"] == "offline" else WHY_LLM
            if r.cls["llm_flag"] or r.cls["llm_topic"] == "side_effect":
                why.append(model)
            if r.cls["safety_added"]:
                why.append(WHY_NET)
            if not why:                                   # flag set by the flag/topic consistency rule
                why.append(model)
        if r.comment_id in earlier:
            why.append(WHY_EARLIER)
        if not r.on_known_post:
            why.append(WHY_UNKNOWN_POST)
        if not why:
            continue
        if r.on_known_post:
            post, campaign, product = r.post_id, r.campaign_name or r.campaign_id or "unknown", \
                r.product_name or r.product_id or "unknown"
        else:
            post = f"post {r.missing_post_ref} not in data" if r.missing_post_ref else "no post ID in data"
            campaign = product = "unknown"
        masked, _ = redact_pii(r.text)
        items.append(ReviewItem(r.comment_id, masked, r.created_at, r.edited_at, lab["reason"] or "",
                                lab["reported_effects"], why, post, campaign, product,
                                r.product_id if r.on_known_post else None, earlier.get(r.comment_id, []),
                                _labelled_by(r)))
    urgent = {WHY_FAILURE, WHY_NOT_CLASSIFIED}
    items.sort(key=lambda i: i.comment_id, reverse=True)
    items.sort(key=lambda i: i.created_at.timestamp() if i.created_at else 0, reverse=True)
    items.sort(key=lambda i: not (urgent & set(i.why)))
    return items


# ---------------------------------------------------------------- aggregates

def _counted(rows: list[CommentRow]) -> list[CommentRow]:
    """Comments that count in the charts: on a known campaign, not empty/deleted."""
    return [r for r in rows if r.campaign_id and not r.is_empty]


def sentiment_per_campaign(rows: list[CommentRow]) -> list[dict]:
    groups: dict[str, dict] = {}
    for r in _counted(rows):
        g = groups.setdefault(r.campaign_id, {"campaign_id": r.campaign_id, "name": r.campaign_name or r.campaign_id,
                                              "product": r.product_name or r.product_id or "unknown",
                                              "counts": Counter(), "total": 0})
        g["counts"][r.label["sentiment"]] += 1
        g["total"] += 1
    out = []
    for g in sorted(groups.values(), key=lambda g: (g["product"], g["campaign_id"])):
        g["parts"] = [{"sentiment": s, "count": g["counts"][s],
                       "pct": round(100 * g["counts"][s] / g["total"], 1) if g["total"] else 0}
                      for s in SENTIMENTS]
        out.append(g)
    return out


def topics_per_product(rows: list[CommentRow]) -> list[dict]:
    groups: dict[str, dict] = {}
    for r in _counted(rows):
        g = groups.setdefault(r.product_id or "?", {"product": r.product_name or r.product_id or "unknown",
                                                     "counts": Counter(), "total": 0})
        g["counts"][r.label["topic"]] += 1
        g["total"] += 1
    return [{"product": g["product"], "total": g["total"], "counts": [g["counts"][t] for t in TOPIC_NAMES]}
            for g in sorted(groups.values(), key=lambda g: g["product"])]


def side_effects_per_product(conn: Connection, rows: list[CommentRow]) -> list[dict]:
    """Flagged comments and the effects they name, next to openFDA's top reactions for the ingredient."""
    pr, fda, fetches = db.products, db.openfda_reactions, db.openfda_fetches
    fda_rows = defaultdict(list)
    for r in conn.execute(select(fda).order_by(fda.c.ingredient, fda.c.rank)).mappings():
        fda_rows[r["ingredient"]].append(dict(r))
    fetch_info = {r["ingredient"]: dict(r) for r in conn.execute(select(fetches)).mappings()}

    flagged = Counter()
    effects: dict[str, Counter] = defaultdict(Counter)
    total = Counter()
    for r in _counted(rows):
        total[r.product_id] += 1
        if r.label["side_effect_flag"]:
            flagged[r.product_id] += 1
            for t in r.label["reported_effects"]:
                effects[r.product_id][str(t).strip().upper()] += 1

    out = []
    for p in conn.execute(select(pr).order_by(pr.c.product_name, pr.c.product_id)).mappings():
        key = ingredient_key(p["active_ingredient"])
        ours = effects[p["product_id"]].most_common(15)
        theirs = fda_rows.get(key, [])
        fda_terms = {t["term"].upper() for t in theirs if not t["is_use_term"]}
        overlap = {t for t, _ in ours} & fda_terms
        info = fetch_info.get(key) or {}
        out.append({
            "product_id": p["product_id"], "product": p["product_name"] or p["product_id"],
            "ingredient": p["active_ingredient"], "indication": p["indication"],
            "comments": total[p["product_id"]], "flagged": flagged[p["product_id"]],
            "ours": [{"term": t, "count": n, "shared": t in overlap} for t, n in ours],
            "openfda": [{"term": t["term"], "count": t["count"], "use": bool(t["is_use_term"]),
                         "shared": t["term"].upper() in overlap} for t in theirs],
            "overlap": sorted(overlap),
            "fda_source": theirs[0]["source"] if theirs else None,
            "fda_last_updated": theirs[0]["last_updated"] if theirs else None,
            "fda_status": info.get("status"),
        })
    return out


def headline(conn: Connection, rows: list[CommentRow], review: list[ReviewItem]) -> dict:
    labels = [r.label for r in rows]
    return {
        "comments": len(rows),
        "products": conn.execute(select(func.count()).select_from(db.products)).scalar_one(),
        "campaigns": conn.execute(select(func.count()).select_from(db.campaigns)).scalar_one(),
        "posts": conn.execute(select(func.count()).select_from(db.posts)).scalar_one(),
        "deliveries": conn.execute(select(func.count()).select_from(db.deliveries)).scalar_one(),
        "flagged": sum(lab["side_effect_flag"] for lab in labels),
        "review": len(review),
        "failed": sum(lab["status"] == "failed" for lab in labels),
        "not_classified": sum(r.cls is None for r in rows),
        "offline": sum(lab["status"] == "offline" for lab in labels),
        "no_model_call": dict(Counter(r.cls["label_source"] for r in rows
                                      if r.cls and r.cls.get("label_source") in NO_MODEL_CALL)),
        "by_model": dict(Counter(m for m in map(_labelled_by, rows) if m).most_common()),
        "orphans": sum(not r.on_known_post for r in rows),
        "empty": sum(r.is_empty for r in rows),
        "issues": conn.execute(select(func.count()).select_from(db.data_quality_issues)).scalar_one(),
    }


def quality_log(conn: Connection, examples: int = 5) -> list[dict]:
    q, d = db.data_quality_issues, db.deliveries
    stmt = (select(q, d.c.name.label("delivery")).join(d, d.c.delivery_id == q.c.delivery_id)
            .order_by(q.c.delivery_id, q.c.table_name, q.c.issue_type, q.c.row_number, q.c.issue_id))
    groups: dict[tuple, dict] = {}
    for r in conn.execute(stmt).mappings():
        k = (r["delivery"], r["table_name"], r["issue_type"])
        g = groups.setdefault(k, {"delivery": k[0], "table": k[1], "issue": k[2], "action": r["action"],
                                  "count": 0, "examples": []})
        g["count"] += 1
        if len(g["examples"]) < examples:
            g["examples"].append({"record": r["record_id"], "row": r["row_number"], "column": r["column_name"],
                                  "raw": r["raw_value"], "file": r["file"]})
    return list(groups.values())


NO_MODEL_CALL = ("rule", "dedup", "empty")     # label_source values that needed no model call


def delivery_history(conn: Connection) -> list[dict]:
    d, c, v, q = db.deliveries, db.comments, db.comment_versions, db.data_quality_issues
    cl = db.classifications
    first_seen = (select(v.c.text_hash, func.min(v.c.delivery_id).label("delivery_id"))
                  .group_by(v.c.text_hash).subquery())
    by_source: dict[int, Counter] = {}
    for delivery_id, source in conn.execute(select(first_seen.c.delivery_id, cl.c.label_source)
                                            .join(cl, cl.c.text_hash == first_seen.c.text_hash)):
        by_source.setdefault(delivery_id, Counter())[source] += 1
    new_comments = dict(conn.execute(select(c.c.first_delivery_id, func.count()).group_by(c.c.first_delivery_id)).all())
    new_versions = dict(conn.execute(select(v.c.delivery_id, func.count()).where(v.c.version_no > 1)
                                     .group_by(v.c.delivery_id)).all())
    issues = dict(conn.execute(select(q.c.delivery_id, func.count()).group_by(q.c.delivery_id)).all())
    out = []
    for r in conn.execute(select(d).order_by(d.c.delivery_id)).mappings():
        try:
            counts = json.loads(r["row_counts"] or "{}")
        except ValueError:
            counts = {}
        out.append({"id": r["delivery_id"], "name": r["name"], "first_loaded": r["first_loaded_at"],
                    "last_loaded": r["last_loaded_at"], "rows": counts,
                    "new_comments": new_comments.get(r["delivery_id"], 0),
                    "edited": new_versions.get(r["delivery_id"], 0),
                    "issues": issues.get(r["delivery_id"], 0),
                    "sent_to_model": by_source.get(r["delivery_id"], Counter())["llm"],
                    "no_model_call": sum(by_source.get(r["delivery_id"], Counter())[s] for s in NO_MODEL_CALL)})
    return out


def run_history(conn: Connection, limit: int = 20) -> list[dict]:
    """The latest runs of main.py, newest first, with the numbers their console summary printed."""
    r, d = db.runs, db.deliveries
    q = (select(r, d.c.name.label("delivery")).outerjoin(d, d.c.delivery_id == r.c.delivery_id)
         .order_by(r.c.run_id.desc()).limit(limit))
    out = []
    for row in conn.execute(q).mappings():
        try:
            stats = json.loads(row["stats"] or "{}")
        except ValueError:
            stats = {}
        c = stats.get("classification") or {}
        no_call = c.get("rules", 0) + c.get("dedup", 0) + c.get("dedup_earlier", 0) + c.get("rule", 0)
        out.append({"id": row["run_id"], "started": row["started_at"], "finished": row["finished_at"],
                    "command": row["command"], "delivery": row["delivery"], "model": row["model"],
                    "exit_code": row["exit_code"], "sent": c.get("sent", 0), "ok": c.get("ok", 0),
                    "failed": c.get("failed", 0), "no_model_call": no_call,
                    "by_model": c.get("by_model") or {}, "error": stats.get("error")})
    return out

