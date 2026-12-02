"""Write output/classified_comments.csv and output/report.html (one self-contained static page)."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from sqlalchemy.engine import Connection, Engine

from . import results as R
from .safety import SENTIMENTS
from .topics import TOPIC_NAMES

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
TEMPLATE = "report.html.j2"
CSV_NAME = "classified_comments.csv"
HTML_NAME = "report.html"


def build_context(conn: Connection, now: datetime | None = None, rows: list[R.CommentRow] | None = None) -> dict:
    rows = rows if rows is not None else R.comment_rows(conn)
    review = R.review_items(conn, rows)
    return {
        "generated_at": now or datetime.now(timezone.utc),
        "headline": R.headline(conn, rows, review),
        "sentiments": SENTIMENTS,
        "topics": TOPIC_NAMES,
        "campaigns": R.sentiment_per_campaign(rows),
        "products": R.side_effects_per_product(conn, rows),
        "topics_per_product": R.topics_per_product(rows),
        "review": review,
        "why_order": [w for w in R.WHY_ORDER if any(w in i.why for i in review)],
        "review_products": sorted({i.product for i in review}),
        "quality": R.quality_log(conn),
        "deliveries": R.delivery_history(conn),
        "runs": R.run_history(conn),
    }


def _date(value, fmt: str = "%Y-%m-%d") -> str:
    return value.strftime(fmt) if value else ""


def render(context: dict) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), autoescape=select_autoescape(["html", "j2"]),
                      undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    env.filters["date"] = _date
    return env.get_template(TEMPLATE).render(**context)


def write_outputs(engine: Engine, out_dir: Path | str = "output", now: datetime | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with engine.connect() as conn:
        rows = R.comment_rows(conn)
        n = R.export_csv(conn, out_dir / CSV_NAME, rows)
        context = build_context(conn, now, rows)
    html = render(context)
    (out_dir / HTML_NAME).write_text(html, encoding="utf-8")
    return {"csv": out_dir / CSV_NAME, "html": out_dir / HTML_NAME, "rows": n,
            "review": len(context["review"]), "flagged": context["headline"]["flagged"]}
