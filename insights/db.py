"""Database schema and helpers (SQLAlchemy Core, works on SQLite and PostgreSQL)."""
from __future__ import annotations

import os
from typing import Iterable

from sqlalchemy import (
    Boolean, Column, Date, DateTime, ForeignKey, Integer, MetaData, Numeric, String, Table, Text,
    UniqueConstraint, create_engine, event, func,
)
from sqlalchemy.engine import Connection, Engine

DEFAULT_URL = "sqlite:///insights.db"

metadata = MetaData()

deliveries = Table(
    "deliveries", metadata,
    Column("delivery_id", Integer, primary_key=True, autoincrement=True),
    Column("name", String(200), nullable=False, unique=True),   # folder name, e.g. delivery_1
    Column("folder", Text, nullable=False),
    Column("files_hash", String(64)),
    Column("first_loaded_at", DateTime(timezone=True), nullable=False),
    Column("last_loaded_at", DateTime(timezone=True), nullable=False),
    Column("row_counts", Text),                                  # JSON with raw row counts per file
)

products = Table(
    "products", metadata,
    Column("product_id", String(20), primary_key=True),
    Column("product_name", Text),
    Column("active_ingredient", Text),
    Column("indication", Text),
    Column("brand_owner", Text),
    Column("last_delivery_id", Integer, ForeignKey("deliveries.delivery_id")),
)

campaigns = Table(
    "campaigns", metadata,
    Column("campaign_id", String(20), primary_key=True),
    Column("product_id", String(20), ForeignKey("products.product_id"), nullable=True),
    Column("campaign_name", Text),
    Column("channel", String(50)),
    Column("start_date", Date),
    Column("end_date", Date),
    Column("budget_eur", Numeric(12, 2)),
    Column("last_delivery_id", Integer, ForeignKey("deliveries.delivery_id")),
)

posts = Table(
    "posts", metadata,
    Column("post_id", String(20), primary_key=True),
    Column("campaign_id", String(20), ForeignKey("campaigns.campaign_id"), nullable=True),
    Column("channel", String(50)),
    Column("published_at", DateTime(timezone=True)),
    Column("caption", Text),
    Column("likes", Integer),
    Column("shares", Integer),
    Column("last_delivery_id", Integer, ForeignKey("deliveries.delivery_id")),
)

comments = Table(
    "comments", metadata,
    Column("comment_id", String(20), primary_key=True),
    # post_ref: cleaned post ID exactly as delivered (no FK, may point to a post we don't have yet).
    # post_id:  set only once that post exists, so the foreign key always holds.
    Column("post_ref", String(20)),
    Column("post_id", String(20), ForeignKey("posts.post_id"), nullable=True),
    Column("author_handle", Text),
    Column("created_at", DateTime(timezone=True)),
    Column("like_count", Integer),
    Column("edited_at", DateTime(timezone=True)),
    # Joined to classifications.text_hash on read; not an FK because a comment exists before
    # its text has been classified.
    Column("current_text_hash", String(64), nullable=False),
    Column("current_version_no", Integer, nullable=False),
    Column("is_empty", Boolean, nullable=False, default=False),
    Column("first_delivery_id", Integer, ForeignKey("deliveries.delivery_id")),
    Column("last_delivery_id", Integer, ForeignKey("deliveries.delivery_id")),
)

comment_versions = Table(
    "comment_versions", metadata,
    Column("version_id", Integer, primary_key=True, autoincrement=True),
    Column("comment_id", String(20), ForeignKey("comments.comment_id"), nullable=False),
    Column("version_no", Integer, nullable=False),
    Column("text_raw", Text),
    Column("text_clean", Text),
    Column("text_hash", String(64), nullable=False),
    Column("edited_at", DateTime(timezone=True)),
    Column("delivery_id", Integer, ForeignKey("deliveries.delivery_id"), nullable=False),
    Column("seen_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("comment_id", "version_no", name="uq_comment_version"),
)

classifications = Table(
    "classifications", metadata,
    Column("text_hash", String(64), primary_key=True),
    Column("text_masked", Text),          # the text the LLM saw (personal data masked)
    Column("topic", String(30)),
    Column("sentiment", String(10)),
    Column("llm_flag", Boolean),
    Column("safety_flag", Boolean),
    Column("side_effect_flag", Boolean),  # llm_flag OR safety_flag
    Column("reason", Text),
    Column("status", String(10), nullable=False),  # ok | failed | rule
    Column("model", String(100)),
    Column("prompt_hash", String(64)),
    Column("classified_at", DateTime(timezone=True)),
)

openfda_reactions = Table(
    "openfda_reactions", metadata,
    Column("product_id", String(20), ForeignKey("products.product_id"), primary_key=True),
    Column("reaction", String(200), primary_key=True),
    Column("ingredient_query", Text),
    Column("report_count", Integer),
    Column("rank", Integer),
    Column("fetched_at", DateTime(timezone=True)),
)

data_quality_issues = Table(
    "data_quality_issues", metadata,
    Column("issue_id", Integer, primary_key=True, autoincrement=True),
    Column("delivery_id", Integer, ForeignKey("deliveries.delivery_id"), nullable=False),
    Column("file", String(100)),
    Column("row_number", Integer),
    Column("record_id", String(50)),
    Column("column_name", String(50)),
    Column("issue_type", String(50), nullable=False),
    Column("raw_value", Text),
    Column("action", Text),
)


def get_engine(url: str | None = None) -> Engine: # what this does is it creates the database connection from DATABASE_URL (SQLite by default) and, for SQLite, switches on foreign key checks.
    url = url or os.environ.get("DATABASE_URL", DEFAULT_URL)
    engine = create_engine(url, future=True)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def _fk_on(dbapi_conn, _record): # what this does is it runs on every new SQLite connection and turns on foreign key checks, which SQLite ignores unless asked.
            dbapi_conn.execute("PRAGMA foreign_keys=ON")
    return engine


def init_db(engine: Engine) -> None: # what this does is it creates all tables that don't exist yet. Existing tables and data are left alone.
    metadata.create_all(engine)


def _dialect_insert(conn: Connection): # what this does is it returns the INSERT construct of the database in use (SQLite or PostgreSQL), because only those support the ON CONFLICT upsert.
    name = conn.dialect.name
    if name == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    elif name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        raise NotImplementedError(f"upsert not supported for {name}")
    return insert


def upsert(conn: Connection, table: Table, rows: Iterable[dict], keys: list[str],
           keep_existing_when_null: bool = True) -> None: # what this does is it inserts rows, or updates them when the primary key already exists. By default an empty value in the new row never overwrites a value we already have.
    """Insert rows, or update them when the key exists.

    With keep_existing_when_null, a NULL in the new row never overwrites a known value
    (a later export saying "N/A" does not erase data we already have).
    """
    rows = list(rows)
    if not rows:
        return
    insert = _dialect_insert(conn)
    stmt = insert(table)
    update_cols = [c for c in rows[0] if c not in keys]
    if keep_existing_when_null:
        set_ = {c: func.coalesce(stmt.excluded[c], table.c[c]) for c in update_cols}
    else:
        set_ = {c: stmt.excluded[c] for c in update_cols}
    stmt = stmt.on_conflict_do_update(index_elements=keys, set_=set_) if set_ else stmt.on_conflict_do_nothing(index_elements=keys)
    conn.execute(stmt, rows)
