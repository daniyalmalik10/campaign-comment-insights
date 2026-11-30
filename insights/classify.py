"""Classify comment texts with an LLM (or offline keyword rules), then apply the safety net.

Classification is stored per normalised text (classifications.text_hash), so a text is sent once,
however many comments share it, and never again unless its last attempt failed. Empty and deleted
comments are labelled by rule without a call.

Providers:
  anthropic  Claude via the official SDK; model LLM_MODEL (default claude-opus-5-5), effort LLM_EFFORT
             (default low), structured JSON output with a schema, batches of 25, LLM_CONCURRENCY
             (default 4) batches in parallel.
  offline    keyword rules, no API key; for tests and demos. Its labels are replaced on the next
             anthropic run.

A failed batch never loses a comment: its texts are stored with status 'failed', flagged as possible
side effects for human review, and retried on the next run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import and_, or_, select
from sqlalchemy.engine import Connection, Engine

from . import db
from .clean import redact_pii
from .safety import SENTIMENTS, TOPICS, apply_safety_net, scan

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "classify_comments.md"
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
BATCH_SIZE = 25
DEFAULT_CONCURRENCY = 4
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ConfigError(Exception):
    """The provider cannot work at all (no credentials, unknown model, rejected request shape).

    Not a comment failure: the run stops and nothing is flagged, so a missing key cannot flood the
    review list.
    """


class BatchError(Exception):
    """One batch could not be classified; its texts are stored as failed and retried next run."""


class Label(BaseModel):
    """One result item as the prompt asks for it; every model answer is validated against this."""
    model_config = ConfigDict(extra="forbid")

    id: str
    topic: Literal["effect", "side_effect", "price_availability", "usage_question", "other", "spam"]
    sentiment: Literal["positive", "neutral", "negative"]
    side_effect_flag: bool
    reason: str = Field(min_length=1)
    reported_effects: list[str]


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "topic": {"type": "string", "enum": list(TOPICS)},
                    "sentiment": {"type": "string", "enum": list(SENTIMENTS)},
                    "side_effect_flag": {"type": "boolean"},
                    "reason": {"type": "string"},
                    "reported_effects": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "topic", "sentiment", "side_effect_flag", "reason", "reported_effects"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["results"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Item:
    """One distinct text to classify, with the context of a comment that uses it."""
    text_hash: str
    comment_id: str
    text: str                    # cleaned text with personal data masked
    product: str | None
    ingredient: str | None
    indication: str | None

    def payload(self) -> dict:
        return {"id": self.comment_id, "product": self.product, "ingredient": self.ingredient,
                "indication": self.indication, "text": self.text}


def load_prompt(path: Path = PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8")


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- providers

class AnthropicProvider:
    name = "anthropic"
    status = "ok"

    def __init__(self, client=None, model: str | None = None, effort: str | None = None, prompt: str | None = None):
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
        self.effort = effort or os.environ.get("LLM_EFFORT") or DEFAULT_EFFORT
        self.prompt = prompt or load_prompt()
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=3, timeout=180.0)
        return self._client

    def classify(self, items: list[Item]) -> list:
        import anthropic

        user = "Classify these comments:\n" + json.dumps([i.payload() for i in items], ensure_ascii=False)
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                betas=[FALLBACK_BETA],
                fallbacks="default",       # policy refusals are retried on the model's default fallback
                system=[{"type": "text", "text": self.prompt, "cache_control": {"type": "ephemeral"}}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
                messages=[{"role": "user", "content": user}],
            )
        except TypeError as e:                            # the SDK found no credentials
            if "authentication" in str(e).lower():
                raise ConfigError(f"no Anthropic credentials: {e}") from e
            raise
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise ConfigError(f"Anthropic rejected the credentials: {e.message}") from e
        except anthropic.NotFoundError as e:
            raise ConfigError(f"model {self.model!r} not found: {e.message}") from e
        except anthropic.BadRequestError as e:
            raise ConfigError(f"Anthropic rejected the request: {e.message}") from e
        # Rate limits, 5xx and connection errors were already retried by the SDK; if they still
        # fail, they propagate and the batch is stored as failed.

        if response.stop_reason != "end_turn":
            raise BatchError(f"stop_reason {response.stop_reason}")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise BatchError("no text block in the response")
        try:
            return json.loads(text)["results"]
        except (ValueError, KeyError, TypeError) as e:
            raise BatchError(f"response is not the expected JSON: {e}") from e


_SPAM = re.compile(r"https?://|www\.|bit\.ly|\.biz\b|link in bio|dm me|follow for follow|crypto|verdiene|"
                   r"gewinnspiel|klick hier|cheap pills|no prescription|hot singles|buy followers", re.I)
_PRICE = re.compile(r"preis|teuer|günstig|billig|euro\b|€|rabatt|packung|kaufen|apotheke|vorrätig|ausverkauft|"
                    r"\bdm\b|price|expensive|cheap|discount|\bbuy\b|in stock|sold out|available in", re.I)
_QUESTION = re.compile(r"\b(wie|wann|wo|darf|kann man|kann ich|ab welchem|vor oder nach|soll|how|when|can i|"
                       r"is it (safe|ok)|should|ist es)\b", re.I)
_EFFECT = re.compile(r"hilft|hilfe|wirkt|gebracht|bringt|schlaf|weg\b|works?\b|help|didn't do|sleeping|cleared|"
                     r"empfehlen|reinfall|nichts|nix\b|ekzem|sodbrennen|juck|heartburn", re.I)
_POSITIVE = re.compile(r"super|top\b|toll|\bgut\b|danke|empfehlen|great|love|happy|lifesaver|endlich|wahnsinn|"
                       r"mega|perfekt|fair|👍|😍|😊|🙏|❤|thank", re.I)
_NEGATIVE = re.compile(r"teuer|schlecht|nichts|nix\b|reinfall|leider|hate|nervt|schlimm|worse|ausverkauft|😩|"
                       r"scary|nicht gefunden|nicht vorrätig|expensive|didn't|waste|schon wieder|übel|weird", re.I)


class OfflineProvider:
    """Keyword rules, no network. Good enough for demos and tests; not a replacement for the LLM."""
    name = "offline"
    status = "offline"
    model = "offline-keywords"

    def __init__(self, prompt: str | None = None):
        self.prompt = prompt or load_prompt()

    def classify(self, items: list[Item]) -> list:
        return [self._one(i) for i in items]

    @staticmethod
    def _one(item: Item) -> dict:
        text = item.text
        hits = scan(text, item.indication)
        pos, neg = len(_POSITIVE.findall(text)), len(_NEGATIVE.findall(text))
        sentiment = "positive" if pos > neg else "negative" if neg > pos else "neutral"
        if hits:
            topic, why = "side_effect", "mentions " + ", ".join(m.term for m in hits)
        elif _SPAM.search(text):
            topic, why, sentiment = "spam", "link or advertising", "neutral"
        elif _PRICE.search(text):
            topic, why = "price_availability", "price or availability words"
        elif "?" in text and _QUESTION.search(text):
            topic, why = "usage_question", "question about use"
        elif _EFFECT.search(text):
            topic, why = "effect", "talks about the effect"
        else:
            topic, why = "other", "no rule matched"
        return {"id": item.comment_id, "topic": topic, "sentiment": sentiment,
                "side_effect_flag": bool(hits), "reason": f"Offline keyword rules: {why}.",
                "reported_effects": [m.term for m in hits]}


def make_provider(name: str | None = None):
    name = (name or os.environ.get("LLM_PROVIDER") or "anthropic").lower()
    if name == "anthropic":
        return AnthropicProvider()
    if name == "offline":
        return OfflineProvider()
    raise ConfigError(f"unknown LLM provider {name!r} (use anthropic or offline)")


# ---------------------------------------------------------------- selection

def pending(conn: Connection, provider) -> tuple[list[Item], list[Item], dict[str, int]]:
    """Texts to classify: (to send, empty/deleted texts, previous attempts per hash).

    A text is pending when it has no classification, or its last attempt failed. A real LLM run
    also replaces labels from the offline keyword provider.
    """
    c, v, cl = db.comments, db.comment_versions, db.classifications
    p, cp, pr = db.posts, db.campaigns, db.products
    retry = ["failed"] + (["offline"] if provider.status != "offline" else [])
    stmt = (
        select(c.c.comment_id, c.c.current_text_hash, c.c.is_empty, v.c.text_clean,
               pr.c.product_name, pr.c.active_ingredient, pr.c.indication, cl.c.attempts)
        .join(v, and_(v.c.comment_id == c.c.comment_id, v.c.version_no == c.c.current_version_no))
        .outerjoin(p, p.c.post_id == c.c.post_id)
        .outerjoin(cp, cp.c.campaign_id == p.c.campaign_id)
        .outerjoin(pr, pr.c.product_id == cp.c.product_id)
        .outerjoin(cl, cl.c.text_hash == c.c.current_text_hash)
        .where(or_(cl.c.text_hash.is_(None), cl.c.status.in_(retry)))
        .order_by(c.c.comment_id)
    )
    send: dict[str, Item] = {}
    empty: dict[str, Item] = {}
    attempts: dict[str, int] = {}
    for row in conn.execute(stmt):
        h = row.current_text_hash
        if h in send or h in empty:
            continue
        masked, _ = redact_pii(row.text_clean or "")
        item = Item(h, row.comment_id, masked, row.product_name, row.active_ingredient, row.indication)
        (empty if row.is_empty else send)[h] = item
        attempts[h] = row.attempts or 0
    return list(send.values()), list(empty.values()), attempts


# ---------------------------------------------------------------- results -> rows

def _base(item: Item, provider, prompt_sha: str, now: datetime, attempts: int) -> dict:
    return {"text_hash": item.text_hash, "text_masked": item.text, "provider": provider.name,
            "model": getattr(provider, "model", None), "prompt_hash": prompt_sha, "attempts": attempts,
            "classified_at": now, "error": None}


_NO_LLM = {"llm_topic": None, "llm_sentiment": None, "llm_flag": None, "llm_reason": None, "llm_effects": None}


def _rule_row(item: Item, provider, prompt_sha: str, now: datetime) -> dict:
    return {**_base(item, provider, prompt_sha, now, 0), **_NO_LLM,
            "topic": "other", "sentiment": "neutral", "side_effect_flag": False,
            "reason": "Empty or deleted comment; not sent to the LLM.", "reported_effects": "[]",
            "safety_flag": False, "safety_terms": "[]", "safety_added": False, "status": "rule"}


def _ok_row(item: Item, label: Label, provider, prompt_sha: str, now: datetime, attempts: int) -> dict:
    final = apply_safety_net(label.model_dump(), item.text, item.indication)
    return {**_base(item, provider, prompt_sha, now, attempts),
            "topic": final.topic, "sentiment": final.sentiment, "side_effect_flag": final.side_effect_flag,
            "reason": final.reason, "reported_effects": json.dumps(final.reported_effects),
            "llm_topic": label.topic, "llm_sentiment": label.sentiment, "llm_flag": label.side_effect_flag,
            "llm_reason": label.reason, "llm_effects": json.dumps(label.reported_effects, ensure_ascii=False),
            "safety_flag": final.safety_flag, "safety_terms": json.dumps(final.safety_terms, ensure_ascii=False),
            "safety_added": final.safety_added, "status": provider.status}


def _failed_row(item: Item, error: str, provider, prompt_sha: str, now: datetime, attempts: int) -> dict:
    matches = scan(item.text, item.indication)
    return {**_base(item, provider, prompt_sha, now, attempts), **_NO_LLM,
            "topic": "side_effect", "sentiment": "neutral", "side_effect_flag": True,
            "reason": f"Classification failed ({error[:200]}); flagged for human review.",
            "reported_effects": json.dumps([m.term for m in matches]),
            "safety_flag": bool(matches), "safety_terms": json.dumps([str(m) for m in matches], ensure_ascii=False),
            "safety_added": False, "status": "failed", "error": error[:2000]}


def _validate(items: list[Item], raw) -> dict[str, Label | str]:
    """Map every item's comment id to a validated Label or to an error message."""
    if not isinstance(raw, list):
        raise BatchError("results is not a list")
    found: dict[str, Label | str] = {}
    for r in raw:
        rid = r.get("id") if isinstance(r, dict) else None
        try:
            label = Label.model_validate(r)
        except ValidationError as e:
            if isinstance(rid, str) and rid not in found:
                err = e.errors()[0]
                found[rid] = f"invalid result: {'.'.join(map(str, err['loc']))}: {err['msg']}"
            continue
        found.setdefault(label.id, label)
    return {i.comment_id: found.get(i.comment_id, "missing from the model output") for i in items}


# ---------------------------------------------------------------- run

def run(engine: Engine, provider, batch_size: int = BATCH_SIZE, concurrency: int | None = None,
        now: datetime | None = None) -> dict:
    """Classify every pending text. Raises ConfigError (after cancelling queued batches) if the
    provider cannot work at all."""
    now = now or datetime.now(timezone.utc)
    concurrency = concurrency or int(os.environ.get("LLM_CONCURRENCY") or DEFAULT_CONCURRENCY)
    prompt_sha = prompt_hash(provider.prompt)
    with engine.connect() as conn:
        to_send, empty, attempts = pending(conn, provider)

    stats: Counter = Counter(pending=len(to_send), rule=len(empty))
    if empty:
        _write(engine, [_rule_row(i, provider, prompt_sha, now) for i in empty])

    batches = [to_send[i:i + batch_size] for i in range(0, len(to_send), batch_size)]
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = {pool.submit(provider.classify, b): b for b in batches}
        try:
            for future in as_completed(futures):
                batch = futures[future]
                stats["batches"] += 1
                stats["sent"] += len(batch)
                try:
                    results = _validate(batch, future.result())
                except ConfigError:
                    raise
                except Exception as e:  # noqa: BLE001 - any batch failure is flagged for review
                    error = f"{type(e).__name__}: {e}"
                    results = {i.comment_id: error for i in batch}
                rows = []
                for item in batch:
                    tries = attempts.get(item.text_hash, 0) + 1
                    res = results[item.comment_id]
                    if isinstance(res, Label):
                        row = _ok_row(item, res, provider, prompt_sha, now, tries)
                        stats["ok"] += 1
                        stats["safety_added"] += row["safety_added"]
                        stats["flagged"] += row["side_effect_flag"]
                    else:
                        row = _failed_row(item, res, provider, prompt_sha, now, tries)
                        stats["failed"] += 1
                        stats["flagged"] += 1
                    rows.append(row)
                _write(engine, rows)
        except ConfigError:
            for f in futures:
                f.cancel()
            raise
    return dict(stats)


def _write(engine: Engine, rows: list[dict]) -> None:
    with engine.begin() as conn:
        db.upsert(conn, db.classifications, rows, ["text_hash"], keep_existing_when_null=False)
