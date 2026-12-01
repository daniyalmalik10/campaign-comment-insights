"""Classify comment texts with an LLM (or offline keyword rules), then apply the safety net.

Classification is stored per normalised text (classifications.text_hash), so a text is sent once,
however many comments share it, and never again unless its last attempt failed. Empty and deleted
comments are labelled by rule without a call.

Providers (one interface, see Provider):
  gemini     default. Google Gemini on the free tier via REST; model GEMINI_MODEL (default
             gemini-3.5-flash), key GEMINI_API_KEY, at most GEMINI_RPM requests per minute (default 8).
             When the daily quota is used up, calling stops at once.
  anthropic  optional. Claude via the official SDK; model LLM_MODEL (default claude-opus-5-5).
  offline    keyword rules, no API key; for tests and demos. Its labels are replaced on the next run
             with a real provider.
Batches of 25 texts (LLM_BATCH_SIZE), LLM_CONCURRENCY (default 4) batches in parallel, structured JSON output, every
result item validated with pydantic.

A failed batch never loses a comment: its texts are stored with status 'failed', flagged as possible
side effects for human review, and retried on the next run.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import and_, or_, select
from sqlalchemy.engine import Connection, Engine

from . import db
from .clean import redact_pii
from .safety import SENTIMENTS, TOPICS, apply_safety_net, scan

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "classify_comments.md"
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
BATCH_SIZE = 25                        # LLM_BATCH_SIZE overrides (fewer requests on a daily cap)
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


class StopRun(Exception):
    """Stop calling the provider for this run; every text not classified is flagged and retried next run.

    sent: this batch's own requests reached the provider (so its attempt counts).
    """
    stat = "stopped"
    reason = "Not classified: the run was stopped; flagged for human review, retried next run."

    def __init__(self, message: str, sent: bool = False):
        super().__init__(message)
        self.sent = sent


class DailyQuotaExceeded(StopRun):
    """The provider's daily quota is used up: stop calling at once."""
    stat = "quota_stopped"
    reason = "Not classified: daily Gemini quota used up; flagged for human review, retried next run."


class ProviderOverloaded(StopRun):
    """The model kept answering 'overloaded' (5xx). On the free tier every failed try also counts
    against the daily quota, so the run stops instead of letting each batch burn more of it."""
    stat = "overload_stopped"
    reason = ("Not classified: Gemini was overloaded (HTTP 5xx), the run stopped to save the daily quota; "
              "flagged for human review, retried next run.")


class Provider(Protocol):
    name: str          # gemini | anthropic | offline
    status: str        # status stored for successful results: ok, or offline for keyword labels
    model: str | None
    prompt: str

    def classify(self, items: list[Item]) -> list:
        """Raw result items for one batch (validated by the caller).

        Raises ConfigError (stop the run, flag nothing), BatchError or any other exception (this
        batch failed), StopRun (stop calling for this run: DailyQuotaExceeded, ProviderOverloaded).
        """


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


# ---------------------------------------------------------------- Gemini (free tier, REST)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash"   # 2.5-flash is closed to new keys
GEMINI_DEFAULT_RPM = 8                 # below the usual free-tier Flash limit of 10 requests/minute
GEMINI_MAX_OUTPUT_TOKENS = 32768       # thinking tokens count too; a cut-off answer fails the whole batch
GEMINI_TIMEOUT = 300                   # seconds; big batches take minutes, and a retry costs a daily request
GEMINI_MAX_ATTEMPTS = 5                # per batch: 1 try + 4 retries (backoff 2, 4, 8, 16 s)
# 5xx ("model overloaded"): every failed try counts against the free daily quota, and overload spikes last
# minutes, so wait longer and give up sooner: 3 tries in all, then the whole run stops (ProviderOverloaded).
GEMINI_OVERLOAD_WAITS = (15, 45)
_RESULT_FIELDS = ["id", "topic", "sentiment", "side_effect_flag", "reason", "reported_effects"]

# Gemini's responseSchema is an OpenAPI subset: upper-case types, no additionalProperties.
GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "results": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "id": {"type": "STRING"},
                    "topic": {"type": "STRING", "enum": list(TOPICS)},
                    "sentiment": {"type": "STRING", "enum": list(SENTIMENTS)},
                    "side_effect_flag": {"type": "BOOLEAN"},
                    "reason": {"type": "STRING"},
                    "reported_effects": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": _RESULT_FIELDS,
                "propertyOrdering": _RESULT_FIELDS,
            },
        },
    },
    "required": ["results"],
}

# Comments about symptoms, overdoses or children swallowing pills must reach the classifier, not be
# blocked by Google's content filters.
GEMINI_SAFETY_SETTINGS = [
    {"category": c, "threshold": "BLOCK_NONE"}
    for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
              "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
]


class Throttle:
    """Spaces request starts at least 60/rpm seconds apart across all threads."""

    def __init__(self, rpm: float, clock=time.monotonic, sleep=time.sleep):
        if rpm <= 0:
            raise ConfigError(f"GEMINI_RPM must be positive, got {rpm}")
        self.interval = 60.0 / rpm
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._next = None

    def wait(self) -> float:
        """Reserve the next free slot, sleep until it, and return the slot's start time."""
        with self._lock:
            now = self._clock()
            start = now if self._next is None else max(now, self._next)
            self._next = start + self.interval
        delay = start - self._clock()
        if delay > 0:
            self._sleep(delay)
        return start


def _parse_duration(value) -> float | None:
    """Google's protobuf Duration as JSON, e.g. "37s" or "0.5s"."""
    if isinstance(value, str) and value.endswith("s"):
        try:
            return float(value[:-1])
        except ValueError:
            return None
    return None


def _error_info(response) -> tuple[str, list]:
    try:
        err = response.json().get("error") or {}
    except ValueError:
        return (response.text or "")[:300], []
    return str(err.get("message") or err.get("status") or "")[:300], err.get("details") or []


def _is_daily_quota(details: list, message: str) -> bool:
    """A 429 for the per-day quota (requests/day per project and model), not the per-minute one."""
    retry_info = False
    for d in details:
        if not isinstance(d, dict):
            continue
        if "RetryInfo" in str(d.get("@type", "")):
            retry_info = True
        for v in d.get("violations") or []:
            ids = f"{v.get('quotaId', '')} {v.get('quotaMetric', '')}".lower()
            if "perday" in ids or "per_day" in ids:
                return True
        if str(d.get("reason", "")).lower() == "quota_exceeded" and not retry_info:
            meta = json.dumps(d.get("metadata") or {}).lower()
            if "perminute" not in meta and "per_minute" not in meta:
                return True
    return "per day" in message.lower() or "perday" in message.lower()


def _retry_delay(details: list) -> float | None:
    for d in details:
        if isinstance(d, dict) and "RetryInfo" in str(d.get("@type", "")):
            return _parse_duration(d.get("retryDelay"))
    return None


class GeminiProvider:
    """Google Gemini through the REST API, made for the free tier.

    The API key goes only into the x-goog-api-key header, never into the URL, an error or a log.
    """
    name = "gemini"
    status = "ok"

    def __init__(self, session=None, api_key: str | None = None, model: str | None = None,
                 rpm: float | None = None, prompt: str | None = None, sleep=time.sleep,
                 clock=time.monotonic, max_attempts: int = GEMINI_MAX_ATTEMPTS):
        self._key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        if not self._key:
            raise ConfigError("no Gemini API key: GEMINI_API_KEY is not set")
        self.model = model or os.environ.get("GEMINI_MODEL") or GEMINI_DEFAULT_MODEL
        rpm = rpm if rpm is not None else float(os.environ.get("GEMINI_RPM") or GEMINI_DEFAULT_RPM)
        self.prompt = prompt or load_prompt()
        self.throttle = Throttle(rpm, clock=clock, sleep=sleep)
        self.quota_exhausted = threading.Event()   # set once: no further request today
        self.overloaded = threading.Event()        # set once: no further request this run
        self.max_attempts = max_attempts
        self._sleep = sleep
        if session is None:
            import requests
            session = requests.Session()
        self._session = session

    def __repr__(self) -> str:                   # never shows the key
        return f"GeminiProvider(model={self.model!r})"

    def body(self, items: list[Item]) -> dict:
        user = "Classify these comments:\n" + json.dumps([i.payload() for i in items], ensure_ascii=False)
        return {
            "systemInstruction": {"parts": [{"text": self.prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_SCHEMA,
                "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS,
            },
            "safetySettings": GEMINI_SAFETY_SETTINGS,
        }

    def classify(self, items: list[Item]) -> list:
        import requests

        url = GEMINI_URL.format(model=self.model)
        headers = {"x-goog-api-key": self._key, "Content-Type": "application/json"}
        body = self.body(items)
        last_error = "no attempt made"
        made = server_errors = 0
        for attempt in range(1, self.max_attempts + 1):
            self._check_stop(made)
            self.throttle.wait()
            self._check_stop(made)                   # another batch stopped the run while we waited
            backoff = 2 ** attempt + random.uniform(0, 1)
            made += 1
            try:
                response = self._session.post(url, headers=headers, json=body, timeout=GEMINI_TIMEOUT)
            except requests.RequestException as e:
                last_error = f"network error: {type(e).__name__}"
                self._pause(attempt, backoff)
                continue

            code = response.status_code
            if code == 200:
                return self._parse(response)
            message, details = _error_info(response)
            if code in (400, 401, 403):
                raise ConfigError(f"Gemini rejected the request ({code}): {message}")
            if code == 404:
                raise ConfigError(f"Gemini model {self.model!r} not found: {message}")
            if code == 429:
                if _is_daily_quota(details, message):
                    self.quota_exhausted.set()
                    raise DailyQuotaExceeded(f"daily Gemini quota used up: {message}")
                last_error = f"rate limited (429): {message}"
                self._pause(attempt, _retry_delay(details) or backoff)
                continue
            if code >= 500:
                last_error = f"server error ({code}): {message}"
                server_errors += 1
                if server_errors > len(GEMINI_OVERLOAD_WAITS):
                    self.overloaded.set()
                    raise ProviderOverloaded(f"Gemini overloaded, {server_errors} tries: {last_error}", sent=True)
                self._pause(attempt, GEMINI_OVERLOAD_WAITS[server_errors - 1])
                continue
            raise BatchError(f"unexpected HTTP {code}: {message}")
        raise BatchError(f"gave up after {self.max_attempts} attempts: {last_error}")

    def _check_stop(self, made: int) -> None:
        if self.quota_exhausted.is_set():
            raise DailyQuotaExceeded("daily Gemini quota used up")
        if self.overloaded.is_set():
            raise ProviderOverloaded("Gemini overloaded; run stopped", sent=made > 0)

    def _pause(self, attempt: int, seconds: float) -> None:
        if attempt < self.max_attempts:
            self._sleep(seconds)

    @staticmethod
    def _parse(response) -> list:
        try:
            data = response.json()
        except ValueError as e:
            raise BatchError("response is not JSON") from e
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise BatchError(f"prompt blocked by Gemini: {block}")
        candidates = data.get("candidates") or []
        if not candidates:
            raise BatchError("no candidates in the response")
        cand = candidates[0]
        finish = cand.get("finishReason")
        if finish != "STOP":
            raise BatchError(f"finishReason {finish}")
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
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


PROVIDERS = ("gemini", "offline", "anthropic")


def make_provider(name: str | None = None) -> Provider:
    """gemini (default), offline or anthropic; LLM_PROVIDER picks one when no name is given."""
    name = (name or os.environ.get("LLM_PROVIDER") or "gemini").strip().lower()
    if name == "gemini":
        return GeminiProvider()
    if name == "offline":
        return OfflineProvider()
    if name == "anthropic":
        return AnthropicProvider()
    raise ConfigError(f"unknown LLM provider {name!r} (use {', '.join(PROVIDERS)})")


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

QUOTA_REASON = DailyQuotaExceeded.reason
OVERLOAD_REASON = ProviderOverloaded.reason


def _stopped_row(item: Item, stop: StopRun, provider, prompt_sha: str, now: datetime, attempts: int) -> dict:
    """Like a failed row, for a text the run stopped before classifying. attempts counts only real tries."""
    row = _failed_row(item, str(stop), provider, prompt_sha, now, attempts)
    row["reason"] = stop.reason
    return row


def batch_size_from_env() -> int:
    raw = os.environ.get("LLM_BATCH_SIZE") or BATCH_SIZE
    try:
        size = int(raw)
    except ValueError:
        size = 0
    if not 1 <= size <= 200:
        raise ConfigError(f"LLM_BATCH_SIZE must be a number from 1 to 200, got {raw!r}")
    return size


def run(engine: Engine, provider, batch_size: int | None = None, concurrency: int | None = None,
        now: datetime | None = None, max_batches: int | None = None) -> dict:
    """Classify every pending text. Raises ConfigError (after cancelling queued batches) if the
    provider cannot work at all.

    When the provider stops the run (daily quota used up, model overloaded), no further request is
    made: queued batches are cancelled and their texts stored as failed + flagged (retried next run).
    max_batches limits how many batches are sent (smoke tests); the rest simply stays pending.
    """
    now = now or datetime.now(timezone.utc)
    batch_size = batch_size or batch_size_from_env()
    concurrency = concurrency or int(os.environ.get("LLM_CONCURRENCY") or DEFAULT_CONCURRENCY)
    prompt_sha = prompt_hash(provider.prompt)
    with engine.connect() as conn:
        to_send, empty, attempts = pending(conn, provider)

    stats: Counter = Counter(pending=len(to_send), rule=len(empty))
    if empty:
        _write(engine, [_rule_row(i, provider, prompt_sha, now) for i in empty])

    batches = [to_send[i:i + batch_size] for i in range(0, len(to_send), batch_size)]
    if max_batches is not None:
        batches = batches[:max_batches]
    stop: StopRun | None = None                 # the first reason the run stopped, if any
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = {pool.submit(provider.classify, b): b for b in batches}
        try:
            for future in as_completed(futures):
                batch = futures[future]
                try:
                    raw = future.result()
                except (StopRun, CancelledError) as e:
                    for f in futures:
                        f.cancel()
                    if isinstance(e, StopRun) and stop is None:
                        stop = e
                    this = e if isinstance(e, StopRun) else stop
                    sent = isinstance(e, StopRun) and e.sent
                    stats[this.stat] += 0 if sent else len(batch)     # texts not sent because of the stop
                    stats["failed"] += len(batch)
                    stats["flagged"] += len(batch)
                    if sent:
                        stats["batches"] += 1
                        stats["sent"] += len(batch)
                    _write(engine, [_stopped_row(i, this, provider, prompt_sha, now, attempts.get(i.text_hash, 0) + sent)
                                    for i in batch])
                    continue
                except ConfigError:
                    raise
                except Exception as e:  # noqa: BLE001 - any batch failure is flagged for review
                    raw = e
                stats["batches"] += 1
                stats["sent"] += len(batch)
                if isinstance(raw, Exception):
                    error = f"{type(raw).__name__}: {raw}"
                    results = {i.comment_id: error for i in batch}
                else:
                    try:
                        results = _validate(batch, raw)
                    except BatchError as e:
                        results = {i.comment_id: f"BatchError: {e}" for i in batch}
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
