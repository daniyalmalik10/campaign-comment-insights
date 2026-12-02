"""Classify comment texts with an LLM (or offline keyword rules), then apply the safety net.

Classification is stored per normalised text (classifications.text_hash), so a text is sent once,
however many comments share it, and never again unless its last attempt failed. Empty and deleted
comments are labelled by rule without a call.

Providers (one interface, see Provider):
  gemini     Google Gemini on the free tier via REST; model GEMINI_MODEL (default gemini-3.5-flash), key
             GEMINI_API_KEY, at most GEMINI_RPM requests per minute (default 8), GEMINI_BATCH_SIZE texts
             per request (default 80: the free tier caps requests, not texts). At most GEMINI_MAX_RETRIES
             retries (default 2), then Gemini pauses for GEMINI_COOLDOWN seconds (default 300); when the
             daily quota is used up it is off for the rest of the run.
  ollama     a local model via Ollama's REST API (OLLAMA_HOST, OLLAMA_MODEL default qwen2.5:7b, batches of
             OLLAMA_BATCH_SIZE, default 1). Free, no quota, the texts stay on this machine.
  anthropic  optional. Claude via the official SDK; model LLM_MODEL (default claude-opus-5-5).
  offline    keyword rules, no API key; for tests and demos. Its labels are replaced on the next run
             with a real provider.
LLM_CONCURRENCY (default 4) batches run in parallel; output is structured JSON and every result item is
validated with pydantic. All providers send the same prompt file and the same user message.

A failed batch never loses a comment: its texts are stored with status 'failed', flagged as possible
side effects for human review, and retried on the next run.

Every answer quotes the start of its comment; _validate checks the quote for every provider, so answers
swapped between comments are caught (QuoteMismatch). A mismatched batch is discarded: the next provider
takes it over (Gemini is never asked again for it), or a provider without a quota re-sends the texts one
by one. Mismatches are counted per provider (quote_mismatch_<name>, quote_batches_<name>).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import threading
import time
from collections import Counter
from contextlib import contextmanager
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from types import SimpleNamespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import and_, false, or_, select, update
from sqlalchemy.engine import Connection, Engine

from . import db
from .clean import redact_pii
from .prefilter import label_key, rule_label
from .safety import SENTIMENTS, apply_safety_net, scan
from .topics import TOPIC_NAMES, topic_list, topic_table

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "classify_comments.md"
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "low"
BATCH_SIZE = 25                        # texts per request for providers without their own setting
DEFAULT_CONCURRENCY = 4
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ConfigError(Exception):
    """The provider cannot work at all (no credentials, unknown model, rejected request shape).

    Not a comment failure: the run stops and nothing is flagged, so a missing key cannot flood the
    review list.
    """


class BatchError(Exception):
    """One batch could not be classified; its texts are stored as failed and retried next run.

    sent: a request for this batch reached the provider (so the attempt counts).
    """

    def __init__(self, message: str, sent: bool = True):
        super().__init__(message)
        self.sent = sent


class ProviderPaused(BatchError):
    """The provider is cooling down after repeated errors; the batch was not (or no longer) sent."""

    def __init__(self, message: str, sent: bool = False):
        super().__init__(message, sent)


class QuoteMismatch(BatchError):
    """An answer's quote is not from its own comment: the model mixed up answers, so the batch is discarded.

    ids: the comment ids whose quote did not match.
    """

    def __init__(self, ids: list[str]):
        super().__init__(f"answers did not match the texts (quote of {len(ids)} answer(s) not from their comment: "
                         f"{', '.join(ids[:5])}{', ...' if len(ids) > 5 else ''})")
        self.ids = ids


class RelabelKept(BatchError):
    """A relabel text no other model could take: its earlier label stays (nothing is written)."""

    def __init__(self, message: str = "no other model could relabel it", sent: bool = False):
        super().__init__(message, sent)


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
    """The provider's daily quota is used up: no further request this run. A single provider stops the
    run; in a chain the next provider takes over."""
    stat = "quota_stopped"
    reason = "Not classified: daily Gemini quota used up; flagged for human review, retried next run."


class Provider(Protocol):
    name: str          # gemini | ollama | anthropic | offline | auto
    status: str        # status stored for successful results: ok, or offline for keyword labels
    model: str | None
    prompt: str
    batch_size: int    # texts per request
    label_model: str   # stored with every label: which model produced it, e.g. "ollama/qwen2.5:7b"

    def classify(self, items: list[Item]) -> list:
        """Raw result items for one batch (validated by the caller), or a ChainResult.

        Raises ConfigError (stop the run, flag nothing), BatchError or any other exception (this
        batch failed), StopRun (stop calling for this run: DailyQuotaExceeded).
        """


class Label(BaseModel):
    """One result item as the prompt asks for it; every model answer is validated against this."""
    model_config = ConfigDict(extra="forbid")

    id: str
    quote: str = ""    # start of the comment, copied by the model; checked in _validate, not stored
    topic: Literal[TOPIC_NAMES]   # from insights/topics.py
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
                    "quote": {"type": "string"},
                    "topic": {"type": "string", "enum": list(TOPIC_NAMES)},
                    "sentiment": {"type": "string", "enum": list(SENTIMENTS)},
                    "side_effect_flag": {"type": "boolean"},
                    "reason": {"type": "string"},
                    "reported_effects": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "quote", "topic", "sentiment", "side_effect_flag", "reason", "reported_effects"],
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
    """The prompt file with the topic table and list filled in from insights/topics.py."""
    text = path.read_text(encoding="utf-8")
    return text.replace("{{TOPIC_TABLE}}", topic_table()).replace("{{TOPIC_LIST}}", topic_list())


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def user_message(items: list[Item]) -> str:
    """The user turn every provider sends: the same text for Gemini, Ollama and Claude."""
    return "Classify these comments:\n" + json.dumps([i.payload() for i in items], ensure_ascii=False)


def int_env(name: str, default: int, low: int, high: int) -> int:
    """An integer setting from the environment, checked against [low, high]."""
    raw = os.environ.get(name) or default
    try:
        value = int(raw)
    except ValueError:
        value = low - 1
    if not low <= value <= high:
        raise ConfigError(f"{name} must be a number from {low} to {high}, got {raw!r}")
    return value


# ---------------------------------------------------------------- providers

class AnthropicProvider:
    name = "anthropic"
    status = "ok"
    batch_size = BATCH_SIZE

    def __init__(self, client=None, model: str | None = None, effort: str | None = None, prompt: str | None = None):
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
        self.label_model = self.model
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

        user = user_message(items)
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
GEMINI_DEFAULT_BATCH_SIZE = 80        # the free tier caps requests, not comments: few big requests
# Every failed try counts against the free daily quota too, and overload spikes last minutes. So: few
# retries (GEMINI_MAX_RETRIES), Google's retryDelay when it sends one, else these waits; then Gemini is
# paused for GEMINI_COOLDOWN seconds and batches in the meantime are not sent to it.
GEMINI_DEFAULT_MAX_RETRIES = 2
GEMINI_RETRY_WAITS = (10, 30)
GEMINI_DEFAULT_COOLDOWN = 300
_RESULT_FIELDS = ["id", "quote", "topic", "sentiment", "side_effect_flag", "reason", "reported_effects"]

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
                    "quote": {"type": "STRING"},
                    "topic": {"type": "STRING", "enum": list(TOPIC_NAMES)},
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
    quota_limited = True     # every request costs free daily quota: a mismatched batch is not re-sent to it

    def __init__(self, session=None, api_key: str | None = None, model: str | None = None,
                 rpm: float | None = None, prompt: str | None = None, sleep=time.sleep,
                 clock=time.monotonic, max_retries: int | None = None, cooldown: float | None = None,
                 batch_size: int | None = None):
        self._key = (api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")).strip()
        if not self._key:
            raise ConfigError("no Gemini API key: GEMINI_API_KEY is not set")
        self.model = model or os.environ.get("GEMINI_MODEL") or GEMINI_DEFAULT_MODEL
        self.label_model = self.model
        rpm = rpm if rpm is not None else float(os.environ.get("GEMINI_RPM") or GEMINI_DEFAULT_RPM)
        self.prompt = prompt or load_prompt()
        self.throttle = Throttle(rpm, clock=clock, sleep=sleep)
        self.quota_exhausted = threading.Event()   # set once: no further request this run (daily cap)
        self.max_retries = (max_retries if max_retries is not None
                            else int_env("GEMINI_MAX_RETRIES", GEMINI_DEFAULT_MAX_RETRIES, 0, 10))
        self.cooldown = cooldown if cooldown is not None else int_env("GEMINI_COOLDOWN", GEMINI_DEFAULT_COOLDOWN, 0, 86400)
        self.batch_size = batch_size or int_env("GEMINI_BATCH_SIZE", GEMINI_DEFAULT_BATCH_SIZE, 1, 200)
        self._paused_until: float | None = None
        self._pause_lock = threading.Lock()
        self._sleep, self._clock = sleep, clock
        if session is None:
            import requests
            session = requests.Session()
        self._session = session

    def __repr__(self) -> str:                   # never shows the key
        return f"GeminiProvider(model={self.model!r})"

    def body(self, items: list[Item]) -> dict:
        return {
            "systemInstruction": {"parts": [{"text": self.prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_message(items)}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_SCHEMA,
                "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS,
            },
            "safetySettings": GEMINI_SAFETY_SETTINGS,
        }

    def paused(self) -> bool:
        with self._pause_lock:
            return self._paused_until is not None and self._clock() < self._paused_until

    def available(self) -> bool:
        """Would a request be sent now? False while cooling down or after the daily cap."""
        return not self.quota_exhausted.is_set() and not self.paused()

    def _start_cooldown(self) -> None:
        with self._pause_lock:
            self._paused_until = self._clock() + self.cooldown

    def classify(self, items: list[Item]) -> list:
        import requests

        url = GEMINI_URL.format(model=self.model)
        headers = {"x-goog-api-key": self._key, "Content-Type": "application/json"}
        body = self.body(items)
        tries = 1 + self.max_retries
        last_error = "no attempt made"
        made = 0
        for attempt in range(1, tries + 1):
            self._check_available(made)
            self.throttle.wait()
            self._check_available(made)              # another batch paused Gemini while we waited
            made += 1
            try:
                response = self._session.post(url, headers=headers, json=body, timeout=GEMINI_TIMEOUT)
            except requests.RequestException as e:
                last_error, delay = f"network error: {type(e).__name__}", None
            else:
                code = response.status_code
                if code == 200:
                    return self._parse(response)
                message, details = _error_info(response)
                if code in (400, 401, 403):
                    raise ConfigError(f"Gemini rejected the request ({code}): {message}")
                if code == 404:
                    raise ConfigError(f"Gemini model {self.model!r} not found: {message}")
                if code == 429 and _is_daily_quota(details, message):
                    self.quota_exhausted.set()
                    raise DailyQuotaExceeded(f"daily Gemini quota used up: {message}", sent=made > 1)   # the 429 itself is free
                if code != 429 and code < 500:
                    raise BatchError(f"unexpected HTTP {code}: {message}")
                last_error = f"{'rate limited' if code == 429 else 'server error'} ({code}): {message}"
                delay = _retry_delay(details)
            if attempt < tries:
                self._sleep(delay if delay is not None else GEMINI_RETRY_WAITS[min(attempt, len(GEMINI_RETRY_WAITS)) - 1])
        self._start_cooldown()
        raise BatchError(f"gave up after {tries} tries: {last_error}; Gemini paused for {self.cooldown:g} s")

    def _check_available(self, made: int) -> None:
        if self.quota_exhausted.is_set():
            raise DailyQuotaExceeded("daily Gemini quota used up", sent=made > 0)
        if self.paused():
            raise ProviderPaused("Gemini paused after repeated errors; not sent", sent=made > 0)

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


# ---------------------------------------------------------------- Ollama (local, free)

OLLAMA_DEFAULT_HOST = "http://localhost:11434"
OLLAMA_DEFAULT_MODEL = "qwen2.5:7b"
OLLAMA_DEFAULT_BATCH_SIZE = 1          # one text per request: in batches of 10 qwen2.5:7b put answers
                                       # under the wrong comment id, which no check can catch
OLLAMA_NUM_CTX = 8192                  # prompt ~2.5k tokens + 10 comments + their answers
OLLAMA_DEFAULT_TIMEOUT = 600           # seconds per request; a local model on a laptop is slow


class OllamaProvider:
    """A local model through Ollama's REST API: free, no quota, and the comments never leave the machine.

    Same prompt file and the same output schema as Gemini (as standard JSON Schema in `format`, which
    makes Ollama return valid JSON).
    """
    name = "ollama"
    status = "ok"

    def __init__(self, session=None, host: str | None = None, model: str | None = None,
                 prompt: str | None = None, batch_size: int | None = None, timeout: float | None = None,
                 check: bool = True):
        self.host = (host or os.environ.get("OLLAMA_HOST") or OLLAMA_DEFAULT_HOST).rstrip("/")
        if "://" not in self.host:                    # OLLAMA_HOST may be just "localhost:11434"
            self.host = "http://" + self.host
        self.model = model or os.environ.get("OLLAMA_MODEL") or OLLAMA_DEFAULT_MODEL   # name for Ollama's API
        self.label_model = f"ollama/{self.model}"                                      # name stored with labels
        self.prompt = prompt or load_prompt()
        self.batch_size = batch_size or int_env("OLLAMA_BATCH_SIZE", OLLAMA_DEFAULT_BATCH_SIZE, 1, 200)
        self.timeout = timeout or int_env("OLLAMA_TIMEOUT", OLLAMA_DEFAULT_TIMEOUT, 1, 86400)
        if session is None:
            import requests
            session = requests.Session()
        self._session = session
        if check:
            self.check()

    def __repr__(self) -> str:
        return f"OllamaProvider(model={self.model!r}, host={self.host!r})"

    def check(self) -> None:
        """Is Ollama running, and is the model pulled? Raises ConfigError with the command to fix it."""
        import requests

        pull = f"'ollama pull {self.model}'"
        try:
            response = self._session.get(f"{self.host}/api/tags", timeout=10)
        except requests.RequestException as e:
            raise ConfigError(f"Ollama is not running at {self.host} ({type(e).__name__}): start the Ollama "
                              f"app or 'ollama serve', then run {pull}") from e
        if response.status_code != 200:
            raise ConfigError(f"Ollama at {self.host} answered HTTP {response.status_code} to /api/tags")
        try:
            models = response.json().get("models") or []
        except ValueError as e:
            raise ConfigError(f"{self.host} does not look like Ollama (/api/tags is not JSON)") from e
        names = {m.get(k) for m in models if isinstance(m, dict) for k in ("name", "model")}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise ConfigError(f"Ollama model {self.model!r} is missing: run {pull}")

    def body(self, items: list[Item]) -> dict:
        return {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": self.prompt},
                         {"role": "user", "content": user_message(items)}],
            "format": OUTPUT_SCHEMA,
            "options": {"temperature": 0, "num_ctx": OLLAMA_NUM_CTX},
        }

    def classify(self, items: list[Item]) -> list:
        import requests

        try:
            response = self._session.post(f"{self.host}/api/chat", json=self.body(items), timeout=self.timeout)
        except requests.RequestException as e:
            raise BatchError(f"Ollama request failed: {type(e).__name__}") from e
        if response.status_code == 404:
            raise ConfigError(f"Ollama model {self.model!r} is missing: run 'ollama pull {self.model}'")
        if response.status_code != 200:
            raise BatchError(f"Ollama answered HTTP {response.status_code}: {(response.text or '')[:300]}")
        try:
            data = response.json()
        except ValueError as e:
            raise BatchError("Ollama response is not JSON") from e
        if data.get("done_reason") == "length":
            raise BatchError(f"Ollama answer cut off at num_ctx {OLLAMA_NUM_CTX}")
        try:
            return json.loads(data["message"]["content"])["results"]
        except (ValueError, KeyError, TypeError) as e:
            raise BatchError(f"Ollama answer is not the expected JSON: {e}") from e


# ---------------------------------------------------------------- offline keyword rules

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
    label_model = "offline-keywords"
    batch_size = BATCH_SIZE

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
        return {"id": item.comment_id, "quote": " ".join(text.split()[:5]), "topic": topic, "sentiment": sentiment,
                "side_effect_flag": bool(hits), "reason": f"Offline keyword rules: {why}.",
                "reported_effects": [m.term for m in hits]}


# ---------------------------------------------------------------- chain: Gemini first, then Ollama

@dataclass
class Served:
    """Part of a batch and the provider that handled it: validated labels per comment id, or an error."""
    provider: object
    items: list[Item]
    labels: dict | None = None             # comment_id -> Label, or an error message for that text
    error: Exception | None = None         # the whole part failed

    @property
    def sent(self) -> bool:
        return self.error is None or getattr(self.error, "sent", True)


class ChainResult(list):
    """ChainProvider.classify's answer: Served parts that together cover every text of the batch."""


def _label_model(provider) -> str | None:
    """The model name stored with a label (provider-qualified for local models)."""
    return getattr(provider, "label_model", None) or getattr(provider, "model", None)


def _available(provider) -> bool:
    check = getattr(provider, "available", None)
    return check() if check else True


class ChainProvider:
    """Tries providers in order for every batch, e.g. Gemini, then Ollama.

    A provider that is unavailable (Gemini cooling down or out of daily quota) is skipped without a
    request. Whatever a provider cannot do (a failed request, a text missing or invalid in its answer)
    goes to the next one, split into that provider's batch size. Only the last provider's failures are
    stored as failed (flagged, retried next run). A ConfigError from any provider stops the run.
    Every label keeps the provider and model that produced it.
    """
    name = "auto"
    status = "ok"

    def __init__(self, providers: list, notes: list[str] | None = None):
        if not providers:
            raise ConfigError("ChainProvider needs at least one provider")
        self.providers = list(providers)
        self.prompt = self.providers[0].prompt
        self.model = " -> ".join(_label_model(p) or p.name for p in self.providers)
        self.label_model = self.model
        self.batch_size = self.providers[0].batch_size
        self.notes = list(notes or [])         # why a provider is not in the chain
        self.events: Counter = Counter()
        self.relabel_prefix: str | None = None   # set by run() for --relabel-model
        self.relabel: frozenset[str] = frozenset()   # text hashes being relabelled
        self.redo = False                        # --redo-model: every model may relabel, the same one too
        self._lock = threading.Lock()

    def may_label(self, provider, item: Item) -> bool:
        """A relabel text never goes back to a model matching the prefix it is being relabelled away from
        (unless redo: then the same model labels it again)."""
        return self.redo or not (item.text_hash in self.relabel
                    and (_label_model(provider) or "").startswith(self.relabel_prefix or ""))

    def _counted(self, items: list[Item]) -> int:
        return sum(it.text_hash not in self.relabel for it in items)

    def _count(self, key: str, n: int) -> None:
        with self._lock:
            self.events[key] += n

    def classify(self, items: list[Item]) -> ChainResult:
        out = ChainResult()
        todo = list(items)
        for i, provider in enumerate(self.providers):
            last = i == len(self.providers) - 1
            held = [it for it in todo if not self.may_label(provider, it)]
            todo = [it for it in todo if self.may_label(provider, it)]
            if not todo:
                todo = held
                continue
            if not last and not _available(provider):
                self._count(f"skipped_{provider.name}", self._counted(todo))
                todo += held
                continue
            left: list[Item] = []
            for chunk in (todo[j:j + provider.batch_size] for j in range(0, len(todo), provider.batch_size)):
                try:
                    labels = classify_checked(provider, chunk, self._count)
                except ConfigError:
                    raise
                except Exception as e:  # noqa: BLE001 - the next provider takes over; the last one's errors are stored
                    if last:
                        out.append(Served(provider, chunk, error=e))
                    else:
                        left += chunk
                        self._count(f"fallback_from_{provider.name}", self._counted(chunk))
                    continue
                good = [it for it in chunk if isinstance(labels[it.comment_id], Label)]
                bad = [it for it in chunk if not isinstance(labels[it.comment_id], Label)]
                if good:
                    out.append(Served(provider, good, labels={it.comment_id: labels[it.comment_id] for it in good}))
                if bad and last:
                    out.append(Served(provider, bad, labels={it.comment_id: labels[it.comment_id] for it in bad}))
                elif bad:
                    left += bad
                    self._count(f"fallback_from_{provider.name}", self._counted(bad))
            todo = left + held
        if todo:                                   # relabel texts no remaining model may take
            out.append(Served(self.providers[-1], todo, error=RelabelKept()))
        return out


def auto_provider() -> ChainProvider:
    """Every free provider that can work right now, Gemini first: a key makes Gemini available, a running
    Ollama with the model pulled makes Ollama available. Neither -> ConfigError with both fixes."""
    chain, notes = [], []
    if os.environ.get("GEMINI_API_KEY", "").strip():
        chain.append(GeminiProvider())
    else:
        notes.append("Gemini not used: GEMINI_API_KEY is not set")
    try:
        chain.append(OllamaProvider())
    except ConfigError as e:
        notes.append(f"Ollama not used: {e}")
    if not chain:
        raise ConfigError("no LLM available. Set GEMINI_API_KEY in .env (free key: "
                          "https://aistudio.google.com/apikey), or install Ollama and run "
                          f"'ollama pull {os.environ.get('OLLAMA_MODEL') or OLLAMA_DEFAULT_MODEL}'. "
                          + "; ".join(notes))
    return ChainProvider(chain, notes)


PROVIDERS = ("auto", "gemini", "ollama", "offline", "anthropic")


def make_provider(name: str | None = None) -> Provider:
    """auto (default: Gemini, then Ollama), gemini, ollama, offline or anthropic; LLM_PROVIDER picks one
    when no name is given."""
    name = (name or os.environ.get("LLM_PROVIDER") or "auto").strip().lower()
    if name == "auto":
        return auto_provider()
    if name == "gemini":
        return GeminiProvider()
    if name == "ollama":
        return OllamaProvider()
    if name == "offline":
        return OfflineProvider()
    if name == "anthropic":
        return AnthropicProvider()
    raise ConfigError(f"unknown LLM provider {name!r} (use {', '.join(PROVIDERS)})")


# ---------------------------------------------------------------- selection

def pending(conn: Connection, provider, relabel: str | None = None
            ) -> tuple[list[Item], list[Item], dict[str, int], set[str]]:
    """Texts to classify: (to send, empty/deleted texts, previous attempts per hash, relabel hashes).

    A text is pending when it has no classification, or its last attempt failed. A real LLM run
    also replaces labels from the offline keyword provider. With relabel (a model name prefix such as
    "ollama"), ok labels from a model whose name starts with it are sent again; the prefix is literal.
    """
    c, v, cl = db.comments, db.comment_versions, db.classifications
    p, cp, pr = db.posts, db.campaigns, db.products
    retry = ["failed"] + (["offline"] if provider.status != "offline" else [])
    stmt = (
        select(c.c.comment_id, c.c.current_text_hash, c.c.is_empty, v.c.text_clean,
               pr.c.product_name, pr.c.active_ingredient, pr.c.indication, cl.c.attempts, cl.c.status)
        .join(v, and_(v.c.comment_id == c.c.comment_id, v.c.version_no == c.c.current_version_no))
        .outerjoin(p, p.c.post_id == c.c.post_id)
        .outerjoin(cp, cp.c.campaign_id == p.c.campaign_id)
        .outerjoin(pr, pr.c.product_id == cp.c.product_id)
        .outerjoin(cl, cl.c.text_hash == c.c.current_text_hash)
        .where(or_(cl.c.text_hash.is_(None), cl.c.status.in_(retry),
                   and_(cl.c.status == "ok", cl.c.model.startswith(relabel, autoescape=True))
                   if relabel else false()))
        .order_by(c.c.comment_id)
    )
    send: dict[str, Item] = {}
    empty: dict[str, Item] = {}
    attempts: dict[str, int] = {}
    relabels: set[str] = set()
    for row in conn.execute(stmt):
        h = row.current_text_hash
        if h in send or h in empty:
            continue
        masked, _ = redact_pii(row.text_clean or "")
        item = Item(h, row.comment_id, masked, row.product_name, row.active_ingredient, row.indication)
        (empty if row.is_empty else send)[h] = item
        attempts[h] = row.attempts or 0
        if row.status == "ok":
            relabels.add(h)
    return list(send.values()), list(empty.values()), attempts, relabels


# ---------------------------------------------------------------- results -> rows

def _base(item: Item, provider, prompt_sha: str, now: datetime, attempts: int) -> dict:
    return {"text_hash": item.text_hash, "text_masked": item.text, "provider": provider.name,
            "model": _label_model(provider), "prompt_hash": prompt_sha, "attempts": attempts,
            "classified_at": now, "error": None, "label_source": "llm"}


_NO_LLM = {"llm_topic": None, "llm_sentiment": None, "llm_flag": None, "llm_reason": None, "llm_effects": None}


def _rule_row(item: Item, provider, prompt_sha: str, now: datetime) -> dict:
    return {**_base(item, provider, prompt_sha, now, 0), **_NO_LLM,
            "topic": "other", "sentiment": "neutral", "side_effect_flag": False,
            "reason": "Empty or deleted comment; not sent to the LLM.", "reported_effects": "[]",
            "safety_flag": False, "safety_terms": "[]", "safety_added": False, "status": "rule",
            "label_source": "empty"}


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


def _norm_quote(text: str) -> str:
    """Case, punctuation, emoji and spacing removed, so a quote may differ from its text only in those."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


QUOTE_MIN_CHARS = 10


def quote_matches(quote: str, text: str) -> bool:
    """Is the quote from this text? It must appear in it and be at least QUOTE_MIN_CHARS long (or the whole
    text, when the text is shorter). A missing quote never matches a text with words."""
    q, t = _norm_quote(quote), _norm_quote(text)
    return q in t and len(q) >= min(len(t), QUOTE_MIN_CHARS)


def _validate(items: list[Item], raw) -> dict[str, Label | str]:
    """Map every item's comment id to a validated Label or to an error message. BatchError when an answer
    carries an id that is not in the batch or appears twice; QuoteMismatch when an answer's quote is not
    from its own comment (answers swapped between comments). Both discard the whole batch."""
    if not isinstance(raw, list):
        raise BatchError("results is not a list")
    ids = {i.comment_id for i in items}
    seen: set[str] = set()
    for r in raw:
        rid = r.get("id") if isinstance(r, dict) else None
        if isinstance(rid, str) and (rid not in ids or rid in seen):
            # An unknown or repeated id means the model lost track of which answer belongs to which text,
            # so none of its answers can be trusted: the whole batch fails (fallback or flagged).
            raise BatchError(f"answers did not match the texts (id {rid!r} {'repeated' if rid in seen else 'not in the batch'})")
        if isinstance(rid, str):
            seen.add(rid)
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
    texts = {i.comment_id: i.text for i in items}
    wrong = [cid for cid, label in found.items()
             if isinstance(label, Label) and not quote_matches(label.quote, texts[cid])]
    if wrong:
        raise QuoteMismatch(sorted(wrong))
    return {i.comment_id: found.get(i.comment_id, "missing from the model output") for i in items}


def classify_checked(provider, items: list[Item], count) -> dict[str, Label | str]:
    """provider.classify + _validate. On a QuoteMismatch the batch is discarded and counted (count(key, n));
    a provider without a daily quota then re-sends each text alone, while a quota-limited one (Gemini)
    re-raises, so the next provider takes the texts over, or they are flagged and retried next run."""
    try:
        return _validate(items, provider.classify(items))
    except QuoteMismatch as e:
        count(f"quote_mismatch_{provider.name}", len(e.ids))
        count(f"quote_batches_{provider.name}", 1)
        if getattr(provider, "quota_limited", False) or len(items) == 1:
            raise
    labels: dict[str, Label | str] = {}
    for item in items:
        try:
            labels.update(classify_checked(provider, [item], count))
        except (ConfigError, StopRun):
            raise
        except Exception as e:  # noqa: BLE001 - this text alone failed: flagged (or the next provider)
            labels[item.comment_id] = f"{type(e).__name__}: {e}"
    return labels


# ---------------------------------------------------------------- run

QUOTA_REASON = DailyQuotaExceeded.reason


def _stopped_row(item: Item, stop: StopRun, provider, prompt_sha: str, now: datetime, attempts: int) -> dict:
    """Like a failed row, for a text the run stopped before classifying. attempts counts only real tries."""
    row = _failed_row(item, str(stop), provider, prompt_sha, now, attempts)
    row["reason"] = stop.reason
    return row


class Interrupted(KeyboardInterrupt):
    """Ctrl+C during run(): queued batches were cancelled, finished ones saved. stats: what was done."""

    def __init__(self, stats: dict):
        super().__init__("classification interrupted")
        self.stats = stats


def run(engine: Engine, provider, batch_size: int | None = None, concurrency: int | None = None,
        now: datetime | None = None, max_batches: int | None = None, relabel: str | None = None,
        redo: bool = False) -> dict:
    """Classify every pending text. Raises ConfigError (after cancelling queued batches) if the
    provider cannot work at all.

    Resumable: every finished batch is committed in its own transaction at once, so a crash, Ctrl+C or a
    quota stop keeps all work done so far, and the next run sends only what is still pending.
    On Ctrl+C no new request starts; batches already in flight are awaited and saved (they have cost
    quota), then Interrupted is raised. A second Ctrl+C stops waiting.

    When the provider stops the run (daily quota used up), no further request is made: queued
    batches are cancelled and their texts stored as failed + flagged (retried next run). A batch the
    provider did not send (Gemini cooling down) is stored the same way without counting an attempt.
    max_batches limits how many batches are sent (smoke tests); the rest simply stays pending.

    relabel (a model name prefix, e.g. "ollama") also re-sends texts whose ok label came from such a
    model, to the other models only. A relabel can only upgrade: if no other model labels the text, its
    earlier label stays as it was (stat relabel_kept).

    redo (with relabel): the texts may go to every model, the one that labelled them included, e.g. to
    label them again after a fix to that model's setup. The same rule holds: only a new ok label replaces one.
    """
    now = now or datetime.now(timezone.utc)
    batch_size = batch_size or getattr(provider, "batch_size", None) or BATCH_SIZE
    concurrency = concurrency or int(os.environ.get("LLM_CONCURRENCY") or DEFAULT_CONCURRENCY)
    prompt_sha = prompt_hash(provider.prompt)
    relabel = (relabel or None) if redo else (relabel if _check_relabel(provider, relabel) else None)
    with engine.connect() as conn:
        to_send, empty, attempts, relabels = pending(conn, provider, relabel)
    if isinstance(provider, ChainProvider):
        provider.relabel_prefix, provider.relabel, provider.redo = relabel, frozenset(relabels), redo

    stats: Counter = Counter(pending=len(to_send), rule=len(empty))
    if relabel:
        stats["relabel"] = len(relabels)
    if empty:
        _write(engine, [_rule_row(i, provider, prompt_sha, now) for i in empty])

    # Fewer texts to the model: rules, then near-duplicates (copied from an earlier label or from one
    # text sent per group). Relabel texts skip both: they are re-sent to replace a model label.
    total = len(to_send)
    to_send, members = _prefilter(engine, to_send, relabels, relabel, attempts, prompt_sha, now, stats)
    if total > len(to_send):
        stats["requests_saved"] = math.ceil(total / batch_size) - math.ceil(len(to_send) / batch_size)

    batches = [to_send[i:i + batch_size] for i in range(0, len(to_send), batch_size)]
    if max_batches is not None:
        batches = batches[:max_batches]
    state = {"stop": None}                      # the first StopRun, if any
    by_model: Counter = Counter()               # texts labelled ok per model
    events: Counter = Counter()                 # quote mismatches of a single provider (a chain counts its own)
    events_lock = threading.Lock()

    def count(key: str, n: int) -> None:
        with events_lock:
            events[key] += n

    def work(batch: list[Item]):
        """One batch: a chain handles its own providers; a single provider's answer is validated here."""
        if isinstance(provider, ChainProvider):
            return provider.classify(batch)
        return ChainResult([Served(provider, batch, labels=classify_checked(provider, batch, count))])

    def save(future, batch: list[Item]) -> None:
        """Turn one finished batch into rows and commit them (its own transaction)."""
        try:
            raw = future.result()
        except (StopRun, CancelledError) as e:
            for f in futures:
                f.cancel()
            if isinstance(e, StopRun) and state["stop"] is None:
                state["stop"] = e
            this = e if isinstance(e, StopRun) else state["stop"]
            sent = isinstance(e, StopRun) and e.sent
            if sent:
                stats["batches"] += 1
                stats["sent"] += len(batch)
            kept = sum(i.text_hash in relabels for i in batch)
            if kept:                                          # relabel texts keep their earlier label
                stats["relabel_kept"] += kept
                batch = [i for i in batch if i.text_hash not in relabels]
                if not batch:
                    return
            batch = batch + [m for i in batch for m in members.get(i.text_hash, [])]   # near-duplicates too
            stats[this.stat] += 0 if sent else len(batch)     # texts not sent because of the stop
            stats["failed"] += len(batch)
            stats["flagged"] += len(batch)
            _write(engine, [_stopped_row(i, this, provider, prompt_sha, now, attempts.get(i.text_hash, 0) + sent)
                            for i in batch])
            return
        except ConfigError:
            raise
        except Exception as e:  # noqa: BLE001 - any batch failure is flagged for review
            raw = e
        parts = raw if isinstance(raw, ChainResult) else [_served(provider, batch, raw)]
        rows = []
        for part in parts:
            rows += _part_rows(part, attempts, prompt_sha, now, stats, by_model, relabels, members)
        _write(engine, rows)

    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))
    futures: dict = {}
    handled = set()
    try:
        with _sigint_deferred():                # a Ctrl+C inside submit() would lose that batch's future
            for b in batches:
                futures[pool.submit(work, b)] = b
        for future in as_completed(futures):
            handled.add(future)
            save(future, futures[future])
    except ConfigError:
        for f in futures:
            f.cancel()
        pool.shutdown(wait=True)
        raise
    except BaseException as e:                  # Ctrl+C (or a crash): keep what is done, start nothing new
        pool.shutdown(wait=False, cancel_futures=True)
        try:
            for future, batch in futures.items():
                if future in handled or future.cancelled():
                    continue
                handled.add(future)
                try:
                    future.exception()          # wait for the request in flight
                except CancelledError:
                    continue
                save(future, batch)
        except KeyboardInterrupt:               # a second Ctrl+C: stop waiting
            pass
        if isinstance(e, KeyboardInterrupt):
            raise Interrupted(_finish(stats, provider, by_model, events)) from e
        raise
    pool.shutdown(wait=True)
    return _finish(stats, provider, by_model, events)


RULES = SimpleNamespace(name="rules", status="rule", model=None, label_model=None)


def _prefilter(engine: Engine, items: list[Item], relabels: set[str], relabel: str | None, attempts: dict,
               prompt_sha: str, now: datetime, stats: Counter) -> tuple[list[Item], dict[str, list[Item]]]:
    """Label what needs no model call and return (texts to send, near-duplicates per sent text).

    1. Rules (prefilter.rule_label): emoji only, only @-mentions, pleasantries. Never on "?", digits or
       anything the side-effect lexicon finds; the safety net still runs on the text.
    2. Near-duplicates: same label_key (only case, punctuation and spacing differ) AND same product.
       A group whose key already has a model label from an earlier run copies that model answer; any
       other group sends one text, and its result is copied to the rest (see _part_rows).
    Every copy goes through the safety net with its own text.
    """
    rows, rest = [], []
    for item in items:
        rule = None if item.text_hash in relabels else rule_label(item.text, item.indication)
        if rule is None:
            rest.append(item)
            continue
        row = _ok_row(item, Label(id=item.comment_id, **rule), RULES, prompt_sha, now, 0)
        rows.append({**row, **_NO_LLM, "label_source": "rule"})
        stats["rules"] += 1
        stats["flagged"] += row["side_effect_flag"]

    groups: dict[tuple, list[Item]] = {}
    send: list[Item] = []
    for item in rest:
        if item.text_hash in relabels:
            send.append(item)                              # relabel texts are always sent themselves
        else:
            groups.setdefault((label_key(item.text), item.product), []).append(item)
    if groups:
        with engine.connect() as conn:
            earlier = _earlier_labels(conn, set(groups), {i.text_hash for i in items}, relabel)
    members: dict[str, list[Item]] = {}
    for key, group in groups.items():
        source = earlier.get(key)
        if source is None:
            send.append(group[0])
            if len(group) > 1:
                members[group[0].text_hash] = group[1:]
            continue
        src, answer = source
        for item in group:
            row = _ok_row(item, Label(id=item.comment_id, **answer), src, src.prompt_hash, now,
                          attempts.get(item.text_hash, 0))
            rows.append({**row, "label_source": "dedup"})
            stats["ok"] += 1
            stats["dedup_earlier"] += 1
            stats["flagged"] += row["side_effect_flag"]
            stats["safety_added"] += row["safety_added"]
    if rows:
        _write(engine, rows)
    send.sort(key=lambda i: i.comment_id)
    return send, members


def _earlier_labels(conn: Connection, keys: set[tuple], pending_hashes: set[str], relabel: str | None) -> dict:
    """(label_key, product) -> (source provider, model answer) from ok model labels of other texts."""
    c, cl = db.comments, db.classifications
    p, cp, pr = db.posts, db.campaigns, db.products
    stmt = (select(cl, pr.c.product_name)
            .join(c, c.c.current_text_hash == cl.c.text_hash)
            .outerjoin(p, p.c.post_id == c.c.post_id)
            .outerjoin(cp, cp.c.campaign_id == p.c.campaign_id)
            .outerjoin(pr, pr.c.product_id == cp.c.product_id)
            .where(cl.c.status == "ok", cl.c.llm_topic.is_not(None))
            .order_by(cl.c.classified_at, cl.c.text_hash))
    found: dict = {}
    for r in conn.execute(stmt).mappings():
        if r["text_hash"] in pending_hashes or (relabel and (r["model"] or "").startswith(relabel)):
            continue
        key = (label_key(r["text_masked"]), r["product_name"])
        if key not in keys or key in found:
            continue
        try:
            answer = {"topic": r["llm_topic"], "sentiment": r["llm_sentiment"], "side_effect_flag": r["llm_flag"],
                      "reason": r["llm_reason"], "reported_effects": json.loads(r["llm_effects"] or "[]")}
            Label(id="x", **answer)
        except (ValueError, TypeError):
            continue
        src = SimpleNamespace(name=r["provider"], status="ok", model=r["model"], label_model=r["model"],
                              prompt_hash=r["prompt_hash"])
        found[key] = (src, answer)
    return found


def _check_relabel(provider, prefix: str | None) -> bool:
    """True when relabelling applies; ConfigError when no model other than PREFIX's could do it."""
    if not prefix:
        return False
    models = [_label_model(p) or p.name for p in getattr(provider, "providers", [provider])]
    if all(m.startswith(prefix) for m in models):
        raise ConfigError(f"--relabel-model {prefix}: every model in this run ({', '.join(models)}) starts "
                          f"with {prefix!r}; relabelling needs another model (e.g. Gemini with its quota back)")
    return True


@contextmanager
def _sigint_deferred():
    """Hold back Ctrl+C for a moment and raise it afterwards (main thread with the default handler only)."""
    if threading.current_thread() is not threading.main_thread() or \
            signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        yield
        return
    pressed = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: pressed.append(signum))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if pressed:
        raise KeyboardInterrupt


def _finish(stats: Counter, provider, by_model: Counter, events: Counter | None = None) -> dict:
    stats.update(getattr(provider, "events", {}))
    stats.update(events or {})
    out = dict(stats)
    if by_model:
        out["by_model"] = dict(by_model)
    return out


def _served(provider, batch: list[Item], raw) -> Served:
    """A single provider's answer (or exception) for one batch, as a Served part."""
    if isinstance(raw, Exception):
        return Served(provider, batch, error=raw)
    try:
        return Served(provider, batch, labels=_validate(batch, raw))
    except BatchError as e:
        return Served(provider, batch, error=e)


def _part_rows(part: Served, attempts: dict, prompt_sha: str, now: datetime, stats: Counter,
               by_model: Counter, relabels: set[str] | frozenset[str] = frozenset(),
               members: dict[str, list[Item]] | None = None) -> list[dict]:
    """Rows for one Served part, tagged with the provider and model that produced them.

    A relabel text gets a row only for a new ok label; otherwise its earlier label stays untouched.
    Each text's near-duplicates (members) get the same model answer, with the safety net run on their
    own text, or are flagged with it when it failed.
    """
    members = members or {}
    sent = part.sent
    if sent:
        stats["batches"] += 1
        stats["sent"] += len(part.items)
    else:                                                  # provider paused: no request, no attempt
        stats["not_sent"] += sum(i.text_hash not in relabels for i in part.items) + \
            sum(len(members.get(i.text_hash, [])) for i in part.items)
    error = f"{type(part.error).__name__}: {part.error}" if part.error is not None else None
    rows = []
    for item in part.items:
        tries = attempts.get(item.text_hash, 0) + sent
        res = error if error is not None else part.labels[item.comment_id]
        if item.text_hash in relabels and not isinstance(res, Label):
            stats["relabel_kept"] += 1
            continue
        if item.text_hash in relabels and isinstance(res, Label):
            stats["relabelled"] += 1
        rows.append(_result_row(item, res, part.provider, prompt_sha, now, tries, stats, by_model))
        for m in members.get(item.text_hash, []):
            row = _result_row(m, res, part.provider, prompt_sha, now, attempts.get(m.text_hash, 0), stats, by_model)
            row["label_source"] = "dedup"
            stats["dedup"] += 1
            rows.append(row)
    return rows


def _result_row(item: Item, res, provider, prompt_sha: str, now: datetime, tries: int, stats: Counter,
                by_model: Counter) -> dict:
    """An ok row for a Label (safety net on this item's own text), else a failed + flagged row."""
    if isinstance(res, Label):
        row = _ok_row(item, res, provider, prompt_sha, now, tries)
        stats["ok"] += 1
        by_model[row["model"]] += 1
        stats["safety_added"] += row["safety_added"]
        stats["flagged"] += row["side_effect_flag"]
    else:
        row = _failed_row(item, res, provider, prompt_sha, now, tries)
        stats["failed"] += 1
        stats["flagged"] += 1
    return row


def rescan(engine: Engine) -> int:
    """Run today's safety net over every stored label that is not flagged, so a lexicon change also
    reaches texts labelled before it. It can only add flags, makes no model call, and is idempotent.
    Returns how many labels it newly flagged."""
    cl, c, po, ca, pr = db.classifications, db.comments, db.posts, db.campaigns, db.products
    q = (select(cl.c.text_hash, cl.c.text_masked, cl.c.topic, cl.c.sentiment, cl.c.reason, cl.c.reported_effects,
                pr.c.indication)
         .join(c, c.c.current_text_hash == cl.c.text_hash)
         .outerjoin(po, po.c.post_id == c.c.post_id).outerjoin(ca, ca.c.campaign_id == po.c.campaign_id)
         .outerjoin(pr, pr.c.product_id == ca.c.product_id)
         .where(cl.c.side_effect_flag == false(), cl.c.status.in_(["ok", "rule"])))
    updates: dict[str, dict] = {}
    with engine.connect() as conn:
        for r in conn.execute(q).mappings():
            if r["text_hash"] in updates or not scan(r["text_masked"] or "", r["indication"]):
                continue
            label = {"topic": r["topic"], "sentiment": r["sentiment"], "side_effect_flag": False,
                     "reason": r["reason"] or "", "reported_effects": json.loads(r["reported_effects"] or "[]")}
            final = apply_safety_net(label, r["text_masked"], r["indication"])
            updates[r["text_hash"]] = {
                "topic": final.topic, "side_effect_flag": final.side_effect_flag, "reason": final.reason,
                "reported_effects": json.dumps(final.reported_effects), "safety_flag": final.safety_flag,
                "safety_terms": json.dumps(final.safety_terms, ensure_ascii=False),
                "safety_added": final.safety_added}
    if updates:
        with engine.begin() as conn:
            for h, values in updates.items():
                conn.execute(update(cl).where(cl.c.text_hash == h).values(**values))
    return len(updates)


def _write(engine: Engine, rows: list[dict]) -> None:
    with engine.begin() as conn:
        db.upsert(conn, db.classifications, rows, ["text_hash"], keep_existing_when_null=False)
