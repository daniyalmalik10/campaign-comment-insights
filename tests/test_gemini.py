"""GeminiProvider and the free-tier handling, with a fake requests session (no network)."""
import json
import threading
from itertools import pairwise

import pytest
import requests

import main
from insights import classify
from insights.classify import (
    QUOTA_REASON, ConfigError, DailyQuotaExceeded, GeminiProvider, OfflineProvider, ProviderPaused, Throttle, run,
)
from conftest import quoted_response
from insights.topics import TOPIC_NAMES
from test_classify import by_comment, comment, label, rows

KEY = "test-key-123"


class FakeResponse:
    def __init__(self, status, data):
        self.status_code, self._data = status, data
        self.text = json.dumps(data)

    def json(self):
        return self._data


class FakeSession:
    """Stands in for requests.Session: post(url, headers=, json=, timeout=)."""

    def __init__(self, *script):
        self.script = list(script)       # responses, exceptions or callables(items) -> response
        self.calls, self.lock = [], threading.Lock()

    def post(self, url, headers=None, json=None, timeout=None):
        items = _items(json)
        with self.lock:
            self.calls.append({"url": url, "headers": headers, "body": json, "timeout": timeout, "items": items})
            step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if callable(step):
            step = step(items)
        if isinstance(step, Exception):
            raise step
        return quoted_response(step, items)

    @property
    def sent(self):
        return [i for c in self.calls for i in c["items"]]


def _items(body):
    text = body["contents"][0]["parts"][0]["text"]
    return json.loads(text.split("\n", 1)[1])


def answer(results, finish="STOP", thought=True):
    parts = [{"text": "Let me think about these comments...", "thought": True}] if thought else []
    parts.append({"text": json.dumps({"results": results})})
    return FakeResponse(200, {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish}]})


def ok_all(items):
    return answer([label(i["id"]) for i in items])


def error(code, status, message, details=()):
    return FakeResponse(code, {"error": {"code": code, "status": status, "message": message, "details": list(details)}})


def rate_limited(delay="7s"):
    return error(429, "RESOURCE_EXHAUSTED", "Quota exceeded for metric requests per minute", [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                         "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
    ])


def daily_quota():
    return error(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota", [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                         "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "40s"},
    ])


class FakeTime:
    def __init__(self):
        self.now, self.sleeps, self.lock = 0.0, [], threading.Lock()

    def clock(self):
        return self.now

    def sleep(self, seconds):
        with self.lock:
            self.sleeps.append(seconds)
            self.now += seconds


def gemini(session, rpm=600, fake_time=None, **kw):
    t = fake_time or FakeTime()
    kw.setdefault("batch_size", 25)
    return GeminiProvider(session=session, api_key=KEY, model="gemini-3.5-flash", rpm=rpm, prompt="PROMPT",
                          sleep=t.sleep, clock=t.clock, **kw)


# ---------------------------------------------------------------- request and response

def test_request_shape_key_only_in_header(engine, load):
    load("d1", [comment("CMT-1", "Hilft gut, mail mir an anna@example.com")])
    session = FakeSession(ok_all)
    run(engine, gemini(session))
    (call,) = session.calls
    assert call["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent"
    assert KEY not in call["url"] and call["headers"]["x-goog-api-key"] == KEY
    body = call["body"]
    assert KEY not in json.dumps(body)
    assert body["systemInstruction"] == {"parts": [{"text": "PROMPT"}]}
    cfg = body["generationConfig"]
    assert cfg["temperature"] == 0 and cfg["responseMimeType"] == "application/json"
    assert cfg["responseSchema"]["properties"]["results"]["items"]["properties"]["topic"]["enum"] == list(TOPIC_NAMES)
    assert {s["category"]: s["threshold"] for s in body["safetySettings"]} == {
        "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE", "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
        "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE", "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE"}
    assert call["items"] == [{"id": "CMT-000001", "product": "Calmeryn Night", "ingredient": "Doxylamine succinate",
                              "indication": "Sleep aid", "text": "Hilft gut, mail mir an [email]"}]
    assert KEY not in repr(gemini(session))


def test_thought_parts_are_skipped_and_results_validated(engine, load):
    load("d1", [comment("CMT-1", "Gut"), comment("CMT-2", "Wirkt super, nur am nächsten Morgen bin ich total benommen")])
    stats = run(engine, gemini(FakeSession(ok_all)))
    got = by_comment(engine)
    assert stats["ok"] == 2 and stats["safety_added"] == 1
    assert got["CMT-000001"]["status"] == "ok" and got["CMT-000001"]["provider"] == "gemini"
    assert got["CMT-000002"]["side_effect_flag"] and got["CMT-000002"]["topic"] == "side_effect"


@pytest.mark.parametrize("response, error_text", [
    (FakeResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}}), "prompt blocked"),
    (answer([], finish="SAFETY"), "finishReason SAFETY"),
    (answer([], finish="MAX_TOKENS"), "finishReason MAX_TOKENS"),
    (FakeResponse(200, {"candidates": []}), "no candidates"),
])
def test_blocked_or_cut_off_answer_fails_the_batch(engine, load, response, error_text):
    load("d1", [comment("CMT-1", "Gut")])
    stats = run(engine, gemini(FakeSession(response)))
    (row,) = rows(engine).values()
    assert stats["failed"] == 1 and row["status"] == "failed" and row["side_effect_flag"]
    assert error_text in row["error"]


# ---------------------------------------------------------------- retries and limits

def test_rate_limit_waits_googles_retry_delay(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    t, session = FakeTime(), FakeSession(rate_limited("7s"), ok_all)
    stats = run(engine, gemini(session, fake_time=t))
    assert stats["ok"] == 1 and len(session.calls) == 2
    assert 7 in t.sleeps


def test_server_errors_back_off_then_succeed(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    t = FakeTime()
    session = FakeSession(error(503, "UNAVAILABLE", "overloaded"), requests.ConnectionError("reset"), ok_all)
    provider = gemini(session, fake_time=t)
    assert run(engine, provider)["ok"] == 1
    assert [s for s in t.sleeps if s >= 2] == [10, 30] and provider.available()


def test_at_most_two_retries_then_gemini_pauses(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    t = FakeTime()
    session = FakeSession(error(503, "UNAVAILABLE", "This model is currently experiencing high demand."))
    provider = gemini(session, fake_time=t)
    stats = run(engine, provider)
    assert len(session.calls) == 3                                   # 1 try + GEMINI_MAX_RETRIES (2)
    assert provider.paused() and not provider.available()
    (row,) = rows(engine).values()
    assert row["status"] == "failed" and row["side_effect_flag"] and row["attempts"] == 1
    assert "gave up after 3 tries: server error (503)" in row["error"] and "paused for 300 s" in row["error"]
    assert stats["failed"] == 1 and stats["sent"] == 1


def test_retries_honour_googles_retry_delay_and_the_setting(engine, load, monkeypatch):
    load("d1", [comment("CMT-1", "Gut")])
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "1")
    t = FakeTime()
    session = FakeSession(rate_limited("42s"))
    run(engine, gemini(session, fake_time=t))
    assert len(session.calls) == 2 and 42 in t.sleeps


def test_paused_gemini_sends_nothing_until_the_cooldown_ends(engine, load, capsys):
    load("d1", [comment(f"CMT-{n}", f"Kommentar Nummer {n}") for n in range(1, 101)])     # 4 batches of 25
    t = FakeTime()
    session = FakeSession(error(503, "UNAVAILABLE", "overloaded"))
    provider = gemini(session, fake_time=t)
    stats = run(engine, provider, concurrency=1)
    assert len(session.calls) == 3                   # only the first batch's tries; the others are skipped
    assert stats["sent"] == 25 and stats["not_sent"] == 75 and stats["failed"] == stats["flagged"] == 100
    stored = list(rows(engine).values())
    assert all(r["status"] == "failed" and r["side_effect_flag"] and r["topic"] == "side_effect" for r in stored)
    assert sum(r["attempts"] == 0 and "paused" in r["error"] for r in stored) == 75
    main.print_classification(provider, stats)
    assert "Gemini paused after repeated errors: 75 texts not sent" in capsys.readouterr().out

    t.now += 301                                     # cooldown over: Gemini is tried again
    session.script = [ok_all]
    assert provider.available()
    assert run(engine, provider)["ok"] == 100


def test_paused_provider_raises_without_a_request():
    session = FakeSession(ok_all)
    p = gemini(session)
    p._start_cooldown()
    with pytest.raises(ProviderPaused) as e:
        p.classify([classify.Item("h", "CMT-1", "x", None, None, None)])
    assert session.calls == [] and not e.value.sent


def test_gemini_settings_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_BATCH_SIZE", "50")
    monkeypatch.setenv("GEMINI_COOLDOWN", "60")
    p = GeminiProvider(session=object(), api_key=KEY, prompt="P")
    assert (p.batch_size, p.cooldown, p.max_retries) == (50, 60, 2)
    monkeypatch.delenv("GEMINI_BATCH_SIZE")
    assert GeminiProvider(session=object(), api_key=KEY, prompt="P").batch_size == 80
    for name, bad in (("GEMINI_BATCH_SIZE", "500"), ("GEMINI_MAX_RETRIES", "x"), ("GEMINI_COOLDOWN", "-1")):
        monkeypatch.setenv(name, bad)
        with pytest.raises(ConfigError, match=name):
            GeminiProvider(session=object(), api_key=KEY, prompt="P")
        monkeypatch.delenv(name)


def test_daily_quota_stops_calling_and_flags_the_rest(engine, load):
    load("d1", [comment(f"CMT-{n}", f"Kommentar Nummer {n}") for n in range(1, 101)])     # 4 batches
    session = FakeSession(ok_all, daily_quota())     # first request works, every later one hits the cap
    provider = gemini(session)
    stats = run(engine, provider, concurrency=1)
    assert len(session.calls) == 2                   # no request after the daily cap
    assert provider.quota_exhausted.is_set()
    assert stats["ok"] == 25 and stats["quota_stopped"] == 75 and stats["failed"] == 75
    stopped = [r for r in rows(engine).values() if r["status"] == "failed"]
    assert len(stopped) == 75
    assert all(r["side_effect_flag"] and r["topic"] == "side_effect" and r["reason"] == QUOTA_REASON
               and r["attempts"] == 0 for r in stopped)

    # next day: only the 75 are sent again
    session2 = FakeSession(ok_all)
    stats2 = run(engine, gemini(session2))
    assert len(session2.sent) == 75 and stats2["ok"] == 75
    assert {r["status"] for r in rows(engine).values()} == {"ok"}


def test_daily_quota_detection():
    assert classify._is_daily_quota(daily_quota().json()["error"]["details"], "")
    assert not classify._is_daily_quota(rate_limited().json()["error"]["details"], "")
    assert classify._retry_delay(rate_limited("37s").json()["error"]["details"]) == 37


def test_provider_raises_daily_quota_without_a_request_once_set():
    session = FakeSession(ok_all)
    p = gemini(session)
    p.quota_exhausted.set()
    item = classify.Item("h", "CMT-1", "x", None, None, None)
    with pytest.raises(DailyQuotaExceeded):
        p.classify([item])
    assert session.calls == []


# ---------------------------------------------------------------- configuration

def test_invalid_key_stops_the_run_and_writes_nothing(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    bad = error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.",
                [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}])
    with pytest.raises(ConfigError, match="API key not valid"):
        run(engine, gemini(FakeSession(bad)))
    assert rows(engine) == {}


def test_missing_key_fails_before_any_request(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        GeminiProvider(session=FakeSession(ok_all), prompt="PROMPT")


def test_make_provider_gemini_and_offline(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
    p = classify.make_provider("gemini")
    assert isinstance(p, GeminiProvider) and p.model == "gemini-2.5-flash-lite"
    assert isinstance(classify.make_provider("offline"), OfflineProvider)
    monkeypatch.setenv("LLM_PROVIDER", "offline")
    assert isinstance(classify.make_provider(), OfflineProvider)
    with pytest.raises(ConfigError, match="unknown LLM provider"):
        classify.make_provider("gpt")


# ---------------------------------------------------------------- throttle

def test_throttle_spaces_requests_across_threads():
    t = Throttle(rpm=6, clock=lambda: 100.0, sleep=lambda s: None)
    starts, lock = [], threading.Lock()

    def worker():
        for _ in range(3):
            s = t.wait()
            with lock:
                starts.append(s)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    starts.sort()
    assert len(starts) == 12
    assert all(b - a >= 10 for a, b in pairwise(starts))


def test_throttle_sleeps_until_the_slot():
    ft = FakeTime()
    t = Throttle(rpm=8, clock=ft.clock, sleep=ft.sleep)
    t.wait()
    t.wait()
    assert ft.sleeps == [7.5] and ft.now == 7.5


def test_parallel_batches_never_exceed_rpm(engine, load):
    load("d1", [comment(f"CMT-{n}", f"Kommentar Nummer {n}") for n in range(1, 101)])
    starts, lock = [], threading.Lock()
    session = FakeSession(ok_all)
    p = gemini(session, rpm=8)
    original = p.throttle.wait

    def recording_wait():
        s = original()
        with lock:
            starts.append(s)
        return s

    p.throttle.wait = recording_wait
    assert run(engine, p, concurrency=4)["ok"] == 100
    starts.sort()
    assert len(starts) == 4 and all(b - a >= 7.5 for a, b in pairwise(starts))
