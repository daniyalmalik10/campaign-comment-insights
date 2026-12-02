"""OllamaProvider with a fake requests session (no network, no Ollama needed)."""
import json
import threading

import pytest
import requests

from insights import classify
from insights.classify import OUTPUT_SCHEMA, ConfigError, Item, OllamaProvider, run
from conftest import quoted_response
from test_classify import by_comment, comment, label
from test_gemini import FakeResponse

MODEL = "qwen2.5:7b"
TAGS = FakeResponse(200, {"models": [{"name": MODEL, "model": MODEL}, {"name": "llama3.1:8b"}]})


def chat(results, done_reason="stop"):
    return FakeResponse(200, {"model": MODEL, "done": True, "done_reason": done_reason,
                              "message": {"role": "assistant", "content": json.dumps({"results": results})}})


def ok_all(items):
    return chat([label(i["id"]) for i in items])


class OllamaSession:
    """Stands in for requests.Session: get(/api/tags) and post(/api/chat)."""

    def __init__(self, *script, tags=TAGS):
        self.script = list(script)       # chat responses, exceptions or callables(items) -> response
        self.tags = tags
        self.gets, self.calls, self.lock = [], [], threading.Lock()

    def get(self, url, timeout=None):
        self.gets.append(url)
        if isinstance(self.tags, Exception):
            raise self.tags
        return self.tags

    def post(self, url, json=None, timeout=None):
        items = _items(json)
        with self.lock:
            self.calls.append({"url": url, "body": json, "timeout": timeout, "items": items})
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
    user = next(m["content"] for m in body["messages"] if m["role"] == "user")
    return json.loads(user.split("\n", 1)[1])


def ollama(session, **kw):
    return OllamaProvider(session=session, host="http://localhost:11434", model=MODEL, prompt="PROMPT", **kw)


# ---------------------------------------------------------------- request and response

def test_request_shape(engine, load):
    load("d1", [comment(f"CMT-{n}", f"Kommentar {n}, mail an anna@example.com") for n in range(1, 13)])
    session = OllamaSession(ok_all)
    stats = run(engine, ollama(session, batch_size=10))
    assert stats["ok"] == 12
    assert [len(c["items"]) for c in session.calls] == [10, 2]             # batches of OLLAMA_BATCH_SIZE
    call = session.calls[0]
    assert call["url"] == "http://localhost:11434/api/chat" and call["timeout"] == 600
    body = call["body"]
    assert body["model"] == MODEL and body["stream"] is False
    assert body["format"] == OUTPUT_SCHEMA                                  # same schema as Gemini
    assert body["options"] == {"temperature": 0, "num_ctx": 8192}
    assert body["messages"][0] == {"role": "system", "content": "PROMPT"}
    assert call["items"][0] == {"id": "CMT-000001", "product": "Calmeryn Night", "ingredient": "Doxylamine succinate",
                                "indication": "Sleep aid", "text": "Kommentar 1, mail an [email]"}
    row = by_comment(engine)["CMT-000001"]
    assert (row["status"], row["provider"], row["model"]) == ("ok", "ollama", f"ollama/{MODEL}")


def test_same_prompt_and_user_message_as_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    items = [Item("h", "CMT-1", "Mir ist übel", "Gastrelle", "Omeprazole", "Heartburn relief")]
    o = OllamaProvider(session=OllamaSession(ok_all), check=False)
    g = classify.GeminiProvider(session=object())
    assert o.prompt == g.prompt == classify.load_prompt()
    gemini_user = g.body(items)["contents"][0]["parts"][0]["text"]
    assert o.body(items)["messages"][1]["content"] == gemini_user == classify.user_message(items)
    assert "übel" in gemini_user                                            # not escaped to ü


def test_gemini_and_ollama_schemas_describe_the_same_fields():
    def norm(s):
        if isinstance(s, dict):
            return {k: norm(v) for k, v in s.items()
                    if k not in ("additionalProperties", "propertyOrdering")} | (
                {"type": s["type"].lower()} if "type" in s else {})
        if isinstance(s, list):
            return [norm(x) for x in s]
        return s
    assert norm(classify.GEMINI_SCHEMA) == norm(OUTPUT_SCHEMA)


@pytest.mark.parametrize("response, error_text", [
    (chat([], done_reason="length"), "cut off"),
    (FakeResponse(200, {"message": {"role": "assistant", "content": "not json"}}), "not the expected JSON"),
    (FakeResponse(500, {"error": "llama runner crashed"}), "HTTP 500"),
    (requests.ReadTimeout("slow"), "ReadTimeout"),
])
def test_bad_answers_fail_the_batch_and_flag_it(engine, load, response, error_text):
    load("d1", [comment("CMT-1", "Gut")])
    stats = run(engine, ollama(OllamaSession(response)))
    row = by_comment(engine)["CMT-000001"]
    assert stats["failed"] == 1 and row["status"] == "failed" and row["side_effect_flag"]
    assert error_text in row["error"]


def test_invalid_item_fails_only_that_text(engine, load):
    load("d1", [comment("CMT-1", "Gut"), comment("CMT-2", "Auch gut")])
    session = OllamaSession(lambda items: chat([label("CMT-000001"), dict(label("CMT-000002"), topic="angry")]))
    stats = run(engine, ollama(session, batch_size=2))
    rows = by_comment(engine)
    assert stats["ok"] == 1 and rows["CMT-000002"]["status"] == "failed" and "topic" in rows["CMT-000002"]["error"]


def test_one_text_per_request_by_default(engine, load):
    load("d1", [comment(f"CMT-{n}", f"Kommentar {n}") for n in range(1, 4)])
    session = OllamaSession(ok_all)
    assert run(engine, ollama(session))["ok"] == 3
    assert [len(c["items"]) for c in session.calls] == [1, 1, 1]


@pytest.mark.parametrize("ids", [["CMT-000002"], ["CMT-000001", "CMT-000001"]], ids=["wrong id", "id twice"])
def test_answer_under_a_wrong_or_repeated_id_fails_the_whole_batch(engine, load, ids):
    """qwen2.5:7b once put a comment's answer under its neighbour's id. One text per request makes that
    impossible to miss: an id that is not the text's own fails the request, and the text is flagged."""
    load("d1", [comment("CMT-1", "Hilft gut"), comment("CMT-2", "Mir ist übel")])
    session = OllamaSession(lambda items: chat([label(i) for i in ids]) if items[0]["id"] == "CMT-000001"
                            else chat([label(items[0]["id"])]))
    stats = run(engine, ollama(session))
    rows = by_comment(engine)
    assert stats["ok"] == 1 and stats["failed"] == 1
    assert rows["CMT-000001"]["status"] == "failed" and rows["CMT-000001"]["side_effect_flag"]
    assert "answers did not match the texts" in rows["CMT-000001"]["error"]
    assert rows["CMT-000002"]["status"] == "ok"


# ---------------------------------------------------------------- start-up check

def test_missing_model_says_how_to_pull_it():
    session = OllamaSession(ok_all, tags=FakeResponse(200, {"models": [{"name": "llama3.1:8b"}]}))
    with pytest.raises(ConfigError, match=r"ollama pull qwen2\.5:7b"):
        ollama(session)
    assert session.gets == ["http://localhost:11434/api/tags"] and session.calls == []


def test_ollama_not_running_is_a_clear_config_error():
    session = OllamaSession(ok_all, tags=requests.ConnectionError("refused"))
    with pytest.raises(ConfigError, match="Ollama is not running at http://localhost:11434"):
        ollama(session)


def test_latest_tag_matches_a_bare_model_name():
    session = OllamaSession(ok_all, tags=FakeResponse(200, {"models": [{"name": "mistral:latest"}]}))
    assert OllamaProvider(session=session, model="mistral", prompt="P").model == "mistral"


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "gpu-box:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.setenv("OLLAMA_BATCH_SIZE", "5")
    p = OllamaProvider(session=OllamaSession(ok_all), prompt="P")
    assert (p.host, p.model, p.batch_size) == ("http://gpu-box:11434", "llama3.1:8b", 5)
    monkeypatch.setenv("OLLAMA_BATCH_SIZE", "0")
    with pytest.raises(ConfigError, match="OLLAMA_BATCH_SIZE"):
        OllamaProvider(session=OllamaSession(ok_all), prompt="P")


def test_model_removed_during_the_run_stops_it(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    with pytest.raises(ConfigError, match="ollama pull"):
        run(engine, ollama(OllamaSession(FakeResponse(404, {"error": "model not found"}))))


def test_make_provider_ollama(monkeypatch):
    session = OllamaSession(ok_all)
    monkeypatch.setattr(classify, "OllamaProvider", lambda: ollama(session))
    assert classify.make_provider("ollama").name == "ollama" and session.gets
