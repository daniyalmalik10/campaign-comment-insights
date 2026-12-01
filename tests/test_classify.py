import csv
import json
import threading
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from conftest import make_engine
from insights import db
from insights.classify import (
    AnthropicProvider, ConfigError, OUTPUT_SCHEMA, OfflineProvider, Label, run,
)
from insights.extract import ALIASES
from insights.load import load_delivery

PRODUCTS = [
    {"product_id": "P001", "product_name": "Calmeryn Night", "active_ingredient": "Doxylamine succinate",
     "indication": "Sleep aid", "brand_owner": "Halvoria"},
    {"product_id": "P002", "product_name": "Gastrelle", "active_ingredient": "omeprazole",
     "indication": "Heartburn relief", "brand_owner": "Halvoria"},
]
CAMPAIGNS = [{"campaign_id": "CMP-001", "product_id": "P001", "campaign_name": "Sleep", "channel": "IG"},
             {"campaign_id": "CMP-002", "product_id": "P002", "campaign_name": "Heart", "channel": "FB"}]
POSTS = [{"post_id": "PST-0001", "campaign_id": "CMP-001", "channel": "IG", "caption": "a"},
         {"post_id": "PST-0002", "campaign_id": "CMP-002", "channel": "FB", "caption": "b"}]


def comment(cid, text, post="PST-0001", edited=""):
    return {"comment_id": cid, "post_id": post, "author_handle": "x", "comment_text": text,
            "created_at": "2026-01-03T10:00:00Z", "like_count": "1", "edited_at": edited}


def write_delivery(folder, comments):
    folder.mkdir()
    for kind, rows in (("products", PRODUCTS), ("campaigns", CAMPAIGNS), ("posts", POSTS), ("comments", comments)):
        with open(folder / f"{kind}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ALIASES[kind]))
            w.writeheader()
            w.writerows(rows)
    return folder


@pytest.fixture
def engine(tmp_path):
    e = make_engine(tmp_path)
    db.init_db(e)
    return e


@pytest.fixture
def load(engine, tmp_path):
    def _load(name, comments):
        return load_delivery(engine, write_delivery(tmp_path / name, comments))
    return _load


class FakeClient:
    """Stands in for anthropic.Anthropic: client.beta.messages.create(**kwargs)."""

    def __init__(self, answer=None):
        self.calls, self.lock = [], threading.Lock()
        self.answer = answer or (lambda items: {"results": [label(i["id"]) for i in items]})
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        items = json.loads(kwargs["messages"][0]["content"].split("\n", 1)[1])
        with self.lock:
            self.calls.append((kwargs, items))
        out = self.answer(items)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="thinking", thinking=""),
                                        SimpleNamespace(type="text", text=json.dumps(out))])

    @property
    def sent(self):
        return [i for _, items in self.calls for i in items]


def label(cid, topic="effect", flag=False, sentiment="positive", reason="Model says so.", effects=()):
    return {"id": cid, "topic": topic, "sentiment": sentiment, "side_effect_flag": flag,
            "reason": reason, "reported_effects": list(effects)}


def provider(client):
    return AnthropicProvider(client=client, model="claude-opus-5-5", effort="low", prompt="PROMPT")


def rows(engine):
    with engine.connect() as conn:
        return {r["text_hash"]: dict(r) for r in conn.execute(select(db.classifications)).mappings()}


def by_comment(engine):
    """comment_id -> classification row (via current_text_hash)."""
    c, cl = db.comments, db.classifications
    with engine.connect() as conn:
        q = select(c.c.comment_id, cl).join(cl, cl.c.text_hash == c.c.current_text_hash)
        return {r["comment_id"]: dict(r) for r in conn.execute(q).mappings()}


def test_request_shape(engine, load):
    load("d1", [comment("CMT-1", "Hilft super")])
    client = FakeClient()
    run(engine, provider(client))
    kwargs, _ = client.calls[0]
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}}
    assert kwargs["system"][0]["text"] == "PROMPT"
    assert kwargs["fallbacks"] == "default" and kwargs["betas"] == ["server-side-fallback-2026-07-01"]


def test_payload_has_product_context_and_masked_pii(engine, load):
    load("d1", [comment("CMT-1", "Schwindel! Meldet euch: anna@example.com oder +49 151 23456789", post="PST-0002"),
                comment("CMT-2", "Gut", post="PST-0999")])                       # orphan: no product
    client = FakeClient()
    run(engine, provider(client))
    sent = {i["id"]: i for i in client.sent}
    assert sent["CMT-000001"] == {"id": "CMT-000001", "product": "Gastrelle", "ingredient": "Omeprazole",
                                  "indication": "Heartburn relief",
                                  "text": "Schwindel! Meldet euch: [email] oder [phone]"}
    assert sent["CMT-000002"]["product"] is None
    assert "anna@example.com" not in json.dumps(client.calls[0][0]["messages"])
    assert by_comment(engine)["CMT-000001"]["text_masked"] == "Schwindel! Meldet euch: [email] oder [phone]"


def test_only_new_texts_are_sent(engine, load):
    load("d1", [comment("CMT-1", "Hilft super"), comment("CMT-2", "  Hilft   super "), comment("CMT-3", "Zu teuer")])
    client = FakeClient()
    first = run(engine, provider(client))
    assert len(client.sent) == 2                         # same normalised text in two comments: one item
    assert first["ok"] == 2
    assert run(engine, provider(client)) == {"pending": 0, "rule": 0}
    assert len(client.calls) == 1

    load("d2", [comment("CMT-3", "Zu teuer, aber gut", edited="2026-02-01T00:00:00Z"), comment("CMT-4", "Neu hier")])
    run(engine, provider(client))
    assert [i["text"] for i in client.sent[2:]] == ["Zu teuer, aber gut", "Neu hier"]


def test_empty_and_deleted_are_labelled_without_a_call(engine, load):
    load("d1", [comment("CMT-1", "   <br>"), comment("CMT-2", "[deleted]"), comment("CMT-3", "Gut")])
    client = FakeClient()
    stats = run(engine, provider(client))
    assert [i["id"] for i in client.sent] == ["CMT-000003"]
    assert stats["rule"] == 2
    labels = by_comment(engine)
    for cid in ("CMT-000001", "CMT-000002"):
        assert (labels[cid]["status"], labels[cid]["topic"], labels[cid]["side_effect_flag"]) == ("rule", "other", False)


def test_batches_of_25_in_parallel(engine, load):
    load("d1", [comment(f"CMT-{n}", f"Kommentar Nummer {n}") for n in range(1, 61)])
    client = FakeClient()
    stats = run(engine, provider(client), concurrency=3)
    assert sorted(len(items) for _, items in client.calls) == [10, 25, 25]
    assert stats["batches"] == 3 and stats["ok"] == 60


def test_safety_net_adds_and_is_recorded(engine, load):
    load("d1", [comment("CMT-1", "Wirkt super, nur am nächsten Morgen bin ich total benommen")])
    run(engine, provider(FakeClient()))
    row = by_comment(engine)["CMT-000001"]
    assert (row["llm_topic"], row["llm_flag"]) == ("effect", False)                  # what the model said
    assert (row["topic"], row["side_effect_flag"], row["safety_added"]) == ("side_effect", True, True)
    assert json.loads(row["safety_terms"]) == ["benommen → SOMNOLENCE"]
    assert json.loads(row["reported_effects"]) == ["SOMNOLENCE"]
    assert row["sentiment"] == "positive"


def test_model_flag_is_kept(engine, load):
    load("d1", [comment("CMT-1", "Fühle mich komisch")])
    answer = lambda items: {"results": [label(i["id"], "side_effect", True, "negative", effects=["malaise"])
                                        for i in items]}
    run(engine, provider(FakeClient(answer)))
    row = by_comment(engine)["CMT-000001"]
    assert row["side_effect_flag"] and not row["safety_added"]
    assert json.loads(row["reported_effects"]) == ["MALAISE"]


def test_failed_batch_is_flagged_and_retried_next_run(engine, load):
    load("d1", [comment("CMT-1", "Gut"), comment("CMT-2", "Mir ist übel")])
    broken = FakeClient(lambda items: RuntimeError("server melted"))
    stats = run(engine, provider(broken))
    assert stats["failed"] == 2 and stats["flagged"] == 2
    labels = by_comment(engine)
    for cid in ("CMT-000001", "CMT-000002"):
        row = labels[cid]
        assert (row["status"], row["topic"], row["side_effect_flag"], row["attempts"]) == ("failed", "side_effect", True, 1)
        assert "Classification failed (RuntimeError: server melted)" in row["reason"]
    assert json.loads(labels["CMT-000002"]["reported_effects"]) == ["NAUSEA"]        # net still names the effect

    healthy = FakeClient()
    stats = run(engine, provider(healthy))
    assert len(healthy.sent) == 2 and stats["ok"] == 2
    row = by_comment(engine)["CMT-000001"]
    assert (row["status"], row["side_effect_flag"], row["attempts"], row["error"]) == ("ok", False, 2, None)


def test_invalid_or_missing_items_fail_only_themselves(engine, load):
    load("d1", [comment("CMT-1", "Gut"), comment("CMT-2", "Toll"), comment("CMT-3", "Prima")])
    def answer(items):
        good, bad, _missing = items
        return {"results": [label(good["id"]), label(bad["id"], topic="weather")]}
    stats = run(engine, provider(FakeClient(answer)))
    labels = by_comment(engine)
    assert labels["CMT-000001"]["status"] == "ok"
    assert labels["CMT-000002"]["status"] == "failed" and "invalid result: topic" in labels["CMT-000002"]["error"]
    assert labels["CMT-000003"]["status"] == "failed" and labels["CMT-000003"]["error"] == "missing from the model output"
    assert stats == {"pending": 3, "rule": 0, "batches": 1, "sent": 3, "ok": 1, "failed": 2, "flagged": 2, "safety_added": 0}


def test_refusal_or_truncation_fails_the_batch(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    client = FakeClient()
    client.create = lambda **kw: SimpleNamespace(stop_reason="max_tokens", content=[])
    client.beta = SimpleNamespace(messages=SimpleNamespace(create=client.create))
    run(engine, provider(client))
    assert "stop_reason max_tokens" in by_comment(engine)["CMT-000001"]["error"]


def test_missing_credentials_abort_without_flagging(engine, load):
    load("d1", [comment("CMT-1", "Gut")])
    no_key = FakeClient(lambda items: TypeError("Could not resolve authentication method. Expected one of api_key"))
    with pytest.raises(ConfigError, match="no Anthropic credentials"):
        run(engine, provider(no_key))
    assert rows(engine) == {}


def test_offline_provider_end_to_end_and_replaced_by_llm_later(engine, load):
    load("d1", [comment("CMT-1", "Hab Kopfschmerzen am Morgen danach"), comment("CMT-2", "Viel zu teuer"),
                comment("CMT-3", "Hot singles in your area 👉 www.d4ting-n0w.biz"),
                comment("CMT-4", "Kann man das mit Alkohol nehmen?"), comment("CMT-5", "Hilft mir richtig gut 👍")])
    stats = run(engine, OfflineProvider(prompt="PROMPT"))
    labels = by_comment(engine)
    got = {cid: (r["topic"], r["side_effect_flag"]) for cid, r in labels.items()}
    assert got == {"CMT-000001": ("side_effect", True), "CMT-000002": ("price_availability", False),
                   "CMT-000003": ("spam", False), "CMT-000004": ("usage_question", False),
                   "CMT-000005": ("effect", False)}
    assert {r["status"] for r in labels.values()} == {"offline"} and stats["ok"] == 5
    assert run(engine, OfflineProvider(prompt="PROMPT"))["pending"] == 0            # offline re-run: nothing

    client = FakeClient()
    run(engine, provider(client))                                                     # real LLM replaces them
    assert len(client.sent) == 5
    assert {r["status"] for r in by_comment(engine).values()} == {"ok"}


def test_label_model_rejects_extra_fields_and_bad_values():
    Label.model_validate(label("A"))
    for bad in (dict(label("A"), extra=1), dict(label("A"), sentiment="angry"), dict(label("A"), reason="")):
        with pytest.raises(Exception):
            Label.model_validate(bad)


def test_batch_size_from_env(engine, load, monkeypatch):
    load("d1", [comment(f"CMT-{n}", f"Text {n}") for n in range(1, 8)])
    monkeypatch.setenv("LLM_BATCH_SIZE", "3")
    client = FakeClient()
    stats = run(engine, provider(client))
    assert stats["batches"] == 3 and sorted(len(items) for _, items in client.calls) == [1, 3, 3]


@pytest.mark.parametrize("value", ["0", "abc", "500"])
def test_invalid_batch_size_is_a_config_error(engine, load, monkeypatch, value):
    load("d1", [comment("CMT-1", "Gut")])
    monkeypatch.setenv("LLM_BATCH_SIZE", value)
    with pytest.raises(ConfigError, match="LLM_BATCH_SIZE"):
        run(engine, provider(FakeClient()))
    assert rows(engine) == {}
