import csv
import json
import re
from pathlib import Path

from insights.classify import load_prompt, quote_matches
from insights.topics import TOPIC_NAMES

ROOT = Path(__file__).resolve().parent.parent
PROMPT = load_prompt()                       # the file with the topics filled in from insights/topics.py
TOPICS = set(TOPIC_NAMES)
SENTIMENTS = {"positive", "neutral", "negative"}
FIELDS = {"id", "quote", "topic", "sentiment", "side_effect_flag", "reason", "reported_effects"}


def json_blocks():
    return [json.loads(b) for b in re.findall(r"```json\n(.*?)```", PROMPT, re.S)]


def test_states_the_side_effect_rule_first():
    rule = PROMPT.index("never miss a possible side effect")
    assert rule < PROMPT.index("## Topics")
    assert "When you are unsure, flag it" in PROMPT


def test_mentions_every_topic_sentiment_and_field():
    for word in TOPICS | SENTIMENTS | FIELDS:
        assert f"`{word}`" in PROMPT, word


def test_examples_are_valid_outputs():
    blocks = json_blocks()
    inputs = [b for b in blocks if isinstance(b, list)]
    outputs = [b for b in blocks if isinstance(b, dict)]
    assert len(inputs) == len(outputs) == 5
    texts = " ".join(c["text"] for b in inputs for c in b)
    assert re.search(r"\b(und|ist|nach|aber)\b", texts) and re.search(r"\b(the|and|of)\b", texts)  # German and English
    for given, out in zip(inputs, outputs, strict=True):
        assert all(set(c) == {"id", "product", "ingredient", "indication", "text"} for c in given)
        assert [c["id"] for c in given] == [r["id"] for r in out["results"]]
        texts = {c["id"]: c["text"] for c in given}
        for r in out["results"]:
            assert set(r) == FIELDS
            assert quote_matches(r["quote"], texts[r["id"]]) and r["quote"] in texts[r["id"]]   # copied exactly
            assert r["topic"] in TOPICS and r["sentiment"] in SENTIMENTS
            assert isinstance(r["side_effect_flag"], bool)
            assert r["side_effect_flag"] == (r["topic"] == "side_effect")
            assert all(e == e.upper() for e in r["reported_effects"])
            assert r["side_effect_flag"] or r["reported_effects"] == []
            assert len(r["reason"].split()) <= 25


def test_examples_cover_flagged_and_unflagged():
    flags = [r["side_effect_flag"] for b in json_blocks() if isinstance(b, dict) for r in b["results"]]
    assert True in flags and False in flags


def test_labelled_sample_is_not_used_as_examples():
    with open(ROOT / "data" / "labelled_sample.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if len(row["comment_text"]) >= 15:          # skip trivial texts such as an emoji
                assert row["comment_text"] not in PROMPT, row["comment_id"]
