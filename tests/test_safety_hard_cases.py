"""Hard cases for the side-effect rule: negations with exceptions, hearsay, slang and typos, and the
intended effect against an unwanted one. Each positive must be flagged by the safety net alone, with the
model answering "no side effect" (the worst case). Add every miss found in real data to the CSV."""
import csv
import json
from pathlib import Path

import pytest
from sqlalchemy import select, update

from insights import db
from insights.classify import rescan, run
from insights.safety import apply_safety_net, scan
from test_classify import FakeClient, by_comment, comment, provider

CASES = list(csv.DictReader(open(Path(__file__).parent / "data" / "safety_hard_cases.csv", encoding="utf-8")))
NO_SIDE_EFFECT = {"topic": "other", "sentiment": "neutral", "side_effect_flag": False,
                  "reason": "No side effect.", "reported_effects": []}


def test_the_set_has_positives_and_negatives():
    assert sum(c["expect_flag"] == "1" for c in CASES) >= 25 and sum(c["expect_flag"] == "0" for c in CASES) >= 5


@pytest.mark.parametrize("case", [c for c in CASES if c["expect_flag"] == "1"], ids=lambda c: c["why"])
def test_the_safety_net_flags_it_even_when_the_model_does_not(case):
    final = apply_safety_net(dict(NO_SIDE_EFFECT), case["text"], case["indication"])
    assert final.side_effect_flag and final.topic == "side_effect" and final.safety_added, case["text"]


@pytest.mark.parametrize("case", [c for c in CASES if c["expect_flag"] == "0"], ids=lambda c: c["why"])
def test_no_false_alarm_on_clear_cases(case):
    assert scan(case["text"], case["indication"]) == [], case["text"]


def test_rescan_flags_labels_made_before_a_lexicon_change(engine, load):
    load("d1", [comment("CMT-1", "mir is voll schwindlig seit gestern"), comment("CMT-2", "Hilft super")])
    run(engine, provider(FakeClient()))                     # the fake model flags nothing
    cl = db.classifications
    with engine.begin() as conn:                             # as if labelled with the old lexicon
        conn.execute(update(cl).values(side_effect_flag=False, topic="effect", safety_flag=False,
                                       safety_terms="[]", safety_added=False, reason="Model says so."))

    assert rescan(engine) == 1
    rows = by_comment(engine)
    dizzy, fine = rows["CMT-000001"], rows["CMT-000002"]
    assert dizzy["side_effect_flag"] and dizzy["topic"] == "side_effect" and dizzy["safety_added"]
    assert "DIZZINESS" in json.loads(dizzy["reported_effects"]) and dizzy["reason"].startswith("Safety net")
    assert not fine["side_effect_flag"] and fine["topic"] == "effect"
    assert rescan(engine) == 0                               # idempotent


def test_rescan_never_touches_flagged_or_failed_labels(engine, load):
    load("d1", [comment("CMT-1", "Mir ist übel")])
    run(engine, provider(FakeClient(lambda items: RuntimeError("down"))))   # failed + flagged
    with engine.connect() as conn:
        before = [dict(r) for r in conn.execute(select(db.classifications)).mappings()]
    assert rescan(engine) == 0
    with engine.connect() as conn:
        assert [dict(r) for r in conn.execute(select(db.classifications)).mappings()] == before
