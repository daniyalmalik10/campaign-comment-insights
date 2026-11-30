import csv
from pathlib import Path

import pytest

from insights.safety import apply_safety_net, indication_kind, scan

SLEEP, HEARTBURN, ITCH = "Sleep aid", "Heartburn relief", "Itch & eczema cream"


def terms(text, indication=None):
    return {m.term for m in scan(text, indication)}


@pytest.mark.parametrize("text, term", [
    ("Mir ist schwindelig seit ich das nehme", "DIZZINESS"),
    ("Felt groggy and dizzy all the next day", "DIZZINESS"),
    ("Hab Kopfschmerzen am Morgen danach", "HEADACHE"),
    ("Got a pounding headache every time", "HEADACHE"),
    ("Mir war nach der Einnahme richtig übel", "NAUSEA"),
    ("Seit dem hab ich ständig Durchfall", "DIARRHOEA"),
    ("Hab einen Hautausschlag bekommen", "RASH"),
    ("Meine Oma hat davon Herzrasen bekommen", "PALPITATIONS"),
    ("Kribbeln in den Händen, kann das davon kommen?", "PARAESTHESIA"),
    ("Macht das Haarausfall?", "ALOPECIA"),                       # question naming a symptom
    ("Meine Haut ist an der Stelle ganz dünn geworden", "SKIN ATROPHY"),
    ("Komischer metallischer Geschmack im Mund", "DYSGEUSIA"),
    ("Had really weird nightmares after taking it", "NIGHTMARE"),
    ("Hab aus Versehen 3 Tabletten genommen", "OVERDOSE"),
    ("My toddler got hold of the pack and swallowed one", "ACCIDENTAL EXPOSURE TO PRODUCT BY CHILD"),
    ("Hab es in der Schwangerschaft genommen, ist das schlimm?", "EXPOSURE DURING PREGNANCY"),
    ("Nach dem Absetzen kam das Sodbrennen doppelt so schlimm zurück", "REBOUND EFFECT"),
    ("Got a red rash, worse than before", "CONDITION AGGRAVATED"),
    ("Ich habe Nebenwirkungen bekommen", "ADVERSE EVENT"),
])
def test_lexicon_german_and_english(text, term):
    assert term in terms(text)


@pytest.mark.parametrize("text", [
    "Keine Nebenwirkungen bei mir, alles gut 😊",
    "No side effects so far, really happy with it",
    "Kein Schwindel, keine Übelkeit, top",
    "Ohne Kopfschmerzen aufgewacht",
    "Didn't feel dizzy at all",
    "Viel zu teuer für so ne kleine Packung",
    "Gibt es Rabattcodes? 😅",
    "Darf ich das in der Schwangerschaft nehmen?",     # question without exposure or symptom
    "Too many ads in my feed",
])
def test_no_side_effect(text):
    assert terms(text) == set()


def test_negation_ends_at_except_clause():
    assert terms("Keine Nebenwirkungen, außer dass ich morgens total müde bin", SLEEP) == {"SOMNOLENCE"}
    assert terms("No side effects except a headache") == {"HEADACHE"}


@pytest.mark.parametrize("text, indication, expected", [
    ("Schlafe super ein, werde schnell müde", SLEEP, set()),                       # intended effect
    ("Wirkt super, nur am nächsten Morgen bin ich total benommen", SLEEP, {"SOMNOLENCE"}),
    ("I fell asleep at the wheel the morning after", SLEEP, {"SOMNOLENCE"}),
    ("Schlafe super ein, werde schnell müde", HEARTBURN, {"SOMNOLENCE"}),           # not intended here
    ("Sodbrennen ist nach 30 Minuten weg", HEARTBURN, set()),
    ("Hilft bei mir nur so halb, das Brennen kommt wieder", HEARTBURN, set()),      # not working != side effect
    ("Der Juckreiz war nach zwei Tagen weg!", ITCH, set()),
    ("Juckreiz ist schlimmer als vorher", ITCH, {"PRURITUS", "CONDITION AGGRAVATED"}),
    ("Brennt wie Feuer nach dem Auftragen", ITCH, {"BURNING SENSATION"}),
    ("Ich wache trotzdem um 3 Uhr auf, bringt nix", SLEEP, set()),
])
def test_intended_effect_needs_a_cue(text, indication, expected):
    assert terms(text, indication) == expected


def test_indication_kind():
    assert indication_kind(SLEEP) == "sleep"
    assert indication_kind(HEARTBURN) == "heartburn"
    assert indication_kind(ITCH) == "itch"
    assert indication_kind(None) is None


def test_labelled_sample_flags_all_caught_by_the_net_alone():
    path = Path(__file__).resolve().parent.parent / "data" / "labelled_sample.csv"
    with open(path, encoding="utf-8-sig") as f:
        flagged = [r["comment_text"] for r in csv.DictReader(f) if r["side_effect_flag"] == "true"]
    assert len(flagged) == 9
    assert [t for t in flagged if not scan(t)] == []


def llm(topic="effect", flag=False, effects=(), sentiment="positive", reason="Model reason."):
    return {"topic": topic, "sentiment": sentiment, "side_effect_flag": flag, "reason": reason,
            "reported_effects": list(effects)}


def test_net_adds_a_flag_and_records_it():
    out = apply_safety_net(llm(), "Wirkt super, nur am nächsten Morgen bin ich total benommen", SLEEP)
    assert out.side_effect_flag and out.topic == "side_effect" and out.safety_added and out.safety_flag
    assert out.reported_effects == ["SOMNOLENCE"]
    assert out.sentiment == "positive"                      # sentiment stays the model's
    assert out.reason.startswith("Safety net: mentions 'benommen' (SOMNOLENCE).")
    assert out.reason.endswith("Model: Model reason.")
    assert out.safety_terms == ["benommen → SOMNOLENCE"]


def test_net_never_removes_a_flag():
    out = apply_safety_net(llm("side_effect", True, ["FATIGUE"], "negative"), "Fühle mich irgendwie komisch", SLEEP)
    assert out.side_effect_flag and out.topic == "side_effect" and not out.safety_added
    assert out.reported_effects == ["FATIGUE"] and out.reason == "Model reason."


def test_nothing_found_keeps_the_model_label():
    out = apply_safety_net(llm("price_availability", sentiment="negative"), "Viel zu teuer", HEARTBURN)
    assert (out.topic, out.side_effect_flag, out.reported_effects, out.safety_added) == \
        ("price_availability", False, [], False)
    assert out.reason == "Model reason."


def test_flag_forces_topic_and_topic_forces_flag():
    flag_only = apply_safety_net(llm("effect", True), "x")
    assert flag_only.topic == "side_effect" and "Topic changed from effect" in flag_only.reason
    topic_only = apply_safety_net(llm("side_effect", False), "x")
    assert topic_only.side_effect_flag and "so flagged" in topic_only.reason
    assert not topic_only.safety_added


def test_effects_are_merged_upper_case_without_duplicates():
    out = apply_safety_net(llm("side_effect", True, ["Dizziness", "dizziness "]), "Mir ist schwindelig und übel")
    assert out.reported_effects == ["DIZZINESS", "NAUSEA"]
