"""insights/topics.py is the one source of truth for the topics: these tests fail if the prompt, a response
schema, the validation, the report or the evaluation drifts from it, or if a second topic list appears."""
import re
from collections import Counter
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from conftest import load_script
from insights import report, topics
from insights.classify import GEMINI_SCHEMA, OUTPUT_SCHEMA, Label, OfflineProvider, load_prompt, run
from insights.topics import TOPIC_NAMES
from test_classify import comment, label

ROOT = Path(__file__).resolve().parent.parent


def test_names_are_the_dict_keys_and_side_effect_comes_first():
    assert TOPIC_NAMES == tuple(topics.TOPICS) and TOPIC_NAMES[0] == "side_effect"
    assert len(set(TOPIC_NAMES)) == len(TOPIC_NAMES) and all(re.fullmatch(r"[a-z_]+", t) for t in TOPIC_NAMES)


def test_validation_and_both_schemas_use_the_topics():
    assert get_args(Label.model_fields["topic"].annotation) == TOPIC_NAMES
    item = OUTPUT_SCHEMA["properties"]["results"]["items"]["properties"]
    gemini = GEMINI_SCHEMA["properties"]["results"]["items"]["properties"]
    assert item["topic"]["enum"] == gemini["topic"]["enum"] == list(TOPIC_NAMES)


def test_validation_rejects_a_topic_not_in_the_list():
    for t in TOPIC_NAMES:
        Label.model_validate(label("A", topic=t, flag=t == "side_effect"))
    with pytest.raises(ValidationError):
        Label.model_validate(label("A", topic="weather"))


def test_prompt_table_and_output_rule_list_exactly_the_topics():
    prompt = load_prompt()
    assert "{{" not in prompt
    rows = re.findall(r"^\| `([a-z_]+)` \| (.+) \|$", prompt, re.M)
    assert [name for name, _ in rows] == list(TOPIC_NAMES)
    assert [use for _, use in rows] == list(topics.TOPICS.values())
    (rule,) = [line for line in prompt.splitlines() if line.startswith("- `topic`:")]
    assert re.findall(r"`([a-z_]+)`", rule)[1:] == list(TOPIC_NAMES)


def test_report_has_a_column_per_topic(engine, load):
    load("d1", [comment("CMT-000001", "Viel zu teuer"), comment("CMT-000002", "Mir ist schwindelig")])
    run(engine, OfflineProvider(prompt="PROMPT"))
    with engine.connect() as conn:
        ctx = report.build_context(conn)
    assert ctx["topics"] == TOPIC_NAMES
    assert all(len(p["counts"]) == len(TOPIC_NAMES) for p in ctx["topics_per_product"])
    html = report.render(ctx)
    for t in TOPIC_NAMES:
        assert f'<th class="num">{t.replace("_", " ")}</th>' in html


def test_evaluation_uses_the_topics():
    evaluate = load_script("evaluate")
    assert evaluate.TOPIC_NAMES is TOPIC_NAMES
    table = evaluate._confusion("Topic", TOPIC_NAMES, Counter({(t, t): 1 for t in TOPIC_NAMES}))
    assert table[4] == "| sample \\ ours | " + " | ".join(TOPIC_NAMES) + " |"


# Files that must read the topics from insights/topics.py instead of listing them. The data generator is a
# dev tool with its own fixed test data, so it is left out.
SCANNED = [*ROOT.glob("insights/**/*.py"), *ROOT.glob("insights/templates/*"), ROOT / "main.py",
           ROOT / "scripts" / "evaluate.py", *ROOT.glob("prompts/*.md"), *ROOT.glob("tests/*.py")]


@pytest.mark.parametrize("path", [p for p in SCANNED if p.name not in ("topics.py", "test_topics.py")],
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_no_second_topic_list(path):
    names = "|".join(sorted(TOPIC_NAMES, key=len, reverse=True))
    quoted = re.compile(rf"""["'`]({names})["'`]""")
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        found = set(quoted.findall(line))
        assert len(found) < 3, f"{path.name}:{n} lists topics {sorted(found)}; read insights/topics.py instead"
