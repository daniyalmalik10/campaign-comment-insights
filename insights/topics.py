"""The comment topics: the one place they are defined.

The prompt (its topic table and output rules), both response schemas, the pydantic validation, the
report's topic columns, the evaluation and the tests all read this dict. Adding a topic is one line here;
tests/test_topics.py fails if any of them drifts from it.

Order matters: it is the order in the prompt's table and in the report's columns. side_effect comes first
because it wins over every other topic.
"""
from __future__ import annotations

# name -> what the model should use it for (one table row in the prompt)
TOPICS: dict[str, str] = {
    "side_effect": "Any possible side effect from the list above. **Wins over every other topic.**",
    "spam": "Content unrelated to the product: ads, scams, links, follow-for-follow, crypto, dating.",
    "effect": "Whether and how well the product works (good or bad), without a side effect.",
    "price_availability": "Price, discounts, pack sizes, where to buy, out of stock, other countries.",
    "usage_question": "How, when, how long, with what, or by whom the product may be used.",
    "other": "Everything else: reactions to the ad, tagging friends, emojis only, off-topic remarks.",
}

TOPIC_NAMES: tuple[str, ...] = tuple(TOPICS)


def topic_table() -> str:
    """The prompt's topic table (Markdown)."""
    rows = [f"| `{name}` | {use} |" for name, use in TOPICS.items()]
    return "\n".join(["| Topic | Use it for |", "|---|---|", *rows])


def topic_list() -> str:
    """The topics as an inline list for the prompt: `a`, `b` or `c`."""
    names = [f"`{name}`" for name in TOPICS]
    return ", ".join(names[:-1]) + " or " + names[-1] if len(names) > 1 else names[0]
