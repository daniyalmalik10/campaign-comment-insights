"""Cut the number of texts sent to a model, without weakening the side-effect rule.

- label_key(text): a key under which texts count as near-duplicates. Only case, punctuation and spacing
  are ignored; every word and every emoji is kept, so texts that differ in a word or an emoji never merge.
- rule_label(text, indication): a label for comments that need no model (emoji only, only @-mentions, a
  short list of pleasantries). Conservative on purpose: no rule fires on a "?", a digit, an unknown emoji,
  or anything the side-effect lexicon (safety.scan) finds. Rules never set the side-effect flag.
"""
from __future__ import annotations

import re
import unicodedata

from insights.safety import scan

# Emoji whose meaning is clear and has nothing to do with health. Anything else (🤢 🤮 🤒 😷 🥴 😴 💊 😅 …)
# goes to the model.
POSITIVE_EMOJI = frozenset("❤😍👍🙏😊🥰👏💪✨🔥😀😃😄😁🙂🤩💯🎉🙌💕💖💗💚💙💜🧡🤗😘🌸🌞⭐🌟👌😎")
NEGATIVE_EMOJI = frozenset("👎😡😠💔🙄😤🤬😒")
_MODIFIERS = frozenset("️︎‍") | {chr(c) for c in range(0x1F3FB, 0x1F400)}  # VS, ZWJ, skin tones

# Whole comments (after label_key, emoji removed) that need no model. "super", "toll", "gut" are NOT
# here: on a product post they can be about the effect.
PLEASANTRIES = {
    "danke": "positive", "danke schön": "positive", "dankeschön": "positive", "vielen dank": "positive",
    "danke für die tipps": "positive", "danke für die info": "positive", "danke für die infos": "positive",
    "thanks": "positive", "thank you": "positive", "thx": "positive", "thanks for the tips": "positive",
    "schöne bilder": "positive", "schönes bild": "positive", "tolles bild": "positive",
    "tolle bilder": "positive", "nice pic": "positive", "nice pics": "positive",
    "erster": "neutral", "first": "neutral",
}
LEADING_FILLERS = ("ehrlich gesagt", "ok so", "update", "also", "hmm", "ok")
TRAILING_FILLERS = ("lg", "xd", "lol")

_MENTION = re.compile(r"@[\w.]+")
_SPACES = re.compile(r"\s+")


def label_key(text: str | None) -> str:
    """NFKC, casefold, no punctuation (Unicode P*), single spaces. Words, digits and emoji stay."""
    t = unicodedata.normalize("NFKC", text or "").casefold()
    t = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in t if ch not in "️︎")
    return _SPACES.sub(" ", t).strip()


def _is_emoji_char(ch: str) -> bool:
    return ch in _MODIFIERS or unicodedata.category(ch) in ("So", "Sk")


def _emoji(text: str) -> list[str]:
    """The emoji in a text (modifiers dropped)."""
    return [ch for ch in text if _is_emoji_char(ch) and ch not in _MODIFIERS]


def _strip_words(key: str, leading: tuple[str, ...], trailing: tuple[str, ...]) -> str:
    changed = True
    while changed:
        changed = False
        for w in leading:
            if key.startswith(w + " "):
                key, changed = key[len(w) + 1:], True
        for w in trailing:
            if key.endswith(" " + w):
                key, changed = key[:-len(w) - 1], True
    return key


def rule_label(text: str | None, indication: str | None = None) -> dict | None:
    """A label for a comment that needs no model, or None (then the model decides)."""
    t = unicodedata.normalize("NFKC", text or "")
    if not t.strip() or "?" in t or any(ch.isdigit() for ch in t) or scan(t, indication):
        return None
    emoji = _emoji(t)
    if any(e not in POSITIVE_EMOJI and e not in NEGATIVE_EMOJI for e in emoji):
        return None                                        # unknown or health-like emoji: ask the model
    pos = sum(e in POSITIVE_EMOJI for e in emoji)
    neg = len(emoji) - pos
    no_mentions = _MENTION.sub(" ", t)
    words = label_key("".join(ch for ch in no_mentions if not _is_emoji_char(ch)))

    if not words and emoji:
        sentiment = "positive" if pos > neg else "negative" if neg > pos else "neutral"
        return _label(sentiment, "emoji only")
    if not words and _MENTION.search(t):
        return _label("neutral", "only @-mentions")
    phrase = _strip_words(words, LEADING_FILLERS, TRAILING_FILLERS)
    if phrase in PLEASANTRIES and not neg:
        sentiment = PLEASANTRIES[phrase] if not pos else "positive"
        return _label(sentiment, f'pleasantry "{phrase}"')
    return None


def _label(sentiment: str, why: str) -> dict:
    return {"topic": "other", "sentiment": sentiment, "side_effect_flag": False,
            "reason": f"Rule ({why}); no model needed.", "reported_effects": []}
