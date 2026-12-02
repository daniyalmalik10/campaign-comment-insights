"""Bonus A: compare our labels with data/labelled_sample.csv, a hand-checked sample produced by our
data generator (scripts/generate_sample_data.py), not labels from the client's team.

    python scripts/evaluate.py                 # writes output/evaluation.md

Reads the database (DATABASE_URL, default sqlite:///insights.db); makes no LLM call. Run the pipeline
first. Our label for a sample row is the classification of the sample's own text (same normalisation as
the loader), so a later edit of that comment cannot skew the comparison. "Without the safety net" is the
model's own answer; "with" is the final label after the keyword safety net.
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import select  # noqa: E402
from sqlalchemy.engine import Connection  # noqa: E402

from insights import db  # noqa: E402
from insights.clean import clean_text, text_hash  # noqa: E402
from insights.safety import SENTIMENTS  # noqa: E402
from insights.topics import TOPIC_NAMES  # noqa: E402

SAMPLE = ROOT / "data" / "labelled_sample.csv"
OUT = ROOT / "output" / "evaluation.md"
OWN_TEXT, LATER_VERSION = "own text", "later version"


@dataclass
class Pair:
    comment_id: str
    text: str
    team_topic: str
    team_sentiment: str
    team_flag: bool
    ours: dict | None          # classification row, None if not classified
    source: str | None         # OWN_TEXT | LATER_VERSION | None

    @property
    def flag(self) -> bool:
        return bool(self.ours and self.ours["side_effect_flag"])

    @property
    def model_flag(self) -> bool:
        """The model's own answer, before the safety net (a failed call has no answer)."""
        return bool(self.ours and self.ours["llm_flag"])

    def differs(self) -> list[str]:
        if not self.ours:
            return ["not classified"]
        out = []
        if self.ours["topic"] != self.team_topic:
            out.append("topic")
        if self.ours["sentiment"] != self.team_sentiment:
            out.append("sentiment")
        if self.flag != self.team_flag:
            out.append("flag")
        return out


def read_sample(path: Path = SAMPLE) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def match_labels(conn: Connection, sample: list[dict]) -> list[Pair]:
    cl, c = db.classifications, db.comments
    labels = {r["text_hash"]: dict(r) for r in conn.execute(select(cl)).mappings()}
    current = dict(conn.execute(select(c.c.comment_id, c.c.current_text_hash)).all())
    pairs = []
    for row in sample:
        own = labels.get(text_hash(clean_text(row["comment_text"])[0]))
        later = labels.get(current.get(row["comment_id"].strip()))
        ours, source = (own, OWN_TEXT) if own else (later, LATER_VERSION) if later else (None, None)
        pairs.append(Pair(row["comment_id"].strip(), row["comment_text"], row["topic"].strip(),
                          row["sentiment"].strip(), row["side_effect_flag"].strip().lower() == "true", ours, source))
    return pairs


def _rate(num: int, den: int) -> dict:
    return {"n": num, "of": den, "pct": round(100 * num / den, 1) if den else None}


def metrics(pairs: list[Pair]) -> dict:
    done = [p for p in pairs if p.ours]
    team_pos = [p for p in done if p.team_flag]

    def counts(flag):
        tp = sum(flag(p) and p.team_flag for p in done)
        fp = sum(flag(p) and not p.team_flag for p in done)
        fn = sum(not flag(p) and p.team_flag for p in done)
        tn = sum(not flag(p) and not p.team_flag for p in done)
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "recall": _rate(tp, tp + fn), "precision": _rate(tp, tp + fp)}

    topic = Counter((p.team_topic, p.ours["topic"]) for p in done)
    sentiment = Counter((p.team_sentiment, p.ours["sentiment"]) for p in done)
    return {
        "total": len(pairs), "classified": len(done),
        "later_version": sum(p.source == LATER_VERSION for p in pairs),
        "agreement": {
            "topic": _rate(sum(p.ours["topic"] == p.team_topic for p in done), len(done)),
            "sentiment": _rate(sum(p.ours["sentiment"] == p.team_sentiment for p in done), len(done)),
            "flag": _rate(sum(p.flag == p.team_flag for p in done), len(done)),
        },
        "team_side_effects": len(team_pos),
        "with_net": counts(lambda p: p.flag),
        "without_net": counts(lambda p: p.model_flag),
        "net_caught": [p.comment_id for p in team_pos if p.flag and not p.model_flag],
        "topic_confusion": topic,
        "sentiment_confusion": sentiment,
        "sources": Counter(f"{p.ours['provider']} / {p.ours['model']}" for p in done),
        "prompts": sorted({p.ours["prompt_hash"][:12] for p in done if p.ours["prompt_hash"]}),
        "by_model": _by_model(done),
    }


def _by_model(done: list[Pair]) -> dict:
    """Agreement per labelling model (Gemini, the local Ollama model, ...); failed rows have no model answer."""
    groups: dict[str, list[Pair]] = {}
    for p in done:
        if p.ours["status"] not in ("failed", "rule"):
            groups.setdefault(p.ours["model"] or "?", []).append(p)
    return {model: {"topic": _rate(sum(p.ours["topic"] == p.team_topic for p in ps), len(ps)),
                    "sentiment": _rate(sum(p.ours["sentiment"] == p.team_sentiment for p in ps), len(ps)),
                    "flag": _rate(sum(p.flag == p.team_flag for p in ps), len(ps))}
            for model, ps in sorted(groups.items())}


def _pct(r: dict) -> str:
    return f"{r['n']}/{r['of']} ({r['pct']}%)" if r["pct"] is not None else "n/a"


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _confusion(title: str, labels: tuple, counts: Counter) -> list[str]:
    used = [label for label in labels if any(k[0] == label or k[1] == label for k in counts)]
    lines = [f"### {title}", "", "Rows: sample label. Columns: our label. Diagonal = agreement.", "",
             "| sample \\ ours | " + " | ".join(used) + " |", "|---|" + "---:|" * len(used)]
    for t in used:
        cells = [f"**{counts[(t, o)]}**" if t == o and counts[(t, o)] else str(counts[(t, o)] or "·") for o in used]
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    return lines + [""]


def _why(ours: dict) -> str:
    if ours["status"] == "failed":
        return "failed call (flagged)"
    parts = []
    if ours["llm_flag"]:
        parts.append("offline rules" if ours["status"] == "offline" else "model")
    if ours["safety_added"]:
        parts.append("safety net")
    return " + ".join(parts) or "not flagged"


def render_markdown(pairs: list[Pair], m: dict, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    w, wo = m["with_net"], m["without_net"]
    sources = ", ".join(f"{k} ({n})" for k, n in m["sources"].most_common()) or "none"
    out = [
        "# Evaluation against the labelled sample", "",
        "The sample (`data/labelled_sample.csv`) is a hand-checked sample produced by our data generator, "
        "not labels from the client's team, so this is a sanity check rather than an independent benchmark.", "",
        f"Generated {now:%Y-%m-%d %H:%M} UTC by `scripts/evaluate.py` from the pipeline database. "
        f"{m['classified']} of {m['total']} sample comments classified; labels from: {sources}"
        + (f"; prompt {', '.join(m['prompts'])}" if m["prompts"] else "") + ".",
    ]
    if m["later_version"]:
        out.append(f"{m['later_version']} sample text(s) were not found as such; the label of the comment's "
                   "later version is used for them (marked below).")
    out += [
        "", "## Agreement", "",
        "| | agreement |", "|---|---:|",
        f"| topic | {_pct(m['agreement']['topic'])} |",
        f"| sentiment | {_pct(m['agreement']['sentiment'])} |",
        f"| side_effect_flag | {_pct(m['agreement']['flag'])} |",
    ]
    if len(m["by_model"]) > 1:
        out += ["", "Per labelling model (texts each model classified):", "",
                "| model | topic | sentiment | side_effect_flag |", "|---|---:|---:|---:|"]
        out += [f"| {model} | {_pct(r['topic'])} | {_pct(r['sentiment'])} | {_pct(r['flag'])} |"
                for model, r in m["by_model"].items()]
    out += [
        "", "## Side effects", "",
        f"The sample marks {m['team_side_effects']} comments as side effects. The rule is: never miss one; "
        "a false alarm is acceptable. So recall matters most, precision second.", "",
        "| | recall | precision | TP | FP | FN | TN |", "|---|---:|---:|---:|---:|---:|---:|",
        f"| model alone (without the safety net) | {_pct(wo['recall'])} | {_pct(wo['precision'])} | "
        f"{wo['tp']} | {wo['fp']} | {wo['fn']} | {wo['tn']} |",
        f"| final (with the safety net) | {_pct(w['recall'])} | {_pct(w['precision'])} | "
        f"{w['tp']} | {w['fp']} | {w['fn']} | {w['tn']} |", "",
    ]
    if m["net_caught"]:
        out.append(f"Caught only by the safety net: {', '.join(m['net_caught'])}.")
    else:
        out.append("The safety net added no side effect the model had missed in this sample.")
    out += ["", *_confusion("Topic", TOPIC_NAMES, m["topic_confusion"]),
            *_confusion("Sentiment", SENTIMENTS, m["sentiment_confusion"])]

    diffs = [p for p in pairs if p.differs()]
    out += ["## Disagreements", ""]
    if not diffs:
        out.append("None: every sample comment matches the sample's label.")
    else:
        out += [f"{len(diffs)} of {m['total']} comments differ in at least one field.", "",
                "| comment | text | differs | sample | ours | flagged by | our reason |",
                "|---|---|---|---|---|---|---|"]
        for p in diffs:
            team = f"{p.team_topic} / {p.team_sentiment} / {str(p.team_flag).lower()}"
            if p.ours:
                ours = f"{p.ours['topic']} / {p.ours['sentiment']} / {str(p.flag).lower()}"
                note = " (later version)" if p.source == LATER_VERSION else ""
                out.append(f"| {p.comment_id}{note} | {_cell(p.text)} | {', '.join(p.differs())} | {team} | {ours} | "
                           f"{_why(p.ours)} | {_cell(p.ours['reason'] or '')} |")
            else:
                out.append(f"| {p.comment_id} | {_cell(p.text)} | not classified | {team} | – | – | – |")
    out += ["", "Labels are shown as topic / sentiment / side_effect_flag.", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Compare our labels with data/labelled_sample.csv.")
    ap.add_argument("--sample", type=Path, default=SAMPLE)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    engine = db.get_engine()
    db.init_db(engine)
    with engine.connect() as conn:
        pairs = match_labels(conn, read_sample(args.sample))
    m = metrics(pairs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(pairs, m), encoding="utf-8")
    a = m["agreement"]
    print(f"Wrote {args.out}: {m['classified']}/{m['total']} classified; agreement topic {_pct(a['topic'])}, "
          f"sentiment {_pct(a['sentiment'])}, flag {_pct(a['flag'])}; side-effect recall "
          f"{_pct(m['with_net']['recall'])} (model alone {_pct(m['without_net']['recall'])})")
    if m["classified"] < m["total"]:
        print("note: some sample comments are not classified yet; run the pipeline first", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
