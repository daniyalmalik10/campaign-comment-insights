"""Compare two models on texts model A already labelled: no new requests for A, nothing written to the DB.

    python scripts/compare_models.py                       # Gemini labels vs the local Ollama model, 60 texts
    python scripts/compare_models.py --a ollama --b gemini --n 40

The sample is stratified: half of it are texts A's model flagged as a possible side effect (that is what
matters), the other half texts it did not flag. Each text goes to provider B exactly as A saw it (masked
text, product, ingredient, indication). The report (output/model_comparison.md) gives agreement on topic,
sentiment and the side-effect flag of the models alone and after the keyword safety net (re-run on both
answers, so both use today's net), and lists every text flagged by A only and by B only, with B's reason.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from sqlalchemy import func, inspect, select  # noqa: E402
from sqlalchemy.engine import Connection  # noqa: E402

from insights import classify, db  # noqa: E402
from insights.classify import ConfigError, Item, Label  # noqa: E402
from insights.safety import apply_safety_net  # noqa: E402

OUT = ROOT / "output" / "model_comparison.md"


@dataclass
class Case:
    item: Item
    a: Label                    # A's own model answer, from the database
    a_model: str
    b: Label | None = None      # B's answer, or None when B failed for this text
    b_error: str | None = None

    @property
    def a_final(self) -> bool:
        return apply_safety_net(self.a.model_dump(), self.item.text, self.item.indication).side_effect_flag

    @property
    def b_final(self) -> bool:
        return apply_safety_net(self.b.model_dump(), self.item.text, self.item.indication).side_effect_flag


# ---------------------------------------------------------------- candidates and sample

def candidates(conn: Connection, a_prefix: str) -> list[Case]:
    """Texts whose ok label is A's own model answer (not a copy or a rule), with one comment's context."""
    cl, c, p, cp, pr = db.classifications, db.comments, db.posts, db.campaigns, db.products
    first = (select(c.c.current_text_hash.label("h"), func.min(c.c.comment_id).label("comment_id"))
             .group_by(c.c.current_text_hash).subquery())
    stmt = (select(cl, first.c.comment_id, pr.c.product_name, pr.c.active_ingredient, pr.c.indication)
            .join(first, first.c.h == cl.c.text_hash)
            .join(c, c.c.comment_id == first.c.comment_id)
            .outerjoin(p, p.c.post_id == c.c.post_id)
            .outerjoin(cp, cp.c.campaign_id == p.c.campaign_id)
            .outerjoin(pr, pr.c.product_id == cp.c.product_id)
            .where(cl.c.status == "ok", cl.c.llm_topic.is_not(None),
                   cl.c.model.startswith(a_prefix, autoescape=True))
            .order_by(cl.c.text_hash))
    if "label_source" in {col["name"] for col in inspect(conn).get_columns("classifications")}:
        stmt = stmt.where(cl.c.label_source == "llm")
    out = []
    for r in conn.execute(stmt).mappings():
        try:
            a = Label(id=r["comment_id"], topic=r["llm_topic"], sentiment=r["llm_sentiment"],
                      side_effect_flag=bool(r["llm_flag"]), reason=r["llm_reason"] or "-",
                      reported_effects=json.loads(r["llm_effects"] or "[]"))
        except ValueError:
            continue
        item = Item(r["text_hash"], r["comment_id"], r["text_masked"] or "", r["product_name"],
                    r["active_ingredient"], r["indication"])
        out.append(Case(item, a, r["model"]))
    return out


def sample(cases: list[Case], n: int, seed: int) -> list[Case]:
    """n texts, half of them flagged by A's model; a short side is filled up from the other."""
    rng = random.Random(seed)
    flagged = [c for c in cases if c.a.side_effect_flag]
    other = [c for c in cases if not c.a.side_effect_flag]
    rng.shuffle(flagged)
    rng.shuffle(other)
    k = min(len(flagged), n // 2)
    k = max(k, n - len(other))                    # not enough unflagged texts: take more flagged ones
    chosen = flagged[:k] + other[:n - k]
    return sorted(chosen, key=lambda c: c.item.comment_id)


# ---------------------------------------------------------------- provider B

def ask_b(provider, cases: list[Case]) -> float:
    """Send the cases to B in its batch size; returns seconds per text. Failures stay per text."""
    size = getattr(provider, "batch_size", None) or classify.BATCH_SIZE
    started = time.monotonic()
    for i in range(0, len(cases), size):
        chunk = cases[i:i + size]
        try:
            labels = classify._validate([c.item for c in chunk], provider.classify([c.item for c in chunk]))
        except ConfigError:
            raise
        except Exception as e:  # noqa: BLE001 - a failed batch is reported, not counted as disagreement
            for c in chunk:
                c.b_error = f"{type(e).__name__}: {e}"
            continue
        for c in chunk:
            res = labels[c.item.comment_id]
            if isinstance(res, Label):
                c.b = res
            else:
                c.b_error = res
    return (time.monotonic() - started) / len(cases) if cases else 0.0


# ---------------------------------------------------------------- metrics and report

def _rate(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.0f}%)" if den else "n/a"


def _cell(text: str, limit: int = 200) -> str:
    t = " ".join(str(text).split())
    t = t if len(t) <= limit else t[:limit - 1] + "…"
    return t.replace("|", "\\|")


CHECKS = {
    "Topic": lambda c: c.a.topic == c.b.topic,
    "Sentiment": lambda c: c.a.sentiment == c.b.sentiment,
    "Side-effect flag, models alone": lambda c: c.a.side_effect_flag == c.b.side_effect_flag,
    "Side-effect flag after the safety net": lambda c: c.a_final == c.b_final,
}


def metrics(cases: list[Case]) -> dict:
    done = [c for c in cases if c.b is not None]
    groups = {"all": done, "flagged": [c for c in done if c.a.side_effect_flag],
              "not_flagged": [c for c in done if not c.a.side_effect_flag]}
    agreement = {name: {g: (sum(check(c) for c in cs), len(cs)) for g, cs in groups.items()}
                 for name, check in CHECKS.items()}
    alone = Counter((c.a.side_effect_flag, c.b.side_effect_flag) for c in done)
    final = Counter((c.a_final, c.b_final) for c in done)
    return {"done": done, "agreement": agreement, "alone": alone, "final": final,
            "a_only": [c for c in done if c.a.side_effect_flag and not c.b.side_effect_flag],
            "b_only": [c for c in done if c.b.side_effect_flag and not c.a.side_effect_flag],
            "failed": [c for c in cases if c.b is None]}


def _flag_rows(cs: list[Case]) -> list[str]:
    if not cs:
        return ["None.", ""]
    lines = ["| Comment | Text | B topic | B reason | Caught by safety net |", "|---|---|---|---|---|"]
    for c in cs:
        caught = "yes" if c.b_final else "**no**"
        lines.append(f"| {c.item.comment_id} | {_cell(c.item.text)} | {c.b.topic} | {_cell(c.b.reason)} | {caught} |")
    return lines + [""]


def render_markdown(cases: list[Case], m: dict, a_prefix: str, b_model: str, n: int, seed: int,
                    per_text: float, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    a_models = ", ".join(sorted({c.a_model for c in cases})) or a_prefix
    n_flagged = sum(c.a.side_effect_flag for c in cases)
    out = [
        "# Model comparison",
        "",
        f"Generated {now:%Y-%m-%d %H:%M} UTC by `python scripts/compare_models.py --a {a_prefix} --n {n} "
        f"--seed {seed}`.",
        "",
        f"- **Model A:** {a_models} (labels already in the database, no new request)",
        f"- **Model B:** {b_model} ({per_text:.1f} s per text)",
        f"- **Sample:** {len(cases)} texts: {n_flagged} flagged by A's model, {len(cases) - n_flagged} not flagged. "
        f"B answered {len(m['done'])}, failed on {len(m['failed'])}.",
        "",
        "> The sample is stratified: half of it are texts A flagged, because a missed side effect is what "
        "matters. The rates describe this sample, not the whole data set.",
        "",
        "## Agreement",
        "",
        "| | All | Texts A flagged | Texts A did not flag |",
        "|---|---|---|---|",
    ]
    for name, g in m["agreement"].items():
        out.append(f"| {name} | {_rate(*g['all'])} | {_rate(*g['flagged'])} | {_rate(*g['not_flagged'])} |")
    out += ["", "## Side-effect flags", "",
            "| | Both flagged | A only | B only | Neither |", "|---|---|---|---|---|"]
    for title, cnt in (("Models alone", m["alone"]), ("After the safety net", m["final"])):
        out.append(f"| {title} | {cnt[(True, True)]} | {cnt[(True, False)]} | {cnt[(False, True)]} | "
                   f"{cnt[(False, False)]} |")
    out += ["", f"## Flagged by A only ({len(m['a_only'])})", "",
            "A's model flagged these, B's did not. \"Caught by safety net\": the keyword net still flags "
            "B's label, so the comment reaches human review anyway.", ""]
    out += _flag_rows(m["a_only"])
    out += [f"## Flagged by B only ({len(m['b_only'])})", "", "B's model flagged these, A's did not.", ""]
    out += _flag_rows(m["b_only"])
    if m["failed"]:
        out += [f"## B failed ({len(m['failed'])})", "", "| Comment | Text | Error |", "|---|---|---|"]
        out += [f"| {c.item.comment_id} | {_cell(c.item.text)} | {_cell(c.b_error or '', 150)} |" for c in m["failed"]]
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None, provider=None) -> int:
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description="Compare model B with labels model A already made (read-only).")
    ap.add_argument("--a", default="gemini", help="model name prefix of the stored labels (default: gemini)")
    ap.add_argument("--b", default="ollama", choices=[p for p in classify.PROVIDERS if p != "auto"],
                    help="provider to ask (default: ollama)")
    ap.add_argument("--n", type=int, default=60, help="texts to compare (default: 60)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.n < 1:
        ap.error("--n must be at least 1")

    engine = db.get_engine()                      # no init_db: this script never writes to the database
    with engine.connect() as conn:
        pool = candidates(conn, args.a)
    if not pool:
        print(f"error: no labels from a model starting with {args.a!r} in the database", file=sys.stderr)
        return 1
    try:
        provider = provider or classify.make_provider(args.b)
    except ConfigError as e:
        print(f"error: provider {args.b} is not available: {e}", file=sys.stderr)
        return 2
    b_model = classify._label_model(provider) or provider.name
    if b_model.startswith(args.a):
        print(f"error: model B ({b_model}) also starts with {args.a!r}; nothing to compare", file=sys.stderr)
        return 2

    cases = sample(pool, args.n, args.seed)
    print(f"Sending {len(cases)} texts to {b_model} ...")
    try:
        per_text = ask_b(provider, cases)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    m = metrics(cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(cases, m, args.a, b_model, args.n, args.seed, per_text), encoding="utf-8")
    ag = m["agreement"]
    print(f"Wrote {args.out}: topic {_rate(*ag['Topic']['all'])}, sentiment {_rate(*ag['Sentiment']['all'])}, "
          f"flag {_rate(*ag['Side-effect flag, models alone']['all'])} "
          f"(after the safety net {_rate(*ag['Side-effect flag after the safety net']['all'])}); "
          f"flagged by A only: {len(m['a_only'])}, by B only: {len(m['b_only'])}, B failed: {len(m['failed'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
