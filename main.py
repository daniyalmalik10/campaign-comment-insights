"""Process one delivery folder:  python main.py data/delivery_1
Finish pending classification:   python main.py --classify-only
Upgrade local labels later:      python main.py --classify-only --relabel-model ollama
Label them again, same model:    python main.py --classify-only --llm ollama --redo-model ollama
Re-create the outputs only:      python main.py --report-only

Writes output/classified_comments.csv and output/report.html after every run.
The database is taken from DATABASE_URL (default: sqlite:///insights.db).
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import update

from insights import classify, db, openfda, report
from insights.load import load_delivery


class RunLog:
    """One run's numbers, written to the runs table: once before the report (so the report lists this
    run too) and again at the end with the final exit code and outputs."""

    def __init__(self, argv: list[str]):
        self.started = datetime.now(timezone.utc)
        self.command = " ".join(["main.py", *map(shlex.quote, argv)])
        self.delivery_id: int | None = None
        self.model: str | None = None
        self.stats: dict = {}
        self.run_id: int | None = None

    def save(self, engine, code: int) -> None:
        try:
            row = {"finished_at": datetime.now(timezone.utc), "command": self.command,
                   "delivery_id": self.delivery_id, "model": self.model, "exit_code": code,
                   "stats": json.dumps(self.stats, default=str)}
            with engine.begin() as conn:
                if self.run_id is None:
                    self.run_id = conn.execute(db.runs.insert().values(started_at=self.started, **row)
                                               ).inserted_primary_key[0]
                else:
                    conn.execute(update(db.runs).where(db.runs.c.run_id == self.run_id).values(**row))
        except Exception as e:  # noqa: BLE001 - the run history must never hide the run's own result or error
            print(f"run history not saved: {type(e).__name__}: {e}", file=sys.stderr)


def print_summary(folder: str, stats: dict) -> None:
    print(f"Loaded {folder} (delivery {stats['delivery_id']})")
    print(f"  rows read: {', '.join(f'{k} {n}' for k, n in stats['rows_read'].items())}")
    print(f"  {'':10} {'inserted':>9} {'updated':>9} {'unchanged':>10} {'skipped':>8}")
    for table in ("products", "campaigns", "posts"):
        if table in stats:
            s = stats[table]
            print(f"  {table:10} {s.get('inserted', 0):>9} {s.get('updated', 0):>9} "
                  f"{s.get('unchanged', 0):>10} {s.get('skipped', 0):>8}")
    c = stats["comments"]
    print(f"  {'comments':10} {c.get('inserted', 0):>9} {'':>9} {c.get('unchanged', 0):>10}")
    print(f"    text changed: {c.get('text_changed', 0)}, stale (older export, ignored): {c.get('stale', 0)}, "
          f"empty text ignored: {c.get('empty_text', 0)}")
    print(f"  orphans: {c.get('orphan', 0)} in this delivery, {c.get('relinked', 0)} re-linked, "
          f"{stats['orphans_open']} still without post")
    print(f"  data quality issues: {stats['issues_found']} found, {stats['issues_new']} new in the log")
    for code, n in stats["issue_codes"].items():
        print(f"    {code:28} {n}")


def print_openfda(results: list[dict]) -> None:
    print("openFDA reactions per active ingredient (refreshed at most weekly)")
    width = max((len(r["ingredient"]) for r in results), default=10)
    for r in results:
        as_of = f"data as of {r['last_updated']}" if r.get("last_updated") else "no data date"
        terms = f"{r.get('terms') or 0} terms"
        if r.get("use_terms"):
            terms += f" ({r['use_terms']} use terms)"
        outcome, error = r["outcome"], r.get("error")
        if outcome == "fresh":
            detail = f"fresh, not fetched (last fetch {r['fetched_at']:%Y-%m-%d}); {terms}, {as_of}"
        elif outcome == "api":
            detail = f"from API: {terms}, {as_of}"
        elif outcome == "not_found":
            detail = "no reports in openFDA for this name"
        elif outcome == "kept":
            detail = f"API unreachable ({error}); kept earlier API data: {terms}, {as_of}"
        elif outcome == "snapshot":
            detail = f"API unreachable ({error}); loaded saved snapshot: {terms}, {as_of}"
        else:
            detail = f"API unreachable ({error}); not in snapshot, no data"
        print(f"  {r['ingredient']:{width}}  {detail}")


def print_classification(provider, stats: dict, relabel: str | None = None, redo: bool = False) -> None:
    model = f" ({provider.model})" if getattr(provider, "model", None) else ""
    print(f"Classification with {provider.name}{model}")
    for note in getattr(provider, "notes", []):
        print(f"  note: {note}")
    if not stats.get("pending") and not stats.get("rule"):
        print("  nothing new: every text is already classified, no LLM call made")
        return
    print(f"  texts sent: {stats.get('sent', 0)} in {stats.get('batches', 0)} batches; "
          f"empty/deleted labelled by rule: {stats.get('rule', 0)}")
    print(f"  ok: {stats.get('ok', 0)}, failed (flagged, retried next run): {stats.get('failed', 0)}")
    if relabel:
        print(f"  relabel: {stats.get('relabel', 0)} texts with a label from {relabel}*, "
              f"{stats.get('relabelled', 0)} {'labelled again' if redo else 'upgraded'}, "
              f"{stats.get('relabel_kept', 0)} kept their label")
    saved = stats.get("rules", 0) + stats.get("dedup", 0) + stats.get("dedup_earlier", 0)
    if saved:
        print(f"  without a model call: {stats.get('rules', 0)} by rules, "
              f"{stats.get('dedup', 0) + stats.get('dedup_earlier', 0)} near-duplicates "
              f"({stats.get('dedup_earlier', 0)} of them from earlier labels), {stats.get('rule', 0)} empty; "
              f"texts sent: {stats.get('sent', 0)}; requests saved: {stats.get('requests_saved', 0)}")
    if stats.get("by_model"):
        print("  labelled by: " + ", ".join(f"{m} ({n} text{'s' if n != 1 else ''})"
                                            for m, n in sorted(stats["by_model"].items())))
    for key, n in sorted(stats.items()):
        if key.startswith("fallback_from_"):
            print(f"  {key.removeprefix('fallback_from_')} could not do {n} texts; the next model took them over")
        elif key.startswith("skipped_"):
            print(f"  {key.removeprefix('skipped_')} paused or out of quota: {n} texts went straight to the next model")
    mismatches = {k.removeprefix("quote_mismatch_"): n for k, n in sorted(stats.items())
                  if k.startswith("quote_mismatch_")}
    if mismatches:
        for name, n in mismatches.items():
            batches = stats.get(f"quote_batches_{name}", 0)
            print(f"  quote check: {name} put {n} answer{'s' if n != 1 else ''} under the wrong comment in "
                  f"{batches} batch{'es' if batches != 1 else ''}; discarded and sent again (next model, one "
                  f"text per request, or flagged for review)")
    elif stats.get("sent"):
        print("  quote check: every answer matched its comment")
    if stats.get("quota_stopped"):
        print(f"  daily quota used up: stopped calling; {stats['quota_stopped']} texts not sent "
              f"(flagged for review, retried on the next run)")
    if stats.get("not_sent"):
        print(f"  Gemini paused after repeated errors: {stats['not_sent']} texts not sent "
              f"(flagged for review, retried on the next run)")
    print(f"  flagged as possible side effect: {stats.get('flagged', 0)} "
          f"(added by the safety net: {stats.get('safety_added', 0)})")


def print_outputs(out: dict) -> None:
    print(f"Wrote {out['csv']} ({out['rows']} comments) and {out['html']}")
    print(f"  flagged as possible side effect: {out['flagged']}; needs human review: {out['review']}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv()  # .env next to main.py / in the working directory; real env vars win
    ap = argparse.ArgumentParser(description="Load one delivery folder into the database and analyse it.")
    ap.add_argument("folder", nargs="?", help="delivery folder with products/campaigns/posts/comments CSV files")
    ap.add_argument("--llm", choices=list(classify.PROVIDERS), default=None,
                    help="classification provider (default: LLM_PROVIDER or auto). auto = Gemini, and a "
                         "local Ollama model for whatever Gemini cannot do; offline = keyword rules, no LLM")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true",
                      help="only write the CSV and report from the database (no load, openFDA or LLM call)")
    mode.add_argument("--classify-only", action="store_true",
                      help="no new delivery: classify what is still pending (new, changed or failed texts), "
                           "e.g. after Ctrl+C or a quota stop; then write the CSV and report")
    ap.add_argument("--relabel-model", metavar="PREFIX",
                    help="also re-send texts whose label came from a model starting with PREFIX, to the other "
                         "models only (e.g. ollama: upgrade local labels once the Gemini quota is back); "
                         "a label is only replaced by a new successful one")
    ap.add_argument("--redo-model", metavar="PREFIX",
                    help="like --relabel-model, but every model may take the texts, the same one too "
                         "(e.g. --llm ollama --redo-model ollama after a fix to the local setup)")
    ap.add_argument("--out", default="output", help="output folder (default: output)")
    args = ap.parse_args(argv)
    if args.folder and (args.report_only or args.classify_only):
        ap.error("--report-only and --classify-only work on the database; give no delivery folder")
    if not args.folder and not args.report_only and not args.classify_only:
        ap.error("give a delivery folder, or --classify-only, or --report-only")
    if args.relabel_model is not None and (args.report_only or not args.relabel_model.strip()):
        ap.error("--relabel-model needs a model name prefix and a classifying run (not --report-only)")
    if args.redo_model is not None and (args.report_only or not args.redo_model.strip() or args.relabel_model):
        ap.error("--redo-model needs a model name prefix and a classifying run (not --report-only), "
                 "and cannot be combined with --relabel-model")

    engine = db.get_engine()
    db.init_db(engine)
    log = RunLog(sys.argv[1:] if argv is None else list(argv))
    code = 1
    try:
        code = run_pipeline(engine, args, log)
    except KeyboardInterrupt:
        code = 130
        raise
    finally:
        log.save(engine, code)
    return code


def run_pipeline(engine, args, log: RunLog) -> int:
    if args.folder:
        try:
            stats = load_delivery(engine, args.folder)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            print("nothing was written to the database", file=sys.stderr)
            log.stats["error"] = str(e)
            return 1
        log.delivery_id, log.stats["load"] = stats.get("delivery_id"), stats
        print_summary(args.folder, stats)

        # Enrichment runs after the load's transaction: a network problem never undoes the load.
        try:
            print_openfda(openfda.refresh(engine))
        except Exception as e:  # noqa: BLE001 - enrichment is optional for the load
            print(f"openFDA enrichment skipped: {type(e).__name__}: {e}", file=sys.stderr)

    code = 0 if args.report_only else classify_pending(engine, args, log)
    if not args.report_only:
        # Today's safety net over older labels too: a lexicon change reaches them without a model call.
        log.stats["rescan_flagged"] = n = classify.rescan(engine)
        if n:
            print(f"safety net re-check: {n} stored label{'s' if n != 1 else ''} newly flagged for review")
    log.save(engine, code)                                  # the report lists this run too
    out = report.write_outputs(engine, args.out)            # unclassified texts appear flagged
    log.stats["outputs"] = {k: out[k] for k in ("rows", "flagged", "review")}
    print_outputs(out)
    return code


def classify_pending(engine, args, log: RunLog | None = None) -> int:
    """Classify every pending text; 0 = done, 130 = Ctrl+C (work so far kept), 2 = no usable LLM."""
    relabel, redo = args.redo_model or args.relabel_model, bool(args.redo_model)
    log = log or RunLog([])
    try:
        provider = classify.make_provider(args.llm)
        log.model = getattr(provider, "model", None) or provider.name
        stats = classify.run(engine, provider, relabel=relabel, redo=redo)
        log.stats["classification"] = stats
        print_classification(provider, stats, relabel, redo)
    except classify.Interrupted as e:
        log.stats["classification"] = e.stats
        print_classification(provider, e.stats, relabel, redo)
        print(f"interrupted: {e.stats.get('ok', 0)} texts classified and saved; "
              "continue with: python main.py --classify-only", file=sys.stderr)
        return 130
    except classify.ConfigError as e:
        log.stats["error"] = str(e)
        print(f"classification stopped: {e}", file=sys.stderr)
        print("set GEMINI_API_KEY in .env (see .env.example), start Ollama with the model pulled, "
              "or run with --llm offline; the data itself is in the database and unclassified comments "
              "are flagged for review", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
