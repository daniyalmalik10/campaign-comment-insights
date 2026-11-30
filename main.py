"""Process one delivery folder:  python main.py data/delivery_1

The database is taken from DATABASE_URL (default: sqlite:///insights.db).
"""
from __future__ import annotations

import argparse
import sys

from insights import db, openfda
from insights.load import load_delivery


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Load one delivery folder into the database.")
    ap.add_argument("folder", help="delivery folder with products/campaigns/posts/comments CSV files")
    args = ap.parse_args(argv)

    engine = db.get_engine()
    db.init_db(engine)
    try:
        stats = load_delivery(engine, args.folder)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        print("nothing was written to the database", file=sys.stderr)
        return 1
    print_summary(args.folder, stats)

    # Enrichment runs after the load's transaction: a network problem never undoes the load.
    try:
        print_openfda(openfda.refresh(engine))
    except Exception as e:  # noqa: BLE001 - enrichment is optional for the load
        print(f"openFDA enrichment skipped: {type(e).__name__}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
