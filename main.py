"""Process one delivery folder:  python main.py data/delivery_1

The database is taken from DATABASE_URL (default: sqlite:///insights.db).
"""
from __future__ import annotations

import argparse
import sys

from insights import db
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
