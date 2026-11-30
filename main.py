"""Process one delivery folder:  python main.py data/delivery_1

The database is taken from DATABASE_URL (default: sqlite:///insights.db).
"""
from __future__ import annotations

import argparse
import sys

from insights import db
from insights.load import load_delivery


def main(argv: list[str] | None = None) -> int: # what this does is it reads the delivery folder from the command line, creates the database tables if needed, loads the delivery and prints a summary of what was inserted, changed and cleaned.
    ap = argparse.ArgumentParser(description="Load and analyse one delivery folder.")
    ap.add_argument("folder", help="delivery folder with products/campaigns/posts/comments CSV files")
    args = ap.parse_args(argv)

    engine = db.get_engine()
    db.init_db(engine)
    stats = load_delivery(engine, args.folder)

    print(f"Loaded {args.folder} (delivery_id {stats['delivery_id']})")
    print(f"  rows read:   {stats['rows_read']}")
    for table in ("products", "campaigns", "posts"):
        if stats.get(table):
            print(f"  {table + ':':12} {stats[table]}")
    if "comments" in stats:
        print(f"  comments:    {stats['comments']}")
    print(f"  orphans:     {stats['orphans_relinked']} re-linked, {stats['orphans_open']} still without post")
    print(f"  data quality issues: {sum(stats['issues'].values())}")
    for issue_type, n in stats["issues"].items():
        print(f"    {issue_type:28} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
