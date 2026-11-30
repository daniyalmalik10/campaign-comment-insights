from datetime import date, datetime, timezone

import main


def test_print_openfda_handles_every_outcome(capsys):
    base = {"terms": 15, "use_terms": 2, "last_updated": date(2026, 10, 28)}
    main.print_openfda([
        {"ingredient": "A", "outcome": "fresh", "fetched_at": datetime(2026, 11, 30, tzinfo=timezone.utc), **base},
        {"ingredient": "B", "outcome": "api", **base},
        {"ingredient": "C", "outcome": "not_found", "terms": 0, "last_updated": None},
        {"ingredient": "D", "outcome": "kept", "error": "down", **base},
        {"ingredient": "E", "outcome": "snapshot", "error": "down", **base},
        {"ingredient": "F", "outcome": "missing", "error": "down", "terms": 0, "last_updated": None},
    ])
    out = capsys.readouterr().out
    for text in ("fresh, not fetched (last fetch 2026-11-30)", "from API: 15 terms (2 use terms)",
                 "no reports", "kept earlier API data", "loaded saved snapshot", "not in snapshot"):
        assert text in out
