"""Enrich active ingredients with openFDA's most-reported adverse reactions.

One request per distinct active ingredient:
  https://api.fda.gov/drug/event.json?search=patient.drug.openfda.generic_name:"<INGREDIENT>"
      &count=patient.reaction.reactionmeddrapt.exact&limit=15

Data is refreshed at most once a week. Transient errors are retried with exponential backoff. If
the API cannot be reached, known API data is kept; otherwise the saved snapshot of real responses
(reference/openfda_snapshot.json) is loaded and marked source='snapshot'.

OPENFDA_OFFLINE=1 makes no request at all and goes straight to that fallback (tests, no network).

Refresh the snapshot:  python -m insights.openfda --snapshot ["DOXYLAMINE SUCCINATE" ...]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import ssl
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sqlalchemy import select
from sqlalchemy.engine import Connection, Engine

from . import db
from .clean import as_utc

ENDPOINT = "https://api.fda.gov/drug/event.json"
COUNT_FIELD = "patient.reaction.reactionmeddrapt.exact"
LIMIT = 15
MAX_AGE = timedelta(days=7)
SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "reference" / "openfda_snapshot.json"
TIMEOUT_S = 15.0
ATTEMPTS = 4            # 1 try + 3 retries, waiting 1 s, 2 s, 4 s

# MedDRA terms that describe how the drug was used (or that it did not work), not a reaction.
USE_TERMS = {
    "DRUG INEFFECTIVE", "DRUG INEFFECTIVE FOR UNAPPROVED INDICATION", "THERAPEUTIC RESPONSE DECREASED",
    "THERAPEUTIC PRODUCT EFFECT INCOMPLETE", "THERAPY NON-RESPONDER", "TREATMENT FAILURE",
    "OFF LABEL USE", "UNDERDOSE", "OVERDOSE", "INTENTIONAL OVERDOSE", "ACCIDENTAL OVERDOSE",
    "DRUG INTERACTION", "DRUG ABUSE", "DRUG DEPENDENCE", "DRUG MISUSE", "INTENTIONAL PRODUCT MISUSE",
    "MEDICATION ERROR", "NO ADVERSE EVENT", "INCORRECT DOSE ADMINISTERED", "EXTRA DOSE ADMINISTERED",
    "DRUG ADMINISTERED TO PATIENT OF INAPPROPRIATE AGE", "PRESCRIBED OVERDOSE", "PRESCRIBED UNDERDOSE",
    "TREATMENT NONCOMPLIANCE", "DRUG LEVEL INCREASED", "DRUG LEVEL DECREASED",
}
_USE_PATTERNS = re.compile(
    r"^PRODUCT .*(ISSUE|USE|ERROR)|EXPOSURE|DOSE OMISSION|^WRONG |USE ISSUE$|^INAPPROPRIATE SCHEDULE"
    r"|ADMINISTRATION ERROR|^INCORRECT (DRUG|ROUTE|PRODUCT)|^OFF LABEL"
)


class NotFound(Exception):
    """openFDA has no reports for this ingredient (HTTP 404). A valid answer, not an outage."""


class Unreachable(Exception):
    """The API could not give an answer after all retries."""


def offline_mode() -> bool:
    """OPENFDA_OFFLINE=1/true/yes/on: never call the API (stored data or the snapshot only)."""
    return os.environ.get("OPENFDA_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


def ingredient_key(name: str | None) -> str | None:
    key = " ".join((name or "").split()).upper()
    return key or None


def is_use_term(term: str) -> bool:
    t = term.strip().upper()
    return t in USE_TERMS or bool(_USE_PATTERNS.search(t))


def build_url(ingredient: str) -> str:
    params = {"search": f'patient.drug.openfda.generic_name:"{ingredient}"', "count": COUNT_FIELD, "limit": LIMIT}
    if key := os.environ.get("OPENFDA_API_KEY"):
        params["api_key"] = key
    return f"{ENDPOINT}?{urlencode(params)}"


def _ssl_context() -> ssl.SSLContext:
    """certifi's CA bundle when installed (some Python builds have no system certificates)."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _http_get(url: str) -> tuple[int, dict | None]:
    """(status, parsed JSON body). Network errors and timeouts raise OSError."""
    req = Request(url, headers={"User-Agent": "comment-insights/1.0", "Accept": "application/json"})
    try:
        with urlopen(req, timeout=TIMEOUT_S, context=_ssl_context()) as resp:
            return resp.status, json.loads(resp.read())
    except HTTPError as e:
        try:
            body = json.loads(e.read())
        except ValueError:
            body = None
        return e.code, body


def fetch_with_retry(url: str, fetch=_http_get, sleep=time.sleep, attempts: int = ATTEMPTS) -> dict:
    """GET with exponential backoff on network errors, timeouts, 429 and 5xx."""
    last_error = "no attempt made"
    for attempt in range(attempts):
        if attempt:
            sleep(2 ** (attempt - 1) + random.uniform(0, 0.25))
        try:
            status, body = fetch(url)
        except (OSError, ValueError) as e:          # URLError, timeouts, broken JSON
            last_error = f"{type(e).__name__}: {e}"
            continue
        if status == 200 and isinstance(body, dict) and isinstance(body.get("results"), list):
            return body
        if status == 404:
            raise NotFound((body or {}).get("error", {}).get("message", "not found"))
        message = (body or {}).get("error", {}).get("message", "") if isinstance(body, dict) else ""
        last_error = f"HTTP {status} {message}".strip()
        if status != 200 and status != 429 and status < 500:
            break                                   # other 4xx: retrying will not help
    raise Unreachable(last_error)


def parse_response(body: dict) -> tuple[date | None, list[tuple[str, int]]]:
    raw = (body.get("meta") or {}).get("last_updated")
    last_updated = date.fromisoformat(raw) if raw else None
    return last_updated, [(r["term"], int(r["count"])) for r in body["results"]][:LIMIT]


def distinct_ingredients(conn: Connection) -> list[str]:
    names = conn.execute(select(db.products.c.active_ingredient).where(db.products.c.active_ingredient.is_not(None)))
    return sorted({k for (n,) in names if (k := ingredient_key(n))})


def load_snapshot(path: Path = SNAPSHOT_PATH) -> dict[str, dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["responses"]
    except (OSError, ValueError, KeyError):
        return {}


def _store(engine: Engine, ingredient: str, now: datetime, status: str, source: str | None,
           body: dict | None = None, error: str | None = None, replace: bool = True) -> dict:
    """Write one ingredient's reactions (if replace) and its fetch log entry in one transaction."""
    r, f = db.openfda_reactions, db.openfda_fetches
    last_updated, terms = parse_response(body) if body else (None, [])
    with engine.begin() as conn:
        if replace:
            conn.execute(r.delete().where(r.c.ingredient == ingredient))
            if terms:
                conn.execute(r.insert(), [
                    {"ingredient": ingredient, "term": term, "count": count, "rank": i, "is_use_term": is_use_term(term),
                     "source": source, "last_updated": last_updated, "fetched_at": now}
                    for i, (term, count) in enumerate(terms, start=1)])
        else:   # keep the stored rows; report what they are
            stored = conn.execute(select(r.c.term, r.c.last_updated).where(r.c.ingredient == ingredient)).all()
            terms = [(t, 0) for t, _ in stored]
            last_updated = stored[0][1] if stored else None
        db.upsert(conn, f, [{"ingredient": ingredient, "fetched_at": now, "source": source, "status": status,
                             "last_updated": last_updated, "term_count": len(terms), "error": error}],
                  ["ingredient"], keep_existing_when_null=False)
    return {"terms": len(terms), "use_terms": sum(is_use_term(t) for t, _ in terms), "last_updated": last_updated}


def refresh(engine: Engine, now: datetime | None = None, max_age: timedelta = MAX_AGE, fetch=_http_get,
            sleep=time.sleep, snapshot_path: Path = SNAPSHOT_PATH) -> list[dict]:
    """Bring openfda_reactions up to date for every active ingredient. One result dict per ingredient.

    outcome: fresh (fetched from the API within max_age, no request) | api | not_found |
             kept (API unreachable, older API data kept) | snapshot | missing (unreachable, no data)
    """
    now = now or datetime.now(timezone.utc)
    with engine.connect() as conn:
        ingredients = distinct_ingredients(conn)
        last = {row["ingredient"]: row for row in conn.execute(select(db.openfda_fetches)).mappings()}
        has_api = set(conn.execute(select(db.openfda_reactions.c.ingredient)
                                   .where(db.openfda_reactions.c.source == "api").distinct()).scalars())
    snapshot: dict | None = None
    api_down: str | None = "offline mode (OPENFDA_OFFLINE)" if offline_mode() else None
    results = []
    for ing in ingredients:
        prev = last.get(ing)
        if prev and prev["source"] == "api" and now - as_utc(prev["fetched_at"]) < max_age:
            results.append({"ingredient": ing, "outcome": "fresh", "terms": prev["term_count"],
                            "last_updated": prev["last_updated"], "fetched_at": as_utc(prev["fetched_at"])})
            continue
        if api_down is None:
            try:
                body = fetch_with_retry(build_url(ing), fetch, sleep)
            except NotFound as e:
                results.append({"ingredient": ing, "outcome": "not_found",
                                **_store(engine, ing, now, "not_found", "api", error=str(e))})
                continue
            except Unreachable as e:
                api_down = str(e)       # the remaining ingredients go straight to the fallback
            else:
                results.append({"ingredient": ing, "outcome": "api", **_store(engine, ing, now, "ok", "api", body)})
                continue

        # API unreachable: older API data beats the snapshot; otherwise the snapshot.
        if ing in has_api:
            info = _store(engine, ing, now, "failed", None, error=api_down, replace=False)
            results.append({"ingredient": ing, "outcome": "kept", "error": api_down, **info})
            continue
        if snapshot is None:
            snapshot = load_snapshot(snapshot_path)
        body = snapshot.get(ing)
        if body:
            info = _store(engine, ing, now, "failed", "snapshot", body, error=api_down)
            results.append({"ingredient": ing, "outcome": "snapshot", "error": api_down, **info})
        else:
            info = _store(engine, ing, now, "failed", None, error=f"{api_down}; not in snapshot")
            results.append({"ingredient": ing, "outcome": "missing", "error": api_down, **info})
    return results


def save_snapshot(ingredients: list[str], path: Path = SNAPSHOT_PATH, fetch=_http_get) -> dict:
    """Fetch live responses and save them as the offline fallback."""
    responses = {}
    for ing in sorted({ingredient_key(i) for i in ingredients if ingredient_key(i)}):
        try:
            responses[ing] = fetch_with_retry(build_url(ing), fetch)
        except NotFound:
            print(f"  {ing}: not found in openFDA, not saved", file=sys.stderr)
    data = {
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query": {"endpoint": ENDPOINT, "search": 'patient.drug.openfda.generic_name:"<INGREDIENT>"',
                  "count": COUNT_FIELD, "limit": LIMIT},
        "responses": responses,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="openFDA enrichment tools")
    ap.add_argument("--snapshot", action="store_true", help="save live responses to reference/openfda_snapshot.json")
    ap.add_argument("ingredients", nargs="*", help="ingredients (default: all products in DATABASE_URL)")
    args = ap.parse_args(argv)
    if not args.snapshot:
        ap.print_help()
        return 2
    ingredients = args.ingredients
    if not ingredients:
        with db.get_engine().connect() as conn:
            ingredients = distinct_ingredients(conn)
    data = save_snapshot(ingredients)
    print(f"saved {len(data['responses'])} ingredients to {SNAPSHOT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
