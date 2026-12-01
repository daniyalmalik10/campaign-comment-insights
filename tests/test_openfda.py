import json
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import pytest
from sqlalchemy import select

from conftest import make_engine
from insights import db, openfda

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
TERMS = ["DRUG INEFFECTIVE", "SOMNOLENCE", "NAUSEA", "OFF LABEL USE", "DIZZINESS"]


def body(terms=TERMS, last_updated="2026-10-28"):
    return {"meta": {"last_updated": last_updated},
            "results": [{"term": t, "count": 1000 - i * 10} for i, t in enumerate(terms)]}


class FakeAPI:
    """Records requested ingredients; answers from a queue per ingredient, else 200 with TERMS."""

    def __init__(self, answers=None, default=(200, None)):
        self.calls, self.answers, self.default = [], answers or {}, default

    def __call__(self, url):
        q = parse_qs(urlparse(url).query)
        ingredient = q["search"][0].split(":", 1)[1].strip('"')
        self.calls.append(ingredient)
        queue = self.answers.get(ingredient)
        answer = queue.pop(0) if queue else self.default
        if isinstance(answer, Exception):
            raise answer
        status, payload = answer
        return status, payload if payload is not None else (body() if status == 200 else None)


@pytest.fixture
def engine(tmp_path):
    e = make_engine(tmp_path)
    db.init_db(e)
    with e.begin() as conn:
        conn.execute(db.products.insert(), [
            {"product_id": "P001", "active_ingredient": "Doxylamine succinate"},
            {"product_id": "P002", "active_ingredient": "Omeprazole"},
            {"product_id": "P003", "active_ingredient": "omeprazole "},      # same ingredient
            {"product_id": "P004", "active_ingredient": None},
        ])
    return e


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "snap.json"
    path.write_text(json.dumps({"responses": {
        "DOXYLAMINE SUCCINATE": body(["SOMNOLENCE", "UNDERDOSE"], "2026-10-01"),
        "OMEPRAZOLE": body(["NAUSEA"], "2026-10-01"),
    }}))
    return path


def reactions(engine, ingredient=None):
    t = db.openfda_reactions
    stmt = select(t).order_by(t.c.ingredient, t.c.rank)
    if ingredient:
        stmt = stmt.where(t.c.ingredient == ingredient)
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(stmt).mappings()]


def run(engine, api, snapshot=None, now=NOW, sleeps=None):
    sleeps = [] if sleeps is None else sleeps
    return {r["ingredient"]: r for r in openfda.refresh(engine, now=now, fetch=api, sleep=sleeps.append,
                                                         snapshot_path=snapshot or openfda.SNAPSHOT_PATH)}


def test_one_request_per_distinct_ingredient_with_exact_query(engine):
    api = FakeAPI()
    run(engine, api)
    assert api.calls == ["DOXYLAMINE SUCCINATE", "OMEPRAZOLE"]
    q = parse_qs(urlparse(openfda.build_url("OMEPRAZOLE")).query)
    assert q["search"] == ['patient.drug.openfda.generic_name:"OMEPRAZOLE"']
    assert q["count"] == ["patient.reaction.reactionmeddrapt.exact"]
    assert q["limit"] == ["15"]
    assert openfda.build_url("X").startswith("https://api.fda.gov/drug/event.json?")


def test_rows_stored_with_rank_source_and_last_updated(engine):
    results = run(engine, FakeAPI())
    rows = reactions(engine, "OMEPRAZOLE")
    assert [(r["term"], r["count"], r["rank"]) for r in rows] == [
        (t, 1000 - i * 10, i + 1) for i, t in enumerate(TERMS)]
    assert {r["source"] for r in rows} == {"api"}
    assert {r["last_updated"] for r in rows} == {date(2026, 10, 28)}
    assert [r["term"] for r in rows if r["is_use_term"]] == ["DRUG INEFFECTIVE", "OFF LABEL USE"]
    assert results["OMEPRAZOLE"]["outcome"] == "api" and results["OMEPRAZOLE"]["use_terms"] == 2


def test_refresh_at_most_weekly(engine):
    api = FakeAPI()
    run(engine, api)
    results = run(engine, api, now=NOW + timedelta(days=6))
    assert len(api.calls) == 2
    assert {r["outcome"] for r in results.values()} == {"fresh"}

    api.default = (200, body(["HEADACHE"], "2026-11-25"))
    run(engine, api, now=NOW + timedelta(days=8))
    assert len(api.calls) == 4
    assert [r["term"] for r in reactions(engine, "OMEPRAZOLE")] == ["HEADACHE"]      # replaced, not appended


def test_retry_with_backoff_then_success(engine):
    api = FakeAPI({"DOXYLAMINE SUCCINATE": [(503, None), OSError("timed out"), (429, None)]})
    sleeps = []
    results = run(engine, api, sleeps=sleeps)
    assert results["DOXYLAMINE SUCCINATE"]["outcome"] == "api"
    assert [int(s) for s in sleeps] == [1, 2, 4]
    assert all(0 <= s - int(s) <= 0.25 for s in sleeps)


def test_unreachable_falls_back_to_snapshot(engine, snapshot):
    api = FakeAPI(default=OSError("network down"))
    sleeps = []
    results = run(engine, api, snapshot, sleeps=sleeps)
    assert {r["outcome"] for r in results.values()} == {"snapshot"}
    assert api.calls == ["DOXYLAMINE SUCCINATE"] * openfda.ATTEMPTS      # second ingredient skips retries
    rows = reactions(engine, "DOXYLAMINE SUCCINATE")
    assert [(r["term"], r["source"], r["is_use_term"]) for r in rows] == [
        ("SOMNOLENCE", "snapshot", False), ("UNDERDOSE", "snapshot", True)]
    assert rows[0]["last_updated"] == date(2026, 10, 1)


def test_snapshot_is_not_fresh_next_run_tries_api(engine, snapshot):
    run(engine, FakeAPI(default=OSError("down")), snapshot)
    api = FakeAPI()
    run(engine, api, snapshot, now=NOW + timedelta(hours=1))
    assert api.calls == ["DOXYLAMINE SUCCINATE", "OMEPRAZOLE"]
    assert {r["source"] for r in reactions(engine)} == {"api"}


def test_unreachable_keeps_earlier_api_data(engine, snapshot):
    run(engine, FakeAPI())
    results = run(engine, FakeAPI(default=OSError("down")), snapshot, now=NOW + timedelta(days=8))
    assert {r["outcome"] for r in results.values()} == {"kept"}
    assert {r["source"] for r in reactions(engine)} == {"api"}
    assert results["OMEPRAZOLE"]["terms"] == len(TERMS)


def test_unreachable_and_not_in_snapshot(engine, tmp_path):
    empty = tmp_path / "none.json"
    results = run(engine, FakeAPI(default=OSError("down")), empty)
    assert {r["outcome"] for r in results.values()} == {"missing"}
    assert reactions(engine) == []


def test_not_found_is_an_answer_not_an_outage(engine, snapshot):
    api = FakeAPI({"OMEPRAZOLE": [(404, {"error": {"code": "NOT_FOUND", "message": "No matches found!"}})]})
    results = run(engine, api, snapshot)
    assert results["OMEPRAZOLE"]["outcome"] == "not_found"
    assert reactions(engine, "OMEPRAZOLE") == []
    assert api.calls.count("OMEPRAZOLE") == 1
    with engine.connect() as conn:
        f = conn.execute(select(db.openfda_fetches).where(db.openfda_fetches.c.ingredient == "OMEPRAZOLE")).mappings().one()
    assert (f["status"], f["source"]) == ("not_found", "api")


def test_other_client_error_is_not_retried(engine, snapshot):
    api = FakeAPI(default=(400, {"error": {"message": "bad query"}}))
    results = run(engine, api, snapshot)
    assert api.calls == ["DOXYLAMINE SUCCINATE"]
    assert "HTTP 400 bad query" in results["DOXYLAMINE SUCCINATE"]["error"]


@pytest.mark.parametrize("term, expected", [
    ("DRUG INEFFECTIVE", True), ("OFF LABEL USE", True), ("UNDERDOSE", True), ("OVERDOSE", True),
    ("MATERNAL EXPOSURE DURING PREGNANCY", True), ("PRODUCT USE ISSUE", True), ("PRODUCT DOSE OMISSION ISSUE", True),
    ("WRONG TECHNIQUE IN PRODUCT USAGE PROCESS", True), ("INAPPROPRIATE SCHEDULE OF PRODUCT ADMINISTRATION", True),
    ("NAUSEA", False), ("SOMNOLENCE", False), ("TOXICITY TO VARIOUS AGENTS", False),
    ("CONDITION AGGRAVATED", False), ("CHRONIC KIDNEY DISEASE", False), ("PRURITUS", False),
])
def test_is_use_term(term, expected):
    assert openfda.is_use_term(term) is expected


def test_ingredient_key():
    assert openfda.ingredient_key(" omeprazole ") == "OMEPRAZOLE"
    assert openfda.ingredient_key("Doxylamine  succinate") == "DOXYLAMINE SUCCINATE"
    assert openfda.ingredient_key("  ") is None


def test_committed_snapshot_has_real_responses():
    data = json.loads(openfda.SNAPSHOT_PATH.read_text())
    assert set(data["responses"]) == {"DOXYLAMINE SUCCINATE", "OMEPRAZOLE", "HYDROCORTISONE"}
    for response in data["responses"].values():
        last_updated, terms = openfda.parse_response(response)
        assert last_updated is not None and len(terms) == 15


@pytest.mark.parametrize("value, offline", [("1", True), ("true", True), ("YES", True), ("on", True),
                                            ("0", False), ("", False), ("no", False)])
def test_offline_mode_values(monkeypatch, value, offline):
    monkeypatch.setenv("OPENFDA_OFFLINE", value)
    assert openfda.offline_mode() is offline


def test_offline_switch_makes_no_request(engine, snapshot, monkeypatch):
    run(engine, FakeAPI())                                                  # API data from an earlier run
    monkeypatch.setenv("OPENFDA_OFFLINE", "1")
    api, sleeps = FakeAPI(), []
    results = run(engine, api, snapshot, now=NOW + timedelta(days=8), sleeps=sleeps)
    assert api.calls == [] and sleeps == []
    assert results["OMEPRAZOLE"]["outcome"] == "kept"
    assert "offline mode" in results["OMEPRAZOLE"]["error"]


def test_offline_switch_uses_the_snapshot(engine, snapshot, monkeypatch):
    monkeypatch.setenv("OPENFDA_OFFLINE", "1")
    api = FakeAPI()
    results = run(engine, api, snapshot)
    assert api.calls == []
    assert {r["outcome"] for r in results.values()} == {"snapshot"}
    assert {r["source"] for r in reactions(engine)} == {"snapshot"}
