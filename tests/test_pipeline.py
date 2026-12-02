"""End to end: `main.main([...])` over small hand-made deliveries.

No network: OPENFDA_OFFLINE=1 (any openFDA request is blocked and fails the test) and the
LLM is a fake provider, or the real GeminiProvider with a fake HTTP session and a fake clock.
"""
import csv
import json
import re
import os
import signal
import threading
import time

import pytest
from sqlalchemy import func, select

import main
from conftest import engine_url, make_engine
from insights import classify, db, openfda
from insights import results as R
from insights.classify import QUOTA_REASON, GeminiProvider
from insights.topics import TOPIC_NAMES
from test_gemini import KEY, FakeSession, FakeTime, daily_quota, ok_all, rate_limited

CSV_HEADER = ["comment_id", "topic", "sentiment", "side_effect_flag", "reason"]

PRODUCTS = (["product_id", "product_name", "active_ingredient", "indication", "brand_owner"], [
    ["P001", "Calmeryn Night", "Doxylamine succinate", "Sleep aid", "Halvoria"],
    ["P002", "Gastrelle", "Omeprazole", "Heartburn relief", "Halvoria"]])
CAMPAIGNS = (["campaign_id", "product_id", "campaign_name", "channel", "start_date", "end_date", "budget_eur"], [
    ["CMP-001", "P001", "Endlich durchschlafen", "Instagram", "2026-01-01", "2026-03-31", "5000"],
    ["CMP-002", "P002", "Feuer im Bauch", "Facebook", "2026-01-01", "2026-03-31", "4000"]])
POSTS_HEADER = ["post_id", "campaign_id", "channel", "published_at", "caption", "likes", "shares"]
POSTS = [["PST-0001", "CMP-001", "Instagram", "2026-01-02T09:00:00Z", "Gute Nacht!", "10", "1"],
         ["PST-0002", "CMP-002", "Facebook", "2026-01-02T09:00:00Z", "Nie wieder Sodbrennen", "8", "0"]]
COMMENTS_HEADER = ["comment_id", "post_id", "author_handle", "comment_text", "created_at", "like_count", "edited_at"]
SICK = "Mir ist schwindelig seit ich das nehme"


def c(cid, text, post="PST-0001", edited=""):
    return [cid, post, "user_" + cid[-1], text, "2026-01-03T10:00:00Z", "1", edited]


def write(folder, kind, header, rows, sep=",", bom=False):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{kind}.csv", "w", newline="", encoding="utf-8-sig" if bom else "utf-8") as f:
        w = csv.writer(f, delimiter=sep)
        w.writerow(header)
        w.writerows(rows)


def delivery(tmp_path, name, comments, posts=POSTS):
    folder = tmp_path / name
    write(folder, "products", *PRODUCTS)
    write(folder, "campaigns", *CAMPAIGNS)
    write(folder, "posts", POSTS_HEADER, posts)
    write(folder, "comments", COMMENTS_HEADER, comments)
    return folder


class FakeProvider:
    """The Provider interface without a network: flags texts that name dizziness, labels the rest."""
    name, status, model, prompt = "fake", "ok", "fake-1", "PROMPT"

    def __init__(self, error=None):
        self.error, self.batches = error, []

    def classify(self, items):
        self.batches.append([i.text for i in items])
        if self.error:
            raise self.error
        return [{"id": i.comment_id, "quote": i.text, "topic": "side_effect" if "schwindel" in i.text else "effect",
                 "sentiment": "neutral", "side_effect_flag": "schwindel" in i.text,
                 "reason": "Fake model.", "reported_effects": ["DIZZINESS"] if "schwindel" in i.text else []}
                for i in items]

    @property
    def sent(self):
        return [t for b in self.batches for t in b]


@pytest.fixture
def env(tmp_path, monkeypatch):
    network = []

    def blocked(*args, **kwargs):          # what openfda._http_get calls; patched at call time
        network.append(args)
        raise OSError("network blocked in tests")

    url = engine_url(make_engine(tmp_path, "pipeline"))
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("OPENFDA_OFFLINE", "1")
    monkeypatch.setenv("LLM_CONCURRENCY", "1")
    monkeypatch.setattr(main, "load_dotenv", lambda: None)              # the developer's .env stays out
    monkeypatch.setattr(openfda, "urlopen", blocked)
    out = tmp_path / "output"

    class Env:
        tmp, output, engine = tmp_path, out, db.get_engine(url)

        def run(self, folder, provider, capsys=None):
            monkeypatch.setattr(classify, "make_provider", lambda name=None: provider)
            code = main.main([str(folder), "--out", str(out)])
            assert code == 0
            return provider

        def csv(self):
            with open(out / "classified_comments.csv", encoding="utf-8", newline="") as f:
                return list(csv.reader(f))

        def labels(self):
            return {r[0]: r for r in self.csv()[1:]}

        def count(self, table, *where):
            with self.engine.connect() as conn:
                return conn.execute(select(func.count()).select_from(table).where(*where)).scalar_one()

        def issues(self, code):
            return self.count(db.data_quality_issues, db.data_quality_issues.c.issue_type == code)

        def review(self):
            with self.engine.connect() as conn:
                return {i.comment_id: i for i in R.review_items(conn)}

        def html(self):
            return (out / "report.html").read_text(encoding="utf-8")

    yield Env()
    assert network == [], "openFDA was called despite OPENFDA_OFFLINE"


# ---------------------------------------------------------------- loading

def test_deduplication_within_a_file_across_reruns_and_identical_texts(env):
    d1 = delivery(env.tmp, "d1", [c("CMT-1", "Hilft super"), c("CMT-1", "Hilft super"),       # exact duplicate
                                  c("CMT-2", "Hilft super"), c("CMT-3", "Viel zu teuer")])     # same text, other id
    first = env.run(d1, FakeProvider())
    env.run(d1, FakeProvider())
    assert env.count(db.comments) == 3 and env.count(db.comment_versions) == 3
    assert env.count(db.deliveries) == 1
    assert env.issues("exact_duplicate") == 1                                  # logged once, not per run
    assert sorted(first.sent) == ["Hilft super", "Viel zu teuer"]             # one call per distinct text
    assert sorted(env.labels()) == ["CMT-000001", "CMT-000002", "CMT-000003"]


def test_renamed_columns_semicolons_and_bom(env):
    env.run(delivery(env.tmp, "d1", [c("CMT-1", "Hilft super")]), FakeProvider())
    d2 = env.tmp / "d2"
    write(d2, "products", ["id", "name", "ingredient", "indication", "manufacturer"], PRODUCTS[1], sep=";", bom=True)
    write(d2, "campaigns", ["id", "product", "name", "platform", "starts", "ends", "budget"], CAMPAIGNS[1],
          sep=";", bom=True)
    write(d2, "posts", ["id", "campaign", "platform_name", "posted_on", "text", "reactions", "shares"], POSTS,
          sep=";", bom=True)
    write(d2, "comments", ["id", "post_ref", "author", "message", "posted_on", "reactions", "modified_on"],
          [c("CMT-1", "Hilft super"), c("CMT-4", "Wie lange darf man das nehmen; jeden Tag?", post="PST-0002")],
          sep=";", bom=True)
    provider = env.run(d2, FakeProvider())
    assert provider.sent == ["Wie lange darf man das nehmen; jeden Tag?"]       # semicolon inside the text survives
    assert env.count(db.comments) == 2 and env.count(db.products) == 2
    with env.engine.connect() as conn:
        row = conn.execute(select(db.comments).where(db.comments.c.comment_id == "CMT-000004")).mappings().one()
        product = conn.execute(select(db.products.c.product_name).where(db.products.c.product_id == "P002")).scalar_one()
    assert row["post_id"] == "PST-0002" and product == "Gastrelle"
    assert env.issues("renamed_column") >= 4
    assert "CMT-000004" in env.labels()


def test_orphan_is_kept_and_relinked_when_its_post_arrives(env):
    d1 = delivery(env.tmp, "d1", [c("CMT-1", "Hilft super"), c("CMT-5", "Wo gibt es das?", post="PST-0009")])
    env.run(d1, FakeProvider())
    item = env.review()["CMT-000005"]
    assert item.why == ["unknown post"] and item.post == "post PST-0009 not in data"
    assert "post PST-0009 not in data" in env.html()
    assert "CMT-000005" in env.labels()                                       # classified like any comment

    posts = POSTS + [["PST-0009", "CMP-001", "Instagram", "2026-01-05T09:00:00Z", "Neu", "1", "0"]]
    provider = env.run(delivery(env.tmp, "d2", [c("CMT-1", "Hilft super"), c("CMT-5", "Wo gibt es das?", post="PST-0009")],
                                posts), FakeProvider())
    with env.engine.connect() as conn:
        row = conn.execute(select(db.comments).where(db.comments.c.comment_id == "CMT-000005")).mappings().one()
    assert row["post_id"] == "PST-0009" and row["missing_post_ref"] is None
    assert "CMT-000005" not in env.review()
    assert env.issues("orphan_relinked") == 1 and provider.sent == []           # re-linking needs no LLM call


# ---------------------------------------------------------------- what is sent to the LLM

def test_rerun_makes_no_llm_calls(env, capsys):
    d1 = delivery(env.tmp, "d1", [c("CMT-1", "Hilft super"), c("CMT-2", SICK)])
    env.run(d1, FakeProvider())
    before = env.csv()
    second = env.run(d1, FakeProvider())
    assert second.batches == []
    assert "nothing new" in capsys.readouterr().out
    assert env.csv() == before and env.count(db.classifications) == 2


def test_only_new_and_changed_texts_are_sent(env):
    env.run(delivery(env.tmp, "d1", [c("CMT-1", "Hilft super"), c("CMT-2", "Viel zu teuer"),
                                     c("CMT-3", "Gute Nacht")]), FakeProvider())
    provider = env.run(delivery(env.tmp, "d2", [
        c("CMT-1", "Hilft super"), c("CMT-2", "Viel zu teuer, aber hilft", edited="2026-02-01T08:00:00Z"),
        c("CMT-3", "Gute Nacht"), c("CMT-6", "Neu hier")]), FakeProvider())
    assert sorted(provider.sent) == ["Neu hier", "Viel zu teuer, aber hilft"]
    assert env.count(db.comment_versions) == 5


def test_whitespace_only_edit_is_not_resent(env):
    env.run(delivery(env.tmp, "d1", [c("CMT-1", "Hilft super gut")]), FakeProvider())
    provider = env.run(delivery(env.tmp, "d2", [c("CMT-1", "  Hilft   super\n gut ", edited="2026-02-01T08:00:00Z")]),
                       FakeProvider())
    assert provider.batches == []
    assert env.count(db.comment_versions) == 1
    assert env.issues("edit_without_text_change") == 1


def test_old_export_cannot_undo_an_edit(env):
    d1 = delivery(env.tmp, "d1", [c("CMT-1", "Hilft super")])
    env.run(d1, FakeProvider())
    env.run(delivery(env.tmp, "d2", [c("CMT-1", "Hilft leider nicht", edited="2026-02-01T08:00:00Z")]), FakeProvider())
    again = env.run(d1, FakeProvider())                                       # the old export arrives again
    assert again.batches == []
    with env.engine.connect() as conn:
        (text,) = conn.execute(select(db.comment_versions.c.text_clean).join(
            db.comments, (db.comments.c.comment_id == db.comment_versions.c.comment_id)
            & (db.comments.c.current_version_no == db.comment_versions.c.version_no))).one()
    assert text == "Hilft leider nicht"
    assert env.issues("stale_version") == 1


# ---------------------------------------------------------------- the side-effect rule

def test_edited_away_side_effect_stays_in_review(env):
    env.run(delivery(env.tmp, "d1", [c("CMT-1", SICK), c("CMT-2", "Hilft super")]), FakeProvider())
    assert env.labels()["CMT-000001"][3] == "true"
    env.run(delivery(env.tmp, "d2", [c("CMT-1", "Alles gut, danke", edited="2026-02-01T08:00:00Z"),
                                     c("CMT-2", "Hilft super")]), FakeProvider())
    assert env.labels()["CMT-000001"][3] == "false"                          # the current text is harmless
    item = env.review()["CMT-000001"]
    assert item.why == ["earlier version"] and item.earlier[0].text == SICK
    html = env.html()
    assert SICK in html and "Alles gut, danke" in html


def test_failing_llm_flags_everything_and_is_retried(env):
    d1 = delivery(env.tmp, "d1", [c("CMT-1", SICK), c("CMT-2", "Hilft super"), c("CMT-3", "Viel zu teuer")])
    failing = env.run(d1, FakeProvider(error=RuntimeError("service down")))
    assert len(failing.sent) == 3
    labels = env.labels()
    assert {r[1] for r in labels.values()} == {"side_effect"} and {r[3] for r in labels.values()} == {"true"}
    assert all(r[4].startswith("Classification failed (RuntimeError: service down)") for r in labels.values())
    assert {i.why[0] for i in env.review().values()} == {"failure"}

    retry = env.run(d1, FakeProvider())
    assert sorted(retry.sent) == sorted([SICK, "Hilft super", "Viel zu teuer"])
    assert {k: r[3] for k, r in env.labels().items()} == {"CMT-000001": "true", "CMT-000002": "false",
                                                           "CMT-000003": "false"}


def test_csv_has_exactly_the_five_columns(env):
    env.run(delivery(env.tmp, "d1", [c("CMT-1", 'Hilft, "wirklich"\nsuper'), c("CMT-2", SICK),
                                     c("CMT-3", "[deleted]")]), FakeProvider())
    header, *rows = env.csv()
    assert header == CSV_HEADER
    assert (env.output / "classified_comments.csv").read_text(encoding="utf-8").splitlines()[0] == ",".join(CSV_HEADER)
    assert all(len(r) == 5 for r in rows) and len(rows) == env.count(db.comments) == 3
    assert {r[3] for r in rows} == {"true", "false"}
    assert {r[1] for r in rows} <= set(TOPIC_NAMES) and {r[2] for r in rows} <= set(classify.SENTIMENTS)


# ---------------------------------------------------------------- Gemini through the pipeline

def gemini(session, fake_time):
    return GeminiProvider(session=session, api_key=KEY, model="gemini-3.5-flash", rpm=600,
                          sleep=fake_time.sleep, clock=fake_time.clock)


def test_gemini_request_shape(env):
    session = FakeSession(ok_all)
    env.run(delivery(env.tmp, "d1", [c("CMT-1", "Hilft super, mail an anna@example.com"),
                                     c("CMT-2", "Viel zu teuer", post="PST-0002")]), gemini(session, FakeTime()))
    (call,) = session.calls
    assert call["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent"
    assert call["headers"]["x-goog-api-key"] == KEY and KEY not in call["url"] and KEY not in json.dumps(call["body"])
    body = call["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == classify.load_prompt()
    cfg = body["generationConfig"]
    assert (cfg["temperature"], cfg["responseMimeType"]) == (0, "application/json")
    assert cfg["responseSchema"]["properties"]["results"]["type"] == "ARRAY"
    assert [s["threshold"] for s in body["safetySettings"]] == ["BLOCK_NONE"] * 4
    assert call["items"] == [
        {"id": "CMT-000001", "product": "Calmeryn Night", "ingredient": "Doxylamine succinate",
         "indication": "Sleep aid", "text": "Hilft super, mail an [email]"},
        {"id": "CMT-000002", "product": "Gastrelle", "ingredient": "Omeprazole",
         "indication": "Heartburn relief", "text": "Viel zu teuer"}]
    assert {r[4] for r in env.labels().values()} == {"Model says so."}


def test_gemini_retries_http_429(env, capsys):
    t, session = FakeTime(), FakeSession(rate_limited("7s"), ok_all)
    env.run(delivery(env.tmp, "d1", [c("CMT-1", "Hilft super")]), gemini(session, t))
    assert len(session.calls) == 2 and 7 in t.sleeps
    assert env.labels()["CMT-000001"][3] == "false"
    assert "ok: 1, failed (flagged, retried next run): 0" in capsys.readouterr().out


def test_daily_quota_stops_without_waiting(env, capsys, monkeypatch):
    comments = [c(f"CMT-{n}", f"Kommentar Nummer {n}") for n in range(1, 61)]      # 3 batches of 25
    d1 = delivery(env.tmp, "d1", comments)
    monkeypatch.setenv("LLM_CONCURRENCY", "3")                   # all 3 batches in flight at once
    t, session = FakeTime(), FakeSession(daily_quota())          # its retryDelay "40s" must not be waited
    provider = gemini(session, t)
    # Like the real throttle: the 2nd and 3rd batch are still waiting for their slot when the first
    # request hits the daily cap. They must then give up without sending anything.
    slot, turn, lock = provider.throttle.wait, [0], threading.Lock()

    def throttle_wait():
        with lock:
            turn[0] += 1
            mine = turn[0]
        if mine > 1:
            provider.quota_exhausted.wait(timeout=3)
        return slot()

    provider.throttle.wait = throttle_wait
    started = time.monotonic()
    env.run(d1, provider)
    assert time.monotonic() - started < 2
    assert len(session.calls) == 1 and all(s < 1 for s in t.sleeps)
    labels = env.labels()
    assert len(labels) == 60 and {r[3] for r in labels.values()} == {"true"}
    assert {r[4] for r in labels.values()} == {QUOTA_REASON}
    out = capsys.readouterr().out
    assert re.search(r"daily quota used up: stopped calling; 60 texts not sent", out)

    later = FakeSession(ok_all)                                   # next day: the quota is back
    env.run(d1, gemini(later, FakeTime()))
    assert len(later.sent) == 60 and {r[3] for r in env.labels().values()} == {"false"}


# ---------------------------------------------------------------- resumable runs

class CtrlC(FakeProvider):
    """Presses Ctrl+C (a KeyboardInterrupt in the main thread, as the terminal would) while batch `at`
    is in flight; that batch still answers a moment later."""
    batch_size = 3

    def __init__(self, at):
        super().__init__()
        self.at, self.calls = at, 0

    def classify(self, items):
        self.calls += 1
        if self.calls == self.at:
            time.sleep(0.2)                     # let the main thread save the previous batch first
            os.kill(os.getpid(), signal.SIGINT)   # what Ctrl+C in the terminal sends
            time.sleep(0.2)                     # still in flight when the interrupt is handled
        return super().classify(items)


def ten_comments():
    return [c(f"CMT-{n:02d}", f"Kommentar Nummer {n}") for n in range(1, 11)]   # batches of 3: 3, 3, 3, 1


def test_ctrl_c_keeps_finished_batches_and_sends_nothing_new(env, monkeypatch, capsys):
    folder = delivery(env.tmp, "d1", ten_comments())
    p = CtrlC(at=2)
    monkeypatch.setattr(classify, "make_provider", lambda name=None: p)
    assert main.main([str(folder), "--out", str(env.output)]) == 130
    assert p.calls == 2                                     # batches 3 and 4 never started
    assert env.count(db.classifications, db.classifications.c.status == "ok") == 6   # batch 1 + the one in flight
    err = capsys.readouterr().err
    assert "interrupted: 6 texts classified and saved" in err and "--classify-only" in err
    assert sum(r[3] == "true" for r in env.csv()[1:]) == 4  # the rest is exported as flagged, not lost

    # resume: no delivery, only what is still pending is sent
    rest = FakeProvider()
    monkeypatch.setattr(classify, "make_provider", lambda name=None: rest)
    assert main.main(["--classify-only", "--out", str(env.output)]) == 0
    assert sorted(rest.sent) == sorted(f"Kommentar Nummer {n}" for n in (7, 8, 9, 10))
    assert env.count(db.classifications, db.classifications.c.status == "ok") == 10
    assert env.count(db.deliveries) == 1                    # no new delivery was loaded

    # and once everything is done, --classify-only makes no call at all
    idle = FakeProvider()
    monkeypatch.setattr(classify, "make_provider", lambda name=None: idle)
    capsys.readouterr()
    assert main.main(["--classify-only", "--out", str(env.output)]) == 0
    assert idle.sent == [] and "nothing new" in capsys.readouterr().out


def test_ctrl_c_awaits_and_saves_every_batch_in_flight(env):
    from insights.load import load_delivery
    load_delivery(env.engine, delivery(env.tmp, "d1", ten_comments()))
    b_started = threading.Event()

    class TwoInFlight(FakeProvider):
        batch_size = 3

        def classify(self, items):
            if items[0].comment_id == "CMT-000001":         # batch A: Ctrl+C once B is under way
                b_started.wait(2)
                os.kill(os.getpid(), signal.SIGINT)   # what Ctrl+C in the terminal sends
                time.sleep(0.2)
            else:
                b_started.set()
                time.sleep(0.4)
            return super().classify(items)

    p = TwoInFlight()
    with pytest.raises(classify.Interrupted) as e:
        classify.run(env.engine, p, concurrency=2)
    assert e.value.stats["ok"] == 6                         # A and B were awaited and saved
    assert len(p.batches) == 2                              # C and D were cancelled before they started
    assert env.count(db.classifications) == 6


@pytest.mark.parametrize("argv", [["data/delivery_1", "--classify-only"], ["--classify-only", "--report-only"],
                                  ["data/delivery_1", "--report-only"]])
def test_classify_only_and_report_only_take_no_folder(argv):
    with pytest.raises(SystemExit) as e:
        main.main(argv)
    assert e.value.code == 2
