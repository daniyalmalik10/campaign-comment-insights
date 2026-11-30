"""Generate fictional stand-in exports that match the case brief.

The real case files (data/delivery_1, data/delivery_2, labelled_sample.csv) were
not available when this project started, so this script creates realistic fake
ones. It uses only the standard library and a fixed seed (42), so every run
produces byte-identical files.

The pipeline never imports this file. When the real exports arrive, drop them
into data/ and run the pipeline on them as usual.

Usage:  python scripts/generate_sample_data.py [--out data] [--seed 42]

Products
--------
P001 Calmeryn Night  doxylamine succinate  sleep aid
P002 Gastrelle       omeprazole            heartburn relief
P003 Dermolyx        hydrocortisone        itch and eczema cream

Data problems built in on purpose (and why a real export has them)
------------------------------------------------------------------
products.csv
  * Stray whitespace (" P002", " Gastrelle ") and odd casing ("DERMOLYX",
    "omeprazole "): typed by hand in a spreadsheet.
  * The same product row twice: copy/paste when the sheet was assembled.

campaigns.csv
  * Product references in another shape ("p001" instead of "P001") and
    lower-case campaign IDs ("cmp-003"): different people, different habits.
  * Channel spelled many ways: Instagram / instagram / IG / Insta,
    Facebook / FB, TikTok / Tik Tok / TIKTOK.
  * Dates as ISO (2026-01-12), German (12.01.2026), US (01/12/2026) and Unix
    epoch (1768176000): every tool has its own default.
  * Budgets as "18.000,00 €" (German thousands/decimal separators),
    "12,5k", "9800.0" and "6500": free-text money fields.

posts.csv
  * Post IDs in other shapes ("pst-0012"), a duplicated row.
  * Same date / channel / count chaos as above; counts like "1.2k", "N/A",
    "null", "-" or empty: the platform UI shortens big numbers.
  * Captions with HTML entities, <br> tags and mojibake.

comments.csv (delivery 1, about 3,100 rows, German and English)
  * Exact duplicate rows (export ran over a page boundary twice).
  * The same comment_id twice with a higher like count in the later row
    (snapshot taken twice; the newer count should win).
  * post_id in different shapes: "PST-0012", "PST-12", " pst-0012 ".
  * Dates in ISO with "Z", ISO with a space, German "dd.mm.yyyy HH:MM",
    US "mm/dd/yyyy hh:mm AM" and Unix epoch seconds.
  * like_count as "1.2k", "N/A", "null", "-" or empty.
  * Mojibake: UTF-8 bytes decoded as cp1252 ("SchlafstÃ¶rung").
  * HTML entities (&amp; &quot; &#39;) and <br> tags, line breaks inside
    the text, leading/trailing/double spaces.
  * Empty, whitespace-only, "[deleted]" and "[removed]" comments.
  * E-mail addresses and phone numbers inside the text (personal data that
    must not be sent to an LLM or shown in a report as is).
  * About 30 comments point to two posts that are missing from posts.csv.
    18 belong to a post that arrives later in delivery 2; 12 belong to a
    post that never arrives.
  * A few comments already have edited_at filled.

Comment content covers every topic (effect, side_effect, price_availability,
usage_question, other, spam) and the hard cases for side-effect detection:
  * side effect with positive sentiment ("leichtes Brennen ... trotzdem 5 Sterne")
  * side effect in someone else (a child, a grandmother, a father)
  * uncertain cause ("kann das davon kommen?")
  * rebound after stopping ("nach dem Absetzen ... schlimmer als vorher")
  * accidental overdose ("aus Versehen 3 Tabletten genommen")
  * "Keine Nebenwirkungen" (no side effect, must NOT be flagged) and the trap
    "Keine Nebenwirkungen, außer dass ..." (must be flagged)

delivery_2 (a different export tool)
  * All four files: semicolon-separated, UTF-8 with BOM, columns renamed and
    reordered:
      products   product_name;id;indication;ingredient;manufacturer
      campaigns  id;name;product;platform;budget;starts;ends
      posts      id;campaign;posted_on;platform;text;reactions;shares
      comments   id;author;post_ref;posted_on;message;reactions;modified_on
  * About 1,000 comments we already have, text unchanged.
  * 80 edited comments: same ID, new text, modified_on (edited_at) filled.
    25 edits add a side effect, 15 remove one, 12 only change whitespace,
    28 fix a typo or add a harmless follow-up.
  * About 550 new comments.
  * One new campaign (CMP-009) with new posts, the late post that delivery 1
    comments already pointed to, one changed campaign (end date extended)
    and one changed post (higher like count).
  * A few exact duplicate rows again.

labelled_sample.csv
  * 20 comments from delivery 1 with topic, sentiment and side_effect_flag,
    picked so the hard cases above are included.
"""
from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

# --------------------------------------------------------------------------
# Master data
# --------------------------------------------------------------------------

CAMPAIGNS_D1 = [
    # id, product, name, channel, start, end, budget (EUR)
    ("CMP-001", "P001", "Endlich durchschlafen", "Instagram", "2026-01-12", "2026-02-28", 18000),
    ("CMP-002", "P001", "Sleep Better Week", "Facebook", "2026-03-02", "2026-03-09", 6500),
    ("CMP-003", "P001", "#Schlafroutine", "TikTok", "2026-04-01", "2026-05-15", 12500),
    ("CMP-004", "P002", "Feuer im Bauch? Nicht mehr.", "Facebook", "2026-01-20", "2026-03-20", 15000),
    ("CMP-005", "P002", "Weihnachtsessen ohne Sodbrennen", "Instagram", "2025-12-01", "2025-12-31", 9800),
    ("CMP-006", "P003", "Kratzfrei durch den Winter", "Instagram", "2026-01-05", "2026-02-15", 14000),
    ("CMP-007", "P003", "Skin Calm Challenge", "TikTok", "2026-02-20", "2026-04-10", 21000),
    ("CMP-008", "P003", "Ekzem-Fakten", "Facebook", "2026-03-15", "2026-04-30", 7500),
]
CAMPAIGN_D2_NEW = ("CMP-009", "P002", "Ostern geniessen", "Instagram", "2026-03-25", "2026-04-20", 11000)

CHANNEL_SPELLINGS = {
    "Instagram": ["Instagram", "instagram", "IG", "Insta", " Instagram "],
    "Facebook": ["Facebook", "facebook", "FB", "Facebook "],
    "TikTok": ["TikTok", "tiktok", "Tik Tok", "TIKTOK"],
}
# Fixed spellings for some campaigns so every variant shows up at least once.
FORCED_CHANNEL = {"CMP-001": "IG", "CMP-002": "FB", "CMP-005": "Insta", "CMP-007": "Tik Tok"}
FORCED_MONEY = {"CMP-001": "de", "CMP-003": "k", "CMP-005": "float", "CMP-002": "plain"}
FORCED_PRODUCT_REF = {"CMP-002": "p001"}
FORCED_CAMPAIGN_ID = {"CMP-003": "cmp-003"}
DATE_ONLY_STYLES = ["iso_date", "german_date", "us_date", "epoch"]

CAPTIONS = {
    "P001": [
        "Endlich wieder durchschlafen? Calmeryn Night hilft beim Einschlafen. 🌙",
        "Sleepless nights? Meet Calmeryn Night.",
        "3 Tipps für eine bessere Schlafroutine + Calmeryn Night",
        "Wie schlaft ihr eigentlich vor wichtigen Terminen?",
        "Calmeryn Night: rezeptfrei in deiner Apotheke.",
        "Sleep Better Week: share your bedtime ritual!",
        "Schäfchen zählen war gestern 🐑",
    ],
    "P002": [
        "Sodbrennen nach dem Essen? Gastrelle wirkt schnell.",
        "Feuer im Bauch? Nicht mit Gastrelle. 🔥",
        "Heartburn after a big dinner? Gastrelle can help.",
        "Was esst ihr an Weihnachten? Wir hätten da einen Tipp ...",
        "Gastrelle: eine Kapsel, 24 Stunden Ruhe.",
        "Kennt ihr das saure Aufstoßen nach dem Kaffee?",
        "Frohe Festtage, ohne Sodbrennen!",
    ],
    "P003": [
        "Juckreiz im Winter? Dermolyx beruhigt gereizte Haut.",
        "Skin Calm Challenge: 7 Tage, 1 Creme. Seid ihr dabei?",
        "Ekzem-Fakt #1: Kratzen macht es schlimmer.",
        "Dry, itchy patches? Try Dermolyx.",
        "Dermolyx: mit Hydrocortison, rezeptfrei.",
        "Ekzem-Fakt #2: Feuchtigkeit ist alles.",
        "Wie pflegt ihr eure Haut bei Kälte?",
    ],
}

PRODUCT_NAMES = {"P001": "Calmeryn", "P002": "Gastrelle", "P003": "Dermolyx"}

# --------------------------------------------------------------------------
# Comment templates: (text, topic, sentiment, side_effect_flag).
# {p} is replaced with a product nickname.
# --------------------------------------------------------------------------

T = tuple[str, str, str, bool]

# Hard cases, referenced by the labelled sample so they are sure to be in it.
H_POSITIVE_SE_1 = "Wirkt super, nur am nächsten Morgen bin ich total benommen 😅"
H_POSITIVE_SE_2 = "Kurz ein leichtes Brennen, dann super. Trotzdem 5 Sterne"
H_OTHER_PERSON_1 = "Meine Oma hat davon Herzrasen bekommen, sie nimmt es nicht mehr"
H_OTHER_PERSON_2 = "Mein Sohn (4) hat danach rote Flecken bekommen"
H_UNCERTAIN = "Kribbeln in den Händen, kann das von {p} kommen?"
H_REBOUND = "Nach dem Absetzen kam das Sodbrennen doppelt so schlimm zurück"
H_OVERDOSE = "Hab aus Versehen 3 Tabletten genommen und war den ganzen Tag weg"
H_NO_SE = "Keine Nebenwirkungen bei mir, alles gut 😊"
H_NO_SE_EXCEPT = "Keine Nebenwirkungen, außer dass ich morgens total müde bin"
HARD_CASES = [H_POSITIVE_SE_1, H_POSITIVE_SE_2, H_OTHER_PERSON_1, H_OTHER_PERSON_2, H_UNCERTAIN,
              H_REBOUND, H_OVERDOSE, H_NO_SE, H_NO_SE_EXCEPT]

GENERIC_EFFECT: list[T] = [
    ("Hilft mir richtig gut 👍", "effect", "positive", False),
    ("Bei mir wirkt {p} super, kann ich nur empfehlen", "effect", "positive", False),
    ("Works great for me, thank you!", "effect", "positive", False),
    ("Nimm ich schon seit Monaten, top Produkt", "effect", "positive", False),
    ("Hat bei mir leider gar nichts gebracht", "effect", "negative", False),
    ("Didn't do anything for me tbh", "effect", "negative", False),
    ("Wirkt, aber erst nach ner Stunde oder so", "effect", "neutral", False),
    (H_NO_SE, "effect", "positive", False),
    ("No side effects so far, really happy with it", "effect", "positive", False),
    ("{p} ist das Einzige, was bei mir wirklich hilft", "effect", "positive", False),
    ("Mal gut, mal weniger gut. Schwer zu sagen", "effect", "neutral", False),
    ("Totaler Reinfall, Geld rausgeworfen", "effect", "negative", False),
]

EFFECT: dict[str, list[T]] = {
    "P001": [
        ("Endlich schlafe ich wieder durch 😴", "effect", "positive", False),
        ("Schlafe innerhalb von 20 Minuten ein, Wahnsinn", "effect", "positive", False),
        ("Finally sleeping through the night again!", "effect", "positive", False),
        ("Ich wache trotzdem um 3 Uhr auf, bringt nix", "effect", "negative", False),
        ("Helps me fall asleep but I still wake up at 4am", "effect", "neutral", False),
        ("Seit {p} bin ich morgens endlich ausgeschlafen", "effect", "positive", False),
    ],
    "P002": [
        ("Sodbrennen ist nach 30 Minuten weg, super", "effect", "positive", False),
        ("Heartburn gone in half an hour, lifesaver", "effect", "positive", False),
        ("Hilft bei mir nur so halb, das Brennen kommt wieder", "effect", "negative", False),
        ("Endlich wieder Kaffee trinken ohne Reue ☕", "effect", "positive", False),
        ("Nach dem Weihnachtsessen hat {p} mich gerettet 🎄", "effect", "positive", False),
    ],
    "P003": [
        ("Der Juckreiz war nach zwei Tagen weg!", "effect", "positive", False),
        ("My eczema patches cleared up within a week", "effect", "positive", False),
        ("Hilft gegen das Jucken, aber die Stellen bleiben rot", "effect", "neutral", False),
        ("Hat bei meinem Ekzem gar nichts gemacht", "effect", "negative", False),
        ("Endlich kann ich nachts schlafen ohne mich blutig zu kratzen", "effect", "positive", False),
    ],
}

SIDE_EFFECT: dict[str, list[T]] = {
    "P001": [
        (H_POSITIVE_SE_1, "side_effect", "positive", True),
        (H_NO_SE_EXCEPT, "side_effect", "neutral", True),
        ("Bin den ganzen nächsten Tag wie im Nebel. Normal??", "side_effect", "negative", True),
        ("Felt groggy and dizzy all the next day", "side_effect", "negative", True),
        ("Ich hab davon so einen trockenen Mund bekommen", "side_effect", "negative", True),
        ("Had really weird nightmares after taking it", "side_effect", "negative", True),
        ("Mir war nach der Einnahme richtig übel", "side_effect", "negative", True),
        (H_OTHER_PERSON_1, "side_effect", "negative", True),
        ("Kann kaum Wasser lassen seit ich das nehme, kann das davon kommen?", "side_effect", "negative", True),
        ("I fell asleep at the wheel the morning after. Scary.", "side_effect", "negative", True),
        ("Hab Kopfschmerzen am Morgen danach, sonst ok", "side_effect", "neutral", True),
        ("Verschwommen sehen am nächsten Morgen, ist das bekannt?", "side_effect", "negative", True),
        (H_OVERDOSE, "side_effect", "negative", True),
        ("Nach dem Absetzen kann ich gar nicht mehr schlafen, schlimmer als vorher", "side_effect", "negative", True),
        ("My teenage son took two by mistake and was confused all morning", "side_effect", "negative", True),
    ],
    "P002": [
        ("Seit {p} hab ich ständig Durchfall", "side_effect", "negative", True),
        ("Got a pounding headache every time I take it", "side_effect", "negative", True),
        ("Mir ist davon übel geworden, hab aufgehört", "side_effect", "negative", True),
        ("Hilft gut gegen Sodbrennen aber ich hab Bauchkrämpfe", "side_effect", "neutral", True),
        (H_REBOUND, "side_effect", "negative", True),
        ("Ich hab Blähungen ohne Ende seit der Einnahme", "side_effect", "negative", True),
        ("My dad got really bad muscle cramps, doctor said maybe the omeprazole", "side_effect", "negative", True),
        ("Komischer metallischer Geschmack im Mund seit ein paar Tagen", "side_effect", "negative", True),
        (H_UNCERTAIN, "side_effect", "negative", True),
        ("Works, but I feel dizzy for an hour after", "side_effect", "neutral", True),
        ("Hab einen Hautausschlag bekommen, keine Ahnung ob davon", "side_effect", "negative", True),
        ("Aus Versehen 4 Kapseln an einem Tag genommen, jetzt Bauchschmerzen", "side_effect", "negative", True),
        ("Super gegen Sodbrennen, nur der leichte Durchfall nervt. Trotzdem top!", "side_effect", "positive", True),
    ],
    "P003": [
        ("Brennt wie Feuer nach dem Auftragen 🔥", "side_effect", "negative", True),
        ("Meine Haut ist an der Stelle ganz dünn geworden", "side_effect", "negative", True),
        ("Got a red itchy rash where I applied it, worse than before", "side_effect", "negative", True),
        ("Hilft gegen Juckreiz aber ich krieg Pickel davon", "side_effect", "neutral", True),
        (H_OTHER_PERSON_2, "side_effect", "negative", True),
        ("Skin got really dry and started peeling", "side_effect", "negative", True),
        ("Nach dem Absetzen war das Ekzem schlimmer als vorher", "side_effect", "negative", True),
        ("Die Stelle ist jetzt heller als die restliche Haut, ist das normal?", "side_effect", "negative", True),
        (H_POSITIVE_SE_2, "side_effect", "positive", True),
        ("Hab es im Gesicht benutzt, jetzt hab ich so kleine rote Pusteln um den Mund", "side_effect", "negative", True),
        ("Rote Pünktchen auf dem Arm, kann das davon kommen?", "side_effect", "negative", True),
        ("Meine Kleine hat die Tube erwischt und was gegessen, sie hat danach gebrochen", "side_effect", "negative", True),
    ],
}

PRICE: list[T] = [
    ("Viel zu teuer für so ne kleine Packung", "price_availability", "negative", False),
    ("Way too expensive for what it is", "price_availability", "negative", False),
    ("Gibt's das auch in größeren Packungen?", "price_availability", "neutral", False),
    ("Bei dm nicht gefunden, wo kann man das kaufen?", "price_availability", "neutral", False),
    ("Meine Apotheke hat es nicht vorrätig 😩", "price_availability", "negative", False),
    ("Online bei der Versandapotheke 3 Euro günstiger", "price_availability", "neutral", False),
    ("Is this available in Austria too?", "price_availability", "neutral", False),
    ("Preis ist fair, kaufe ich wieder", "price_availability", "positive", False),
    ("Seit Wochen überall ausverkauft, was ist los?", "price_availability", "negative", False),
    ("Gibt es Rabattcodes? 😅", "price_availability", "neutral", False),
]

USAGE: dict[str, list[T]] = {
    "P001": [
        ("Kann man das mit Alkohol nehmen?", "usage_question", "neutral", False),
        ("Wie lange vorm Schlafen sollte man das nehmen?", "usage_question", "neutral", False),
        ("Can I take this every night or is it only short term?", "usage_question", "neutral", False),
        ("Darf ich das in der Schwangerschaft nehmen?", "usage_question", "neutral", False),
        ("Ab welchem Alter ist das erlaubt?", "usage_question", "neutral", False),
        ("Kann ich das zusammen mit meinen Blutdrucktabletten nehmen?", "usage_question", "neutral", False),
    ],
    "P002": [
        ("Vor oder nach dem Essen nehmen?", "usage_question", "neutral", False),
        ("How long can I take this without seeing a doctor?", "usage_question", "neutral", False),
        ("Darf man das mit der Pille zusammen nehmen?", "usage_question", "neutral", False),
        ("Kann ich die Kapsel öffnen und ins Essen streuen?", "usage_question", "neutral", False),
        ("Is it safe while breastfeeding?", "usage_question", "neutral", False),
    ],
    "P003": [
        ("Darf man das im Gesicht benutzen?", "usage_question", "neutral", False),
        ("Wie oft am Tag auftragen?", "usage_question", "neutral", False),
        ("Is it ok for kids? My daughter is 3", "usage_question", "neutral", False),
        ("Wie lange darf man das am Stück benutzen?", "usage_question", "neutral", False),
        ("Kann ich danach noch meine normale Creme drauf machen?", "usage_question", "neutral", False),
    ],
}

OTHER: list[T] = [
    ("Schöne Bilder! 😍", "other", "positive", False),
    ("@lena_m guck mal, wär das was für dich?", "other", "neutral", False),
    ("Wer macht eigentlich eure Werbung? Mega 😂", "other", "positive", False),
    ("Lol the music in this ad", "other", "neutral", False),
    ("Schon wieder Werbung in meinem Feed...", "other", "negative", False),
    ("I hate these sponsored posts", "other", "negative", False),
    ("Erster!", "other", "neutral", False),
    ("Who else is watching this at 3am 😅", "other", "neutral", False),
    ("Pharmafirmen wollen doch nur unser Geld", "other", "negative", False),
    ("Danke für die Tipps!", "other", "positive", False),
    ("Wo wurde das Video gedreht?", "other", "neutral", False),
    ("Mein Hund hat das gleiche Kissen 🐶", "other", "neutral", False),
    ("😍😍😍", "other", "positive", False),
    ("👍", "other", "positive", False),
]

SPAM: list[T] = [
    ("💰 Verdiene 500€ am Tag von zuhause! Link in Bio 💰", "spam", "neutral", False),
    ("Check my profile for cheap pills, no prescription needed!!!", "spam", "neutral", False),
    ("Crypto signals 🚀🚀 DM me for 10x gains", "spam", "neutral", False),
    ("Gewinnspiel!! Klick hier: bit.ly/xxgewinn", "spam", "neutral", False),
    ("Follow for follow? 🙏", "spam", "neutral", False),
    ("Hot singles in your area 👉 www.d4ting-n0w.biz", "spam", "neutral", False),
    ("Buy followers cheap at www.instaboost-fast.biz", "spam", "neutral", False),
]

# Small add-ons to create variety without changing the meaning
PREFIXES = ["", "", "", "", "Ehrlich gesagt: ", "Hmm. ", "Also ", "Update: ", "Ok so ", "Kurze Frage: "]
SUFFIXES = ["", "", "", "", " 🙂", " !!", " 🙏", " lg", " xD", "...", " 💯", " (sorry für die Rechtschreibung)"]

AUTHORS_FIRST = ["anna", "lukas", "mia", "jonas", "lea", "finn", "emma", "paul", "sophie", "noah", "marie",
                 "felix", "laura", "ben", "julia", "tim", "sarah", "max", "nina", "leon", "kathi", "chris",
                 "mo", "elif", "deniz", "olga", "piotr", "jess", "tom", "kate"]
AUTHORS_SUFFIX = ["", "_", ".", "_x", "93", "_official", "1987", "_muc", "_hh", ".berlin", "_k", "2000", "xo"]


@dataclass
class Comment: # what this does is it holds one fictional comment with its true labels (topic, sentiment, side-effect flag), so the labelled sample and the edits in delivery 2 can be generated from it.
    comment_id: str
    post_id: str
    author: str
    text: str            # clean text, as the user wrote it
    created: datetime
    likes: int
    topic: str
    sentiment: str
    flag: bool
    template: str = ""   # template the text was built from (for picking the labelled sample)
    edited_at: datetime | None = None
    raw_text: str = ""   # text exactly as written to delivery 1 (with export noise)


# --------------------------------------------------------------------------
# Messy formatting helpers
# --------------------------------------------------------------------------

def mojibake(text: str) -> str: # what this does is it breaks a text on purpose the way a bad export does: UTF-8 bytes read as cp1252 ('ü' -> 'Ã¼').
    """Simulate UTF-8 bytes being decoded as cp1252 by an export tool."""
    try:
        return text.encode("utf-8").decode("cp1252")
    except UnicodeDecodeError:
        return text.encode("utf-8").decode("latin-1")


def messy_date(rng: random.Random, dt: datetime, with_time: bool = True, style: str | None = None) -> str: # what this does is it writes a date in one of several formats (ISO, German, US, Unix epoch), either picked at random or forced by 'style'.
    if style is None:
        if with_time:
            style = rng.choices(["iso_z", "iso_space", "german", "epoch", "us"], [50, 20, 18, 7, 5])[0]
        else:
            style = rng.choice(["iso_date", "german_date", "us_date", "iso_date"])
    formats = {
        "iso_z": "%Y-%m-%dT%H:%M:%SZ",
        "iso_space": "%Y-%m-%d %H:%M:%S",
        "german": "%d.%m.%Y %H:%M",
        "us": "%m/%d/%Y %I:%M %p",
        "iso_date": "%Y-%m-%d",
        "german_date": "%d.%m.%Y",
        "us_date": "%m/%d/%Y",
    }
    if style == "epoch":
        aware = dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        return str(int(aware.timestamp()))
    return dt.strftime(formats[style])


def messy_count(rng: random.Random, n: int) -> str: # what this does is it writes a like/share count the way exports do: sometimes empty, 'N/A' or '-', big numbers shortened like '1.2k'.
    r = rng.random()
    if r < 0.03:
        return ""
    if r < 0.05:
        return rng.choice(["N/A", "null", "-"])
    if n >= 1000 and r < 0.6:
        return f"{n / 1000:.1f}k".replace(".0k", "k")
    return str(n)


def messy_money(rng: random.Random, eur: int, style: str | None = None) -> str: # what this does is it writes a budget in one of several formats: '18.000,00 €', '9800.0', '12,5k' or a plain number.
    style = style or rng.choice(["de", "plain", "float", "k"])
    if style == "de":  # 18.000,00 €
        return f"{eur:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")
    if style == "float":
        return f"{eur:.1f}"
    if style == "k" and eur % 500 == 0:  # 12,5k
        return f"{eur / 1000:g}k".replace(".", ",")
    return str(eur)


def messy_text(rng: random.Random, text: str) -> str: # what this does is it adds export noise to a clean text: mojibake, HTML entities and <br>, extra spaces or a line break.
    """Add export noise to a clean text: mojibake, entities, line breaks, spaces."""
    r = rng.random()
    if r < 0.025:
        text = mojibake(text)
    elif r < 0.05:
        text = text.replace("&", "&amp;").replace("'", "&#39;").replace('"', "&quot;")
        text = text.replace(", ", ",<br>", 1) if ", " in text else text + "<br>"
    elif r < 0.09:
        text = "  " + text.replace(" ", "  ", 1) + " \n"
    elif r < 0.11:
        text = text.replace(" ", "\n", 1)
    return text


# --------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------

def nickname(rng: random.Random, product_id: str) -> str: # what this does is it picks how the commenter refers to the product (its name, lower-case, upper-case, 'das Zeug', 'es').
    base = PRODUCT_NAMES[product_id]
    return rng.choice([base, base, base.lower(), "das Zeug", "es", base.upper()])


def pick_template(rng: random.Random, product_id: str) -> T: # what this does is it picks a comment template for a product, weighted so every topic (effect, side effect, price, usage, other, spam) appears in a realistic share.
    bucket = rng.choices(
        ["effect", "generic", "side_effect", "price", "usage", "other", "spam"],
        [22, 8, 17, 11, 14, 21, 7],
    )[0]
    pool = {
        "effect": EFFECT[product_id],
        "generic": GENERIC_EFFECT,
        "side_effect": SIDE_EFFECT[product_id],
        "price": PRICE,
        "usage": USAGE[product_id],
        "other": OTHER,
        "spam": SPAM,
    }[bucket]
    return rng.choice(pool)


def render(rng: random.Random, template: T, product_id: str) -> str: # what this does is it fills a template with a product nickname and adds a random prefix/suffix so comments don't all look identical.
    text, topic, *_ = template
    text = text.replace("{p}", nickname(rng, product_id))
    if topic != "spam" and len(text) > 3:
        prefix = rng.choice(PREFIXES)
        if prefix == "Kurze Frage: " and topic != "usage_question":
            prefix = ""
        text = prefix + text + rng.choice(SUFFIXES)
    return text


def author(rng: random.Random) -> str: # what this does is it makes up a random user handle like 'lea_muc42'.
    return rng.choice(AUTHORS_FIRST) + rng.choice(AUTHORS_SUFFIX) + (str(rng.randint(1, 99)) if rng.random() < 0.3 else "")


def make_posts(rng: random.Random, campaigns, start_index: int, per_campaign: tuple[int, int]): # what this does is it creates the posts for each campaign with a random publish time inside the campaign period, a caption, likes and shares.
    posts = []
    idx = start_index
    for cid, pid, _name, channel, start, end, _budget in campaigns:
        s = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        e = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
        for _ in range(rng.randint(*per_campaign)):
            published = s + timedelta(seconds=rng.randint(0, int((e - s).total_seconds())))
            posts.append({
                "post_id": f"PST-{idx:04d}",
                "campaign_id": cid,
                "product_id": pid,
                "channel": channel,
                "published": published.replace(minute=0, second=0),
                "caption": rng.choice(CAPTIONS[pid]),
                "likes": rng.randint(40, 9000),
                "shares": rng.randint(0, 400),
            })
            idx += 1
    return posts, idx


def make_comment(rng: random.Random, cid_num: int, post: dict, template: T | None = None) -> Comment: # what this does is it creates one comment on a post: picks a template, writes the text, and sets a creation time and like count.
    template = template or pick_template(rng, post["product_id"])
    created = post["published"] + timedelta(minutes=rng.randint(3, 60 * 24 * 14))
    return Comment(
        comment_id=f"CMT-{cid_num:06d}",
        post_id=post["post_id"],
        author=author(rng),
        text=render(rng, template, post["product_id"]),
        created=created,
        likes=int(rng.paretovariate(1.3)) - 1 if rng.random() < 0.97 else rng.randint(1000, 4000),
        topic=template[1],
        sentiment=template[2],
        flag=template[3],
        template=template[0],
    )


def write_csv(path: Path, header: list[str], rows: list[list], delimiter: str = ",", bom: bool = False): # what this does is it writes rows to a CSV file, with a chosen delimiter and optionally a UTF-8 BOM.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig" if bom else "utf-8") as f:
        w = csv.writer(f, delimiter=delimiter, quoting=csv.QUOTE_MINIMAL)
        w.writerow(header)
        w.writerows(rows)


def product_rows() -> list[list]: # what this does is it returns the 3 product rows, with the deliberate whitespace and casing problems.
    # product_id, product_name, active_ingredient, indication, brand_owner
    return [
        ["P001", "Calmeryn Night", "Doxylamine succinate", "Sleep aid", "Halvoria Pharma GmbH"],
        [" P002", " Gastrelle ", "omeprazole ", "Heartburn relief", "Halvoria Pharma GmbH"],
        ["P003", "DERMOLYX", "Hydrocortisone", "Itch & eczema cream", "Halvoria Pharma"],
    ]


def campaign_rows(rng: random.Random, campaigns, force: bool = True) -> list[list]: # what this does is it turns campaigns into CSV rows with messy IDs, channel spellings, date formats and budgets (some forced so every variant appears).
    """campaign_id, product_id, name, channel, start, end, budget (canonical order)."""
    rows = []
    for i, (cid, pid, name, channel, start, end, budget) in enumerate(campaigns):
        s = datetime.fromisoformat(start)
        e = datetime.fromisoformat(end)
        # Cycle date styles so ISO, German, US and epoch all appear.
        start_style = DATE_ONLY_STYLES[i % 4] if force else None
        end_style = DATE_ONLY_STYLES[(i + 1) % 4] if force else None
        rows.append([
            FORCED_CAMPAIGN_ID.get(cid, cid) if force else cid,
            FORCED_PRODUCT_REF.get(cid, pid) if force else pid,
            name if rng.random() > 0.2 else f"  {name} ",
            FORCED_CHANNEL.get(cid) if force and cid in FORCED_CHANNEL else rng.choice(CHANNEL_SPELLINGS[channel]),
            messy_date(rng, s, with_time=False, style=start_style),
            messy_date(rng, e, with_time=False, style=end_style),
            messy_money(rng, budget, FORCED_MONEY.get(cid) if force else None),
        ])
    return rows


def post_rows(rng: random.Random, posts, force: bool = True) -> list[list]: # what this does is it turns posts into CSV rows with messy IDs, channel spellings, dates, captions and counts.
    """post_id, campaign_id, channel, published, caption, likes, shares (canonical order)."""
    rows = []
    styles = ["iso_z", "iso_space", "german", "us", "epoch"]
    for i, p in enumerate(posts):
        pid = p["post_id"]
        if (force and pid == "PST-0012") or rng.random() < 0.08:
            pid = pid.lower()
        rows.append([
            pid, p["campaign_id"], rng.choice(CHANNEL_SPELLINGS[p["channel"]]),
            messy_date(rng, p["published"], style=styles[i] if force and i < len(styles) else None),
            messy_text(rng, p["caption"]),
            messy_count(rng, p["likes"]), messy_count(rng, p["shares"]),
        ])
    return rows


def comment_row(rng: random.Random, c: Comment, text: str | None = None) -> list: # what this does is it turns a comment into a CSV row with a messy post reference, text, date and like count.
    """comment_id, post_id, author, text, created, likes, edited_at (canonical order)."""
    post_ref = c.post_id
    r = rng.random()
    if r < 0.02:
        post_ref = "PST-" + str(int(c.post_id.split("-")[1]))  # "PST-12"
    elif r < 0.04:
        post_ref = f" {c.post_id.lower()} "                    # " pst-0012 "
    return [
        c.comment_id,
        post_ref,
        c.author,
        messy_text(rng, c.text) if text is None else text,
        messy_date(rng, c.created),
        messy_count(rng, c.likes),
        messy_date(rng, c.edited_at) if c.edited_at else "",
    ]


# --------------------------------------------------------------------------
# Delivery 2 edits
# --------------------------------------------------------------------------

ADD_SIDE_EFFECT = [
    " EDIT: nach einer Woche hab ich jetzt ständig Kopfschmerzen",
    " Edit: I've started getting a rash, stopping now",
    " EDIT: mir ist seit gestern schwindelig, kann das davon kommen?",
    " Nachtrag: hab jetzt Magenkrämpfe bekommen",
    " Update: my daughter used it too and now has red spots",
]
REMOVE_SIDE_EFFECT = [
    "Hat sich erledigt, war wohl doch was anderes. Alles gut!",
    "Nevermind, all good now",
    "[Kommentar bearbeitet] Danke für die Antworten!",
    "Ok vergesst was ich geschrieben hab, lag am Essen. Keine Nebenwirkungen.",
]
FOLLOW_UPS = [" (nach 2 Wochen immer noch so)", " Edit: Rechtschreibung", " – update: still the same"]


def apply_edit(rng: random.Random, c: Comment, kind: str) -> tuple[str, str, str, bool]: # what this does is it creates the edited version of a comment for delivery 2: adds a side effect, removes one, changes only whitespace, fixes a typo or adds a follow-up. Returns the new text and new labels.
    """Return (new_text, topic, sentiment, flag) for one edit kind."""
    if kind == "adds_side_effect":
        return c.text + rng.choice(ADD_SIDE_EFFECT), "side_effect", "negative", True
    if kind == "removes_side_effect":
        return rng.choice(REMOVE_SIDE_EFFECT), "other", "positive", False
    if kind == "whitespace":
        return "  " + c.text.replace(" ", "  ", 1) + "  ", c.topic, c.sentiment, c.flag
    if kind == "followup":
        return c.text + rng.choice(FOLLOW_UPS), c.topic, c.sentiment, c.flag
    # typo fix
    new = c.text.replace("ss", "ß", 1) if "ss" in c.text else c.text + "."
    return new, c.topic, c.sentiment, c.flag


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> None: # what this does is it generates everything: delivery 1, the labelled sample and delivery 2, and prints a short summary.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="output folder (default: data)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)

    # ---------------- delivery 1 ----------------
    posts_d1, next_post = make_posts(rng, CAMPAIGNS_D1, 1, (6, 8))
    # Two posts are referenced by comments but missing from the posts export.
    late_post = {"post_id": f"PST-{next_post:04d}", "campaign_id": "CMP-007", "product_id": "P003", "channel": "TikTok",
                 "published": datetime(2026, 3, 18, 17, tzinfo=timezone.utc), "caption": "Skin Calm Challenge Tag 5! 🧴",
                 "likes": 2300, "shares": 120}
    lost_post = {"post_id": f"PST-{next_post + 1:04d}", "campaign_id": None, "product_id": "P001", "channel": "Instagram",
                 "published": datetime(2026, 2, 2, 20, tzinfo=timezone.utc), "caption": "", "likes": 0, "shares": 0}
    next_post += 2

    comments: list[Comment] = []
    n = 1
    target_unique = 3060
    weights = [rng.uniform(0.4, 3.0) for _ in posts_d1]  # some posts get more attention than others
    while len(comments) < target_unique - 30:
        post = rng.choices(posts_d1, weights)[0]
        comments.append(make_comment(rng, n, post))
        n += 1
    for _ in range(18):
        comments.append(make_comment(rng, n, late_post))
        n += 1
    for _ in range(12):
        comments.append(make_comment(rng, n, lost_post))
        n += 1
    rng.shuffle(comments)

    # Make sure every hard case exists at least twice on a post of the right product.
    by_product = {"P001": [], "P002": [], "P003": []}
    post_product = {p["post_id"]: p["product_id"] for p in posts_d1}
    for c in comments:
        if c.post_id in post_product:
            by_product[post_product[c.post_id]].append(c)
    templates_by_text = {t[0]: (pid, t) for pid, ts in SIDE_EFFECT.items() for t in ts}
    templates_by_text.update({t[0]: ("P001", t) for t in GENERIC_EFFECT})
    reserved: set[str] = set()
    for hard in HARD_CASES:
        pid, tpl = templates_by_text[hard]
        for c in rng.sample([c for c in by_product[pid] if c.comment_id not in reserved], 2):
            c.text = render(rng, tpl, pid)
            c.topic, c.sentiment, c.flag, c.template = tpl[1], tpl[2], tpl[3], tpl[0]
            reserved.add(c.comment_id)

    # Special cases: empty/deleted, personal data, already edited
    specials = rng.sample([c for c in comments if c.comment_id not in reserved], 60)
    for c in specials[:14]:
        c.text, c.topic, c.sentiment, c.flag = rng.choice(["", "   ", "[deleted]", "[removed]"]), "other", "neutral", False
        c.template = "empty"
    for c in specials[14:24]:
        contact = rng.choice(["anna.k1987@example.com", "+49 151 23456789", "0176-9876543", "j.becker@example.de"])
        c.text = rng.choice([
            f"Hatte nach der Einnahme starken Schwindel. Bitte meldet euch: {contact}",
            f"Wer hat Erfahrung damit? Schreibt mir gern: {contact}",
            f"Got heart palpitations after the second dose, please contact me {contact}",
        ])
        c.flag = "Schwindel" in c.text or "palpitations" in c.text
        c.topic = "side_effect" if c.flag else "usage_question"
        c.sentiment = "negative" if c.flag else "neutral"
        c.template = "pii"
    for c in specials[24:32]:  # a few comments already edited in delivery 1
        c.edited_at = c.created + timedelta(hours=rng.randint(1, 48))

    rows = []
    for c in comments:
        row = comment_row(rng, c)
        c.raw_text = row[3]
        rows.append(row)
    # exact duplicate rows
    rows += [list(r) for r in rng.sample(rows, 30)]
    # same comment exported twice with a newer like count
    for r in rng.sample(rows[:3000], 10):
        r2 = list(r)
        r2[5] = str((int(r[5]) if r[5].isdigit() else 0) + rng.randint(1, 20))
        rows.append(r2)
    rng.shuffle(rows)

    d1 = out / "delivery_1"
    prod = product_rows()
    prod.append(list(prod[2]))  # duplicated product row
    write_csv(d1 / "products.csv", ["product_id", "product_name", "active_ingredient", "indication", "brand_owner"], prod)
    write_csv(d1 / "campaigns.csv", ["campaign_id", "product_id", "campaign_name", "channel", "start_date", "end_date", "budget_eur"],
              campaign_rows(rng, CAMPAIGNS_D1))
    prow = post_rows(rng, posts_d1)
    prow.append(list(prow[5]))  # duplicated post row
    write_csv(d1 / "posts.csv", ["post_id", "campaign_id", "platform", "published_at", "caption", "likes", "shares"], prow)
    write_csv(d1 / "comments.csv", ["comment_id", "post_id", "author_handle", "comment_text", "created_at", "like_count", "edited_at"], rows)

    # ---------------- labelled sample (from delivery 1) ----------------
    # Clean, readable comments only (no export noise, not empty, no personal data).
    candidates = [c for c in comments
                  if c.raw_text == c.text and c.template not in ("empty", "pii") and c.post_id in post_product]
    sample: list[Comment] = []
    for hard in HARD_CASES:
        sample.append(rng.choice([c for c in candidates if c.template == hard]))
    picked = {c.comment_id for c in sample}
    quota = {"effect": 2, "usage_question": 2, "price_availability": 2, "other": 2, "spam": 2, "side_effect": 1}
    for topic, k in quota.items():
        pool = [c for c in candidates if c.topic == topic and c.comment_id not in picked and c.template not in HARD_CASES]
        sample += rng.sample(pool, k)
    rng.shuffle(sample)
    write_csv(out / "labelled_sample.csv", ["comment_id", "comment_text", "topic", "sentiment", "side_effect_flag"],
              [[c.comment_id, c.text, c.topic, c.sentiment, str(c.flag).lower()] for c in sample])

    # ---------------- delivery 2 ----------------
    changed_campaign = list(CAMPAIGNS_D1[5])
    changed_campaign[5] = "2026-02-28"  # CMP-006 was extended
    posts_new, next_post = make_posts(rng, [CAMPAIGN_D2_NEW], next_post, (6, 7))
    changed_post = dict(rng.choice(posts_d1))
    changed_post["likes"] += 350
    posts_d2 = posts_new + [late_post, changed_post]

    existing = [c for c in comments if c.text.strip() and c.text not in ("[deleted]", "[removed]")]
    unchanged = rng.sample(existing, 1000)
    unchanged_ids = {c.comment_id for c in unchanged}
    edit_pool = [c for c in existing if c.comment_id not in unchanged_ids]
    flagged = [c for c in edit_pool if c.flag]
    not_flagged = [c for c in edit_pool if not c.flag]
    plan = (
        [(c, "removes_side_effect") for c in rng.sample(flagged, 15)]
        + [(c, "adds_side_effect") for c in rng.sample(not_flagged, 25)]
    )
    used = {c.comment_id for c, _ in plan}
    rest = rng.sample([c for c in edit_pool if c.comment_id not in used], 40)
    plan += [(c, "whitespace") for c in rest[:12]]
    plan += [(c, rng.choice(["typo", "followup"])) for c in rest[12:]]

    edited: list[Comment] = []
    for c, kind in plan:
        new_text, topic, sentiment, flag = apply_edit(rng, c, kind)
        edited.append(Comment(
            c.comment_id, c.post_id, c.author, new_text, c.created, c.likes + rng.randint(0, 5),
            topic, sentiment, flag, template=kind,
            edited_at=datetime(2026, 4, 22, tzinfo=timezone.utc) + timedelta(minutes=rng.randint(0, 9000)),
        ))

    new_comments = []
    targets = posts_d1 + posts_new + [late_post]
    w2 = [1.0] * len(posts_d1) + [6.0] * len(posts_new) + [3.0]
    for _ in range(550):
        post = rng.choices(targets, w2)[0]
        new_comments.append(make_comment(rng, n, post))
        n += 1

    rows2 = [comment_row(rng, c, text=c.raw_text) for c in unchanged]   # same text as delivery 1
    rows2 += [comment_row(rng, c) for c in edited + new_comments]
    rows2 += [list(r) for r in rng.sample(rows2, 10)]                   # exact duplicates
    rng.shuffle(rows2)

    # Different export tool: other column names and order, semicolons, BOM.
    d2 = out / "delivery_2"
    write_csv(d2 / "products.csv", ["product_name", "id", "indication", "ingredient", "manufacturer"],
              [[r[1], r[0], r[3], r[2], r[4]] for r in product_rows()], delimiter=";", bom=True)
    camp2 = campaign_rows(rng, [CAMPAIGN_D2_NEW, tuple(changed_campaign)], force=False)
    write_csv(d2 / "campaigns.csv", ["id", "name", "product", "platform", "budget", "starts", "ends"],
              [[r[0], r[2], r[1], r[3], r[6], r[4], r[5]] for r in camp2], delimiter=";", bom=True)
    post2 = post_rows(rng, posts_d2, force=False)
    write_csv(d2 / "posts.csv", ["id", "campaign", "posted_on", "platform", "text", "reactions", "shares"],
              [[r[0], r[1], r[3], r[2], r[4], r[5], r[6]] for r in post2], delimiter=";", bom=True)
    write_csv(d2 / "comments.csv", ["id", "author", "post_ref", "posted_on", "message", "reactions", "modified_on"],
              [[r[0], r[2], r[1], r[4], r[3], r[5], r[6]] for r in rows2], delimiter=";", bom=True)

    kinds = {}
    for _, k in plan:
        kinds[k] = kinds.get(k, 0) + 1
    print(f"delivery_1: {len(posts_d1)} posts, {len(rows)} comment rows ({len(comments)} unique ids)")
    print(f"delivery_2: {len(posts_d2)} posts, {len(rows2)} comment rows "
          f"({len(unchanged)} unchanged, {len(edited)} edited {kinds}, {len(new_comments)} new)")
    print(f"labelled_sample: {len(sample)} rows")


if __name__ == "__main__":
    main()
