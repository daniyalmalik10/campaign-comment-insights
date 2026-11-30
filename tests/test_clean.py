from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from insights import clean as C

UTC = timezone.utc


# ---------------------------------------------------------------- IDs

@pytest.mark.parametrize("raw, kind, expected", [
    ("PST-12", "post", "PST-0012"),
    (" pst-0012 ", "post", "PST-0012"),
    ("PST-0012", "post", "PST-0012"),
    ("p001", "product", "P001"),
    (" P002", "product", "P002"),
    ("cmp-003", "campaign", "CMP-003"),
    ("CMT-37", "comment", "CMT-000037"),
    ("12", "post", "PST-0012"),
])
def test_clean_id_canonical(raw, kind, expected):
    assert C.clean_id(raw, kind)[0] == expected


def test_clean_id_reports_only_changes():
    assert C.clean_id("PST-0012", "post")[1] is None
    assert C.clean_id("PST-12", "post")[1][0] == "id_normalised"


@pytest.mark.parametrize("raw, expected", [(" xyz-1 ", "XYZ-1"), ("abc", "ABC"), ("pst-12a", "PST-12A")])
def test_clean_id_unknown_shape_trimmed_and_upper(raw, expected):
    value, note = C.clean_id(raw, "post")
    assert value == expected
    assert note[0] == "unexpected_id_format"


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_clean_id_missing(raw):
    assert C.clean_id(raw, "post") == (None, ("missing_id", "no ID"))


# ---------------------------------------------------------------- dates

@pytest.mark.parametrize("raw, expected", [
    ("2026-02-18T02:18:00Z", datetime(2026, 2, 18, 2, 18, tzinfo=UTC)),
    ("2026-02-18T03:18:00+01:00", datetime(2026, 2, 18, 2, 18, tzinfo=UTC)),
    ("2026-01-22 20:00:00", datetime(2026, 1, 22, 20, 0, tzinfo=UTC)),       # no zone = UTC
    ("16.02.2026 22:00", datetime(2026, 2, 16, 22, 0, tzinfo=UTC)),          # dots = German
    ("16.02.2026 22:00:05", datetime(2026, 2, 16, 22, 0, 5, tzinfo=UTC)),
    ("03/09/2026 08:15 PM", datetime(2026, 3, 9, 20, 15, tzinfo=UTC)),       # slashes = US
    ("03/09/2026 20:15", datetime(2026, 3, 9, 20, 15, tzinfo=UTC)),
    ("1770072780", datetime(2026, 2, 2, 22, 53, tzinfo=UTC)),                # 10-digit epoch
    ("999999999", datetime(2001, 9, 9, 1, 46, 39, tzinfo=UTC)),              # 9-digit epoch
    ("1770072780000", datetime(2026, 2, 2, 22, 53, tzinfo=UTC)),             # epoch ms
])
def test_parse_datetime_to_utc(raw, expected):
    value, _ = C.parse_datetime(raw)
    assert value == expected
    assert value.tzinfo is not None and value.utcoffset().total_seconds() == 0


def test_parse_datetime_eleven_digit_epoch():
    assert C.parse_datetime("10000000000")[0] == datetime.fromtimestamp(10_000_000_000, tz=UTC)


def test_parse_datetime_notes():
    assert C.parse_datetime("2026-02-18T02:18:00Z")[1] is None
    assert "UTC" in C.parse_datetime("2026-01-22 20:00:00")[1][1]
    assert C.parse_datetime("")[1] is None
    assert C.parse_datetime("N/A") == (None, ("missing_date", "'N/A' treated as empty"))
    assert C.parse_datetime("yesterday") == (None, ("unparseable_date", "could not parse, stored as empty"))


@pytest.mark.parametrize("raw, expected", [
    ("2026-01-12", date(2026, 1, 12)),
    ("28.02.2026", date(2026, 2, 28)),
    ("03/09/2026", date(2026, 3, 9)),
    ("1778803200", date(2026, 5, 15)),
    ("", None),
])
def test_parse_date(raw, expected):
    assert C.parse_date(raw)[0] == expected


def test_as_utc():
    assert C.as_utc(None) is None
    assert C.as_utc(datetime(2026, 1, 1, 12)) == datetime(2026, 1, 1, 12, tzinfo=UTC)


# ---------------------------------------------------------------- counts and money

@pytest.mark.parametrize("raw, expected", [
    ("123", 123), ("0", 0), ("1.2k", 1200), ("1,2k", 1200), ("6k", 6000), ("4.5K", 4500),
    ("1.5M", 1_500_000), ("1.234", 1234), ("1,234", 1234), ("12 345", 12345),
])
def test_parse_count(raw, expected):
    assert C.parse_count(raw)[0] == expected


@pytest.mark.parametrize("raw", ["", "N/A", "n/a", "null", "None", "-", "  ", "lots"])
def test_parse_count_unknown_is_none_never_zero(raw):
    assert C.parse_count(raw)[0] is None


@pytest.mark.parametrize("raw, expected", [
    ("18.000,00 €", Decimal("18000.00")), ("9.800,50 €", Decimal("9800.50")), ("12,5k", Decimal("12500.00")),
    ("9800.0", Decimal("9800.00")), ("6500", Decimal("6500.00")), ("18.000", Decimal("18000.00")),
    ("1,234.50", Decimal("1234.50")), ("", None), ("N/A", None),
])
def test_parse_money(raw, expected):
    assert C.parse_money(raw)[0] == expected


def test_parse_money_unparseable():
    assert C.parse_money("a lot") == (None, ("unparseable_money", "could not parse, stored as empty"))


# ---------------------------------------------------------------- channels and names

@pytest.mark.parametrize("raw, expected", [
    ("IG", "Instagram"), ("Insta", "Instagram"), (" instagram ", "Instagram"), ("Instagram", "Instagram"),
    ("FB", "Facebook"), ("facebook", "Facebook"),
    ("TIKTOK", "TikTok"), ("Tik Tok", "TikTok"), ("tiktok", "TikTok"),
])
def test_clean_channel(raw, expected):
    assert C.clean_channel(raw)[0] == expected


def test_clean_channel_unknown_and_empty():
    assert C.clean_channel(" YouTube ") == ("YouTube", ("unknown_channel", "kept as delivered"))
    assert C.clean_channel("") == (None, None)
    assert C.clean_channel("Instagram")[1] is None


def test_clean_name():
    assert C.clean_name(" Gastrelle ")[0] == "Gastrelle"
    assert C.clean_name("DERMOLYX")[0] == "Dermolyx"
    assert C.clean_name("omeprazole ", capitalise_first=True)[0] == "Omeprazole"
    assert C.clean_name("  ") == (None, None)


# ---------------------------------------------------------------- text

@pytest.mark.parametrize("raw, expected", [
    ("3 Euro gÃ¼nstiger", "3 Euro günstiger"),
    ("grÃ¶ÃŸeren Packungen? ðŸ™‚", "größeren Packungen? 🙂"),       # cp1252
    ("Schöne Bilder! ð\x9f\x98\x8d", "Schöne Bilder! 😍"),          # latin-1 for cp1252's gaps
    ("SchÃ¶ne Bilder! ð\x9f\x98\x8d", "Schöne Bilder! 😍"),
])
def test_fix_mojibake(raw, expected):
    assert C.fix_mojibake(raw) == expected


@pytest.mark.parametrize("text", [
    "Schöne Grüße aus München", "SÃO PAULO", "Café ° 5 €", "plain ascii", "😍😍😍", "",
])
def test_fix_mojibake_leaves_real_text_alone(text):
    assert C.fix_mojibake(text) == text


@pytest.mark.parametrize("raw, expected", [
    ("Ok so Ich wache um 3 Uhr auf,<br>bringt nix !!", "Ok so Ich wache um 3 Uhr auf, bringt nix !!"),
    ("👍<br>", "👍"),
    ("Tom &amp; Jerry &quot;top&quot; it&#39;s", 'Tom & Jerry "top" it\'s'),
    ("a&lt;br&gt;b", "a b"),
    ("a<BR/>b<br />c", "a b c"),
    ("  Update:  Online\n günstiger \n", "Update: Online günstiger"),
    ("a&nbsp;b", "a b"),
    ("Café", "Café"),                                       # NFD -> NFC
    ("gÃ¼nstiger<br>", "günstiger"),
    (None, ""),
])
def test_clean_text(raw, expected):
    assert C.clean_text(raw)[0] == expected


def test_clean_text_notes():
    _, notes = C.clean_text("  gÃ¼nstiger &amp; gut<br> ")
    assert [n[0] for n in notes] == ["mojibake", "html_markup", "whitespace"]
    assert C.clean_text("already clean")[1] == []


def test_text_hash_ignores_whitespace_only_edits():
    a = C.clean_text("Hatte Schwindel  nach der Einnahme")[0]
    b = C.clean_text("  Hatte Schwindel\nnach der   Einnahme \n")[0]
    assert C.text_hash(a) == C.text_hash(b)
    assert C.text_hash("a  b") == C.text_hash("a b")


def test_text_hash_changes_with_real_edits():
    assert C.text_hash("Hatte Schwindel") != C.text_hash("Hatte keinen Schwindel")
    assert len(C.text_hash("x")) == 64


@pytest.mark.parametrize("text, expected", [
    ("", True), ("[deleted]", True), ("[Removed]", True), ("👍", False), ("ok", False),
])
def test_is_empty_text(text, expected):
    assert C.is_empty_text(text) is expected


# ---------------------------------------------------------------- personal data

@pytest.mark.parametrize("raw, expected, kinds", [
    ("Bitte meldet euch: j.becker@example.de", "Bitte meldet euch: [email]", ["email"]),
    ("contact me anna.k1987@example.com", "contact me [email]", ["email"]),
    ("Bitte meldet euch: +49 151 23456789", "Bitte meldet euch: [phone]", ["phone"]),
    ("ruf an 0176-9876543 danke", "ruf an [phone] danke", ["phone"]),
    ("a@b.de oder 0176/9876543", "[email] oder [phone]", ["email", "phone"]),
])
def test_redact_pii(raw, expected, kinds):
    assert C.redact_pii(raw) == (expected, kinds)


@pytest.mark.parametrize("text", [
    "@lena_m guck mal, wär das was für dich?",
    "Seit 08.03.2026 nehme ich 2 Tabletten",
    "Nach 30 Minuten weg, 3 Euro günstiger",
    "0,5 mg reichen",
])
def test_redact_pii_leaves_normal_text(text):
    assert C.redact_pii(text) == (text, [])
