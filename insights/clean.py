"""Pure cleaning functions for single values.

Each parser returns (value, issue) where issue is None when the input was already in the
canonical form, or a short (issue_type, action) pair describing what was done. transform.py turns
these into rows of data_quality_issues.
"""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from zoneinfo import ZoneInfo

Issue = tuple[str, str] | None          # (issue_type, action)

LOCAL_TZ = ZoneInfo("Europe/Berlin")    # naive timestamps come from German campaign exports
NULL_TOKENS = {"", "n/a", "na", "null", "none", "-", "--", "nan"}

# ---------------------------------------------------------------- IDs

ID_FORMATS = {           # kind -> (prefix, digits, separator)
    "product": ("P", 3, ""),
    "campaign": ("CMP", 3, "-"),
    "post": ("PST", 4, "-"),
    "comment": ("CMT", 6, "-"),
}
_ID_RE = re.compile(r"^([A-Za-z]*)[-_ ]?0*(\d+)$")


def clean_id(value: str | None, kind: str) -> tuple[str | None, Issue]:
    """' pst-0012 ', 'PST-12', 'p001', 'cmp-003' -> 'PST-0012', 'P001', 'CMP-003'."""
    if value is None or not value.strip():
        return None, ("missing_id", "no ID")
    prefix, width, sep = ID_FORMATS[kind]
    s = value.strip()
    m = _ID_RE.match(s)
    if not m or (m.group(1) and m.group(1).upper() != prefix):
        return s.upper(), ("unexpected_id_format", "kept as upper-case text")
    canonical = f"{prefix}{sep}{int(m.group(2)):0{width}d}"
    if canonical == value:
        return canonical, None
    return canonical, ("id_normalised", f"normalised to {canonical}")


# ---------------------------------------------------------------- dates

_GERMAN = ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%d.%m.%Y")
_US = ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M", "%m/%d/%Y")


def _try(formats, s):
    for f in formats:
        try:
            return datetime.strptime(s, f)
        except ValueError:
            pass
    return None


def as_utc(dt: datetime | None) -> datetime | None:
    """Aware UTC datetime. Naive values read back from the database are UTC already."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def parse_datetime(value: str | None) -> tuple[datetime | None, Issue]:
    """ISO (with Z / space / date only), German dd.mm.yyyy, US mm/dd/yyyy, Unix epoch -> aware UTC.

    Timestamps without a time zone are read as Europe/Berlin.
    """
    s = (value or "").strip()
    if s.lower() in NULL_TOKENS:
        return None, (None if s == "" else ("missing_date", f"'{s}' treated as empty"))
    if re.fullmatch(r"\d{9,10}", s):
        return datetime.fromtimestamp(int(s), tz=timezone.utc), ("date_format", "Unix epoch seconds (UTC)")
    if re.fullmatch(r"\d{12,13}", s):
        return datetime.fromtimestamp(int(s) / 1000, tz=timezone.utc), ("date_format", "Unix epoch milliseconds (UTC)")
    issue: Issue = None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            issue = ("date_format", "ISO without time zone, read as Europe/Berlin")
    except ValueError:
        if "." in s and (dt := _try(_GERMAN, s)):
            issue = ("date_format", "German dd.mm.yyyy, read as Europe/Berlin")
        elif "/" in s and (dt := _try(_US, s)):
            issue = ("date_format", "US mm/dd/yyyy, read as Europe/Berlin")
        else:
            return None, ("unparseable_date", "could not parse, stored as empty")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=LOCAL_TZ)
    return dt.astimezone(timezone.utc), issue


def parse_date(value: str | None) -> tuple[date | None, Issue]:
    """Date-only fields (campaign start/end). Same formats as parse_datetime."""
    s = (value or "").strip()
    if re.fullmatch(r"\d{9,10}", s):
        return datetime.fromtimestamp(int(s), tz=timezone.utc).date(), ("date_format", "Unix epoch seconds (UTC date)")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return date.fromisoformat(s), None
    dt, issue = parse_datetime(s)
    if dt is None:
        return None, issue
    return dt.astimezone(LOCAL_TZ).date(), issue


# ---------------------------------------------------------------- numbers

def parse_count(value: str | None) -> tuple[int | None, Issue]:
    """'123' -> 123, '1.2k' -> 1200, '' / 'N/A' / 'null' / '-' -> None."""
    s = (value or "").strip()
    if s.lower() in NULL_TOKENS:
        return None, (None if s == "" else ("missing_count", f"'{s}' treated as unknown"))
    if s.isdigit():
        return int(s), None
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*([kKmM])", s)
    if m:
        n = Decimal(m.group(1).replace(",", ".")) * (1000 if m.group(2).lower() == "k" else 1_000_000)
        return int(n), ("shortened_count", f"'{s}' expanded to {int(n)} (rounded by the platform)")
    try:
        return int(float(s.replace(",", "."))), ("count_format", f"'{s}' read as number")
    except ValueError:
        return None, ("unparseable_count", "could not parse, stored as unknown")


def parse_money(value: str | None) -> tuple[Decimal | None, Issue]:
    """'18.000,00 €' -> 18000.00, '12,5k' -> 12500, '9800.0' -> 9800, '6500' -> 6500."""
    s = (value or "").strip()
    if s.lower() in NULL_TOKENS:
        return None, None
    if re.fullmatch(r"\d+", s):
        return Decimal(s).quantize(Decimal("0.01")), None
    t = re.sub(r"(?i)\s|€|eur", "", s)
    mult = 1
    if t[-1:].lower() == "k":
        mult, t = 1000, t[:-1]
    if "," in t and "." in t:                       # last separator is the decimal one
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t:                                  # German decimal comma
        t = t.replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", t):     # 18.000 = German thousands
        t = t.replace(".", "")
    try:
        amount = (Decimal(t) * mult).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None, ("unparseable_money", "could not parse, stored as empty")
    return amount, ("money_format", f"'{s}' read as {amount} EUR")


# ---------------------------------------------------------------- categories and names

CHANNELS = {"instagram": "Instagram", "insta": "Instagram", "ig": "Instagram",
            "facebook": "Facebook", "fb": "Facebook",
            "tiktok": "TikTok"}


def clean_channel(value: str | None) -> tuple[str | None, Issue]:
    s = (value or "").strip()
    if not s:
        return None, None
    key = re.sub(r"[\s_-]", "", s).lower()
    canonical = CHANNELS.get(key)
    if canonical is None:
        return s, ("unknown_channel", "kept as delivered")
    return canonical, None if canonical == value else ("channel_spelling", f"'{s}' -> {canonical}")


def clean_name(value: str | None, capitalise_first: bool = False) -> tuple[str | None, Issue]:
    """Trim and collapse spaces; ALL-CAPS names become Title case ('DERMOLYX' -> 'Dermolyx')."""
    if value is None:
        return None, None
    s = re.sub(r"\s+", " ", value).strip()
    if not s:
        return None, None
    if s.isupper() and len(s) > 3:
        s = s.title()
    if capitalise_first:
        s = s[0].upper() + s[1:]
    return s, None if s == value else ("name_normalised", f"'{value}' -> '{s}'")


# ---------------------------------------------------------------- free text

_MOJIBAKE = re.compile(r"Ã.|Â.|â€|ð[\x80-\xbfŒ-™]")
_BR = re.compile(r"<br\s*/?>", re.I)
EMPTY_TEXTS = {"", "[deleted]", "[removed]"}


def fix_mojibake(text: str) -> str:
    """Undo UTF-8 bytes that were decoded as cp1252/latin-1 ('gÃ¼nstiger' -> 'günstiger')."""
    if not _MOJIBAKE.search(text):
        return text
    best = text
    for enc in ("cp1252", "latin-1"):
        try:
            candidate = text.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if len(_MOJIBAKE.findall(candidate)) < len(_MOJIBAKE.findall(best)):
            best = candidate
    return best


def clean_text(value: str | None) -> tuple[str, list[tuple[str, str]]]:
    """Normalised text plus every fix applied. The result is what gets hashed and classified."""
    s = value or ""
    issues: list[tuple[str, str]] = []
    fixed = fix_mojibake(s)
    if fixed != s:
        issues.append(("mojibake", "re-decoded as UTF-8"))
        s = fixed
    unescaped = html.unescape(_BR.sub(" ", s))
    if unescaped != s:
        issues.append(("html_markup", "HTML entities decoded, <br> replaced by a space"))
        s = unescaped
    s = unicodedata.normalize("NFC", s)
    collapsed = re.sub(r"\s+", " ", s).strip()
    if collapsed != s:
        issues.append(("whitespace", "line breaks / repeated / outer spaces collapsed"))
    return collapsed, issues


def text_hash(clean: str) -> str:
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


def is_empty_text(clean: str) -> bool:
    return clean.lower() in EMPTY_TEXTS


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w@])(?:\+|0)\d[\d \-/()]{5,}\d")


def mask_pii(text: str) -> str:
    """Replace e-mail addresses and phone numbers (7+ digits) before text leaves the database."""
    text = _EMAIL.sub("[email]", text)
    return _PHONE.sub(lambda m: "[phone]" if sum(c.isdigit() for c in m.group()) >= 7 else m.group(), text)
