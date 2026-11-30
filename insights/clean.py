"""Pure cleaning functions for single values.

Each parser returns (value, note) where note is None when the input was already in the
canonical form, or a short (issue_code, action) pair describing what was done. transform.py turns
these notes into data quality issues.
"""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation

Note = tuple[str, str] | None          # (issue_code, action)

NULL_TOKENS = {"", "n/a", "na", "null", "none", "-", "--", "nan"}

# ---------------------------------------------------------------- IDs

ID_FORMATS = {           # kind -> (prefix, digits, separator)
    "product": ("P", 3, ""),
    "campaign": ("CMP", 3, "-"),
    "post": ("PST", 4, "-"),
    "comment": ("CMT", 6, "-"),
}
_ID_RE = re.compile(r"^([A-Za-z]*)[-_ ]?0*(\d+)$")


def clean_id(value: str | None, kind: str) -> tuple[str | None, Note]:
    """' pst-0012 ', 'PST-12', 'p001' -> 'PST-0012', 'PST-0012', 'P001'. Unknown shapes: trim + upper."""
    if value is None or not value.strip():
        return None, ("missing_id", "no ID")
    prefix, width, sep = ID_FORMATS[kind]
    s = value.strip()
    m = _ID_RE.match(s)
    if not m or (m.group(1) and m.group(1).upper() != prefix):
        return s.upper(), ("unexpected_id_format", "kept as trimmed upper-case text")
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
    """Aware UTC datetime. Naive values (also those read back from the database) are UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def parse_datetime(value: str | None) -> tuple[datetime | None, Note]:
    """ISO, German dd.mm.yyyy, US mm/dd/yyyy or Unix epoch -> aware UTC. No time zone = UTC."""
    s = (value or "").strip()
    if s.lower() in NULL_TOKENS:
        return None, (None if s == "" else ("missing_date", f"'{s}' treated as empty"))
    if re.fullmatch(r"\d{9,11}", s):
        return datetime.fromtimestamp(int(s), tz=timezone.utc), ("date_format", "Unix epoch seconds")
    if re.fullmatch(r"\d{12,13}", s):
        return datetime.fromtimestamp(int(s) / 1000, tz=timezone.utc), ("date_format", "Unix epoch milliseconds")
    note: Note = None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            note = ("date_format", "ISO without time zone, read as UTC")
    except ValueError:
        if "." in s and (dt := _try(_GERMAN, s)):
            note = ("date_format", "German dd.mm.yyyy, read as UTC")
        elif "/" in s and (dt := _try(_US, s)):
            note = ("date_format", "US mm/dd/yyyy, read as UTC")
        else:
            return None, ("unparseable_date", "could not parse, stored as empty")
    return as_utc(dt), note


def parse_date(value: str | None) -> tuple[date | None, Note]:
    """Date-only fields (campaign start/end). Same formats as parse_datetime; the UTC date."""
    s = (value or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return date.fromisoformat(s), None
    dt, note = parse_datetime(s)
    if note and note[0] == "date_format" and note[1].endswith(", read as UTC"):
        note = (note[0], note[1].removesuffix(", read as UTC"))
    return (dt.date() if dt else None), note


# ---------------------------------------------------------------- numbers

_SHORT = re.compile(r"(\d+(?:[.,]\d+)?)\s*([kKmM])")
_GROUPED = re.compile(r"\d{1,3}(?:([.,\s])\d{3})(?:\1\d{3})*")


def parse_count(value: str | None) -> tuple[int | None, Note]:
    """'123' -> 123, '1.2k' / '1,2k' -> 1200, '1.234' -> 1234; '' / 'N/A' / 'null' / '-' -> None (never 0)."""
    s = (value or "").strip()
    if s.lower() in NULL_TOKENS:
        return None, (None if s == "" else ("missing_count", f"'{s}' treated as unknown"))
    if s.isdigit():
        return int(s), None
    if m := _SHORT.fullmatch(s):
        n = int(Decimal(m.group(1).replace(",", ".")) * (1000 if m.group(2).lower() == "k" else 1_000_000))
        return n, ("shortened_count", f"'{s}' expanded to {n} (rounded by the platform)")
    if _GROUPED.fullmatch(s):
        n = int(re.sub(r"\D", "", s))
        return n, ("count_format", f"'{s}' read as {n}")
    try:
        n = int(Decimal(s.replace(",", ".")))
    except InvalidOperation:
        return None, ("unparseable_count", "could not parse, stored as unknown")
    return n, ("count_format", f"'{s}' read as {n}")


def parse_money(value: str | None) -> tuple[Decimal | None, Note]:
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


def clean_channel(value: str | None) -> tuple[str | None, Note]:
    """'IG', ' instagram ', 'FB', 'Tik Tok' -> Instagram / Facebook / TikTok."""
    s = (value or "").strip()
    if not s:
        return None, None
    canonical = CHANNELS.get(re.sub(r"[\s_-]", "", s).lower())
    if canonical is None:
        return s, ("unknown_channel", "kept as delivered")
    return canonical, None if canonical == value else ("channel_spelling", f"'{s}' -> {canonical}")


def clean_name(value: str | None, capitalise_first: bool = False) -> tuple[str | None, Note]:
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

# A complete UTF-8 multi-byte sequence: lead byte + the right number of continuation bytes.
_UTF8_SEQ = re.compile(rb"[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}")
_BR = re.compile(r"<br\s*/?>", re.I)
EMPTY_TEXTS = {"", "[deleted]", "[removed]"}


def _as_byte(ch: str) -> int | None:
    """The byte an export tool decoded into ch (cp1252, or latin-1 for cp1252's unused slots)."""
    try:
        return ch.encode("cp1252")[0]
    except UnicodeEncodeError:
        return ord(ch) if ord(ch) < 0x100 else None


def fix_mojibake(text: str) -> str:
    """Undo UTF-8 read as cp1252/latin-1 ('gÃ¼nstiger' -> 'günstiger', 'ðŸ’¯' -> '💯').

    Only character runs that form a complete, valid UTF-8 sequence are replaced, so real
    accented letters ('ü', 'Ã' in 'SÃO') are never touched.
    """
    if text.isascii():
        return text
    out, i = [], 0
    while i < len(text):
        b = _as_byte(text[i])
        if b is None or b < 0x80:
            out.append(text[i])
            i += 1
            continue
        j, run = i, bytearray()
        while j < len(text) and (bj := _as_byte(text[j])) is not None and bj >= 0x80:
            run.append(bj)
            j += 1
        pos = 0
        for m in _UTF8_SEQ.finditer(bytes(run)):
            out.append(text[i + pos:i + m.start()])
            try:
                out.append(m.group().decode("utf-8"))
            except UnicodeDecodeError:          # e.g. overlong or surrogate encodings
                out.append(text[i + m.start():i + m.end()])
            pos = m.end()
        out.append(text[i + pos:j])
        i = j
    return "".join(out)


def clean_text(value: str | None) -> tuple[str, list[tuple[str, str]]]:
    """Normalised text plus every fix applied. The result is what gets hashed and classified."""
    s = value or ""
    notes: list[tuple[str, str]] = []
    fixed = fix_mojibake(s)
    if fixed != s:
        notes.append(("mojibake", "re-decoded as UTF-8"))
        s = fixed
    unescaped = _BR.sub(" ", html.unescape(s))
    if unescaped != s:
        notes.append(("html_markup", "HTML entities decoded, <br> replaced by a space"))
        s = unescaped
    s = unicodedata.normalize("NFC", s)
    collapsed = re.sub(r"\s+", " ", s).strip()
    if collapsed != s:
        notes.append(("whitespace", "line breaks / repeated / outer spaces collapsed"))
    return collapsed, notes


def text_hash(text: str) -> str:
    """SHA-256 of the cleaned text; whitespace is collapsed again so whitespace-only edits match."""
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def is_empty_text(clean: str) -> bool:
    return clean.lower() in EMPTY_TEXTS


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w@])(?:\+|0)\d[\d \-/()]{5,}\d")


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Mask e-mail addresses and phone numbers (7+ digits). Returns (masked text, kinds found)."""
    found: list[str] = []
    text, n = _EMAIL.subn("[email]", text)
    if n:
        found.append("email")

    def phone(m: re.Match) -> str:
        if sum(c.isdigit() for c in m.group()) < 7:
            return m.group()
        if "phone" not in found:
            found.append("phone")
        return "[phone]"

    return _PHONE.sub(phone, text), found
