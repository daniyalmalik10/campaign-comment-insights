"""Read the CSV files of one delivery folder, whatever export tool produced them.

Only reading happens here: encoding, delimiter and column names are detected and mapped to
canonical names. Values stay raw strings; cleaning is done in clean.py / transform.py.
"""
from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("products", "campaigns", "posts", "comments")

# canonical column -> accepted header names (lower-case, stripped)
ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "products": {
        "product_id": ("product_id", "id"),
        "product_name": ("product_name", "name"),
        "active_ingredient": ("active_ingredient", "ingredient"),
        "indication": ("indication",),
        "brand_owner": ("brand_owner", "manufacturer", "owner"),
    },
    "campaigns": {
        "campaign_id": ("campaign_id", "id"),
        "product_id": ("product_id", "product"),
        "campaign_name": ("campaign_name", "name"),
        "channel": ("channel", "platform", "platform_name"),
        "start_date": ("start_date", "starts", "start"),
        "end_date": ("end_date", "ends", "end"),
        "budget_eur": ("budget_eur", "budget"),
    },
    "posts": {
        "post_id": ("post_id", "id"),
        "campaign_id": ("campaign_id", "campaign"),
        "channel": ("channel", "platform", "platform_name"),
        "published_at": ("published_at", "posted_on", "published"),
        "caption": ("caption", "text"),
        "likes": ("likes", "reactions", "like_count"),
        "shares": ("shares",),
    },
    "comments": {
        "comment_id": ("comment_id", "id"),
        "post_id": ("post_id", "post_ref", "post"),
        "author_handle": ("author_handle", "author"),
        "comment_text": ("comment_text", "message", "text"),
        "created_at": ("created_at", "posted_on"),
        "like_count": ("like_count", "reactions", "likes"),
        "edited_at": ("edited_at", "modified_on"),
    },
}
REQUIRED = {"products": ("product_id",), "campaigns": ("campaign_id",),
            "posts": ("post_id",), "comments": ("comment_id", "comment_text")}


@dataclass
class RawRow:
    file: str
    line: int                 # line number in the file (header is line 1)
    values: dict[str, str]    # canonical column -> raw string


@dataclass
class FileRead:
    kind: str
    file: str
    rows: list[RawRow]
    encoding: str
    delimiter: str
    notes: list[tuple[str, str, str]] = field(default_factory=list)  # (issue_type, raw_value, action)


def _decode(raw: bytes) -> tuple[str, str]:
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("cp1252"), "cp1252"


def _delimiter(text: str) -> str:
    header = text.split("\n", 1)[0]
    try:
        return csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_file(path: Path, kind: str) -> FileRead:
    text, encoding = _decode(path.read_bytes())
    delim = _delimiter(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    header = [h.strip().lower() for h in next(reader, [])]
    result = FileRead(kind, path.name, [], encoding, delim)
    if encoding == "cp1252":
        result.notes.append(("encoding_fallback", "cp1252", "file is not UTF-8; read as cp1252"))

    lookup = {alias: canon for canon, names in ALIASES[kind].items() for alias in names}
    mapping: dict[int, str] = {}
    for i, h in enumerate(header):
        canon = lookup.get(h)
        if canon is None:
            result.notes.append(("unknown_column", h, "column ignored"))
        elif canon in mapping.values():
            result.notes.append(("duplicate_column", h, "second column with same meaning ignored"))
        else:
            mapping[i] = canon
            if h != canon:
                result.notes.append(("renamed_column", h, f"mapped to {canon}"))
    missing = [c for c in REQUIRED[kind] if c not in mapping.values()]
    if missing:
        raise ValueError(f"{path}: required column(s) {missing} not found in header {header}")

    start = reader.line_num + 1
    for cells in reader:
        line, start = start, reader.line_num + 1  # a quoted text can span several lines
        if not any(c.strip() for c in cells):
            continue  # blank line
        values = {canon: (cells[i] if i < len(cells) else "") for i, canon in mapping.items()}
        for canon in ALIASES[kind]:
            values.setdefault(canon, "")
        result.rows.append(RawRow(path.name, line, values))
    return result


def read_delivery(folder: str | Path) -> tuple[dict[str, FileRead], str]:
    """Read every known file in a delivery folder. Returns files by kind and a hash of their bytes."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"delivery folder not found: {folder}")
    files: dict[str, FileRead] = {}
    digest = hashlib.sha256()
    for kind in KINDS:
        path = folder / f"{kind}.csv"
        if path.exists():
            digest.update(path.read_bytes())
            files[kind] = read_file(path, kind)
    if not files:
        raise FileNotFoundError(f"no products/campaigns/posts/comments CSV in {folder}")
    return files, digest.hexdigest()
