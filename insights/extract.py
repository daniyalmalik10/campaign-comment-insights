"""Read the CSV files of one delivery folder into pandas DataFrames, whatever export tool made them.

Only reading happens here: encoding, delimiter and column names are detected and columns are
mapped to canonical names. Every value stays a raw string ("" for empty cells); cleaning is done
in clean.py / transform.py. Each row keeps the line number where it starts in its file.

Only comments.csv is mandatory; products, campaigns and posts are loaded when present.
"""
from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

KINDS = ("products", "campaigns", "posts", "comments")
MANDATORY_FILES = ("comments",)
LINE_COL = "source_line"

# canonical column -> accepted header names (lower-case, stripped), per file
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
REQUIRED_COLUMNS = {"products": ("product_id",), "campaigns": ("campaign_id",),
                    "posts": ("post_id",), "comments": ("comment_id", "comment_text")}


@dataclass
class FileFrame: # what this does is it holds one read CSV file: its kind, file name, the DataFrame with canonical columns, the detected encoding and delimiter, and notes about the file (renamed or unknown columns).
    kind: str
    file: str
    df: pd.DataFrame          # canonical columns as str ("" when empty) + source_line (int)
    encoding: str
    delimiter: str
    notes: list[tuple[str, str, str]] = field(default_factory=list)  # (issue_type, raw_value, action)


@dataclass
class Delivery: # what this does is it holds all files read from one delivery folder plus the fingerprint (hash) of those files.
    folder: Path
    files: dict[str, FileFrame]
    fingerprint: str


def _decode(raw: bytes) -> tuple[str, str]: # what this does is it turns the raw file bytes into text: UTF-8 with BOM, then plain UTF-8, then cp1252 as a fallback. It returns the text and the encoding used.
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8"), "utf-8-sig"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), "cp1252"


def _delimiter(text: str) -> str: # what this does is it looks at the header line and guesses the separator (comma, semicolon, tab or pipe). Falls back to a comma.
    header = text.split("\n", 1)[0]
    try:
        return csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _map_header(header: list[str], kind: str, file: str, notes: list) -> dict[int, str]: # what this does is it maps the column names found in the file to our standard names using the alias table (e.g. 'message' -> comment_text). It notes renamed and unknown columns and raises a clear error if a required column is missing.
    lookup = {alias: canon for canon, names in ALIASES[kind].items() for alias in names}
    mapping: dict[int, str] = {}
    for i, h in enumerate(header):
        canon = lookup.get(h)
        if canon is None:
            notes.append(("unknown_column", h, "column ignored"))
        elif canon in mapping.values():
            notes.append(("duplicate_column", h, f"second column meaning {canon} ignored"))
        else:
            mapping[i] = canon
            if h != canon:
                notes.append(("renamed_column", h, f"mapped to {canon}"))
    for canon in REQUIRED_COLUMNS[kind]:
        if canon not in mapping.values():
            raise ValueError(
                f"{file}: required column '{canon}' is missing. Accepted names: "
                f"{', '.join(ALIASES[kind][canon])}. Header found: {header}")
    return mapping


def read_file(path: Path, kind: str) -> FileFrame: # what this does is it reads one CSV file into a DataFrame with standard column names, every value as text, and the line number where each row starts.
    text, encoding = _decode(path.read_bytes())
    delim = _delimiter(text)
    notes: list[tuple[str, str, str]] = []
    if encoding == "cp1252":
        notes.append(("encoding_fallback", "cp1252", "file is not UTF-8; read as cp1252"))

    # csv.reader does the parsing because it can tell where each record starts; a quoted
    # comment may span several lines, which pd.read_csv cannot report.
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    header = [h.strip().lower() for h in next(reader, [])]
    mapping = _map_header(header, kind, path.name, notes)

    columns = list(ALIASES[kind])
    rows: list[list] = []
    start = reader.line_num + 1
    for cells in reader:
        line, start = start, reader.line_num + 1
        if not any(c.strip() for c in cells):
            continue
        values = dict.fromkeys(columns, "")
        for i, canon in mapping.items():
            if i < len(cells):
                values[canon] = cells[i]
        rows.append([values[c] for c in columns] + [line])

    df = pd.DataFrame(rows, columns=columns + [LINE_COL])
    df[columns] = df[columns].astype(str)
    df[LINE_COL] = df[LINE_COL].astype("int64")
    return FileFrame(kind, path.name, df, encoding, delim, notes)


def read_delivery(folder: str | Path) -> Delivery: # what this does is it reads all known CSV files of a delivery folder (only comments.csv is mandatory) and computes a fingerprint of the files.
    """Read every known CSV in a delivery folder. comments.csv must exist; the others are optional."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"delivery folder not found: {folder}")
    for kind in MANDATORY_FILES:
        if not (folder / f"{kind}.csv").exists():
            raise FileNotFoundError(f"{folder / f'{kind}.csv'} is required but missing")

    files: dict[str, FileFrame] = {}
    digest = hashlib.sha256()
    for kind in KINDS:
        path = folder / f"{kind}.csv"
        if path.exists():
            digest.update(path.name.encode() + b"\0" + path.read_bytes())
            files[kind] = read_file(path, kind)
    return Delivery(folder, files, digest.hexdigest())
