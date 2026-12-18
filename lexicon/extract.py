"""Collect raw name mentions from the jmail corpus.

Every function returns a pandas DataFrame of *mentions* with columns:

    raw        str   the string as written (display name, header value, honorific phrase)
    address    str   email address paired with the display name ('' if none)
    source     str   people | imessage | email_header | doc_header | doc_honorific | candidates_csv
    role       str   sender/to/cc/bcc for headers, the honorific for doc_honorific, people.source for people
    thread_id  str   emails_slim.doc_id (the thread/document an email belongs to) or documents.id
    batch      str   release batch (emails: 'emails-<n>'; documents: documents.release_batch)
    date       ts    email sent_at (NaT for documents)
    n          int   number of occurrences this row stands for
"""

from __future__ import annotations

import glob
from pathlib import Path

import duckdb
import pandas as pd

from corpus.jmail import CACHE_DIR, REMOTE_DATASETS, connect, ensure_cached

from .names import HONORIFICS

ROOT = Path(__file__).resolve().parent.parent
COLUMNS = ["raw", "address", "source", "role", "thread_id", "batch", "date", "n"]


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df["n"] = df["n"].fillna(1).astype("int64")
    df["address"] = df["address"].fillna("")
    return df[COLUMNS]


def doc_shards(download: bool = True) -> list[Path]:
    """Local paths of the documents-full shards (downloads them via corpus.jmail if missing)."""
    paths = []
    for view, remote in REMOTE_DATASETS.items():
        if view.startswith("documents_full"):
            paths.append(ensure_cached(view, remote) if download else CACHE_DIR / f"{view}.parquet")
    return [p for p in paths if p.exists()]


def people_mentions(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.sql("SELECT name AS raw, 'people' AS source, source AS role, id AS thread_id, "
                 "greatest(photo_count, 1) AS n FROM people").df()
    return _frame(df)


def imessage_mentions(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    a = con.sql("SELECT name AS raw, 'imessage' AS source, 'conversation' AS role, slug AS thread_id, "
                "'imessage' AS batch, 1 AS n FROM imessage_conversations").df()
    b = con.sql("SELECT sender_name AS raw, 'imessage' AS source, 'sender' AS role, conversation_slug AS thread_id, "
                "'imessage' AS batch, min(timestamp) AS date, count(*) AS n FROM imessage_messages "
                "WHERE sender_name IS NOT NULL GROUP BY ALL").df()
    return _frame(pd.concat([a, b], ignore_index=True))


def email_header_mentions(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per (participant string, role, email), non-promotional emails only."""
    q = """
    WITH e AS (
      SELECT doc_id, sent_at, 'emails-' || release_batch::VARCHAR AS batch, sender,
             from_json(coalesce(to_recipients, '[]'), '["VARCHAR"]') AS t,
             from_json(coalesce(cc_recipients, '[]'), '["VARCHAR"]') AS c,
             from_json(coalesce(bcc_recipients, '[]'), '["VARCHAR"]') AS b
      FROM emails_slim WHERE NOT coalesce(is_promotional, false)
    )
    SELECT sender AS p, 'sender' AS role, doc_id, batch, sent_at FROM e
    UNION ALL SELECT unnest(t), 'to', doc_id, batch, sent_at FROM e
    UNION ALL SELECT unnest(c), 'cc', doc_id, batch, sent_at FROM e
    UNION ALL SELECT unnest(b), 'bcc', doc_id, batch, sent_at FROM e
    """
    df = con.sql(f"SELECT p AS raw, role, doc_id AS thread_id, batch, sent_at AS date, 1 AS n "
                 f"FROM ({q}) WHERE p IS NOT NULL AND length(trim(p)) > 0").df()
    df["source"] = "email_header"
    return _frame(df)


_HEADER_RE = (r"(?m)^[ \t*>|#\-]*(?:\*\*)?(From|To|Cc|CC|Bcc|BCC|Sent [Bb]y|Sender)(?:\*\*)?[ \t]*(?::|\|)"
              r"[ \t]*(?:\*\*)?[ \t]*([^\n]{2,300})")
_HON = "|".join(sorted(HONORIFICS, key=len, reverse=True))
# honorific + 1-3 capitalized tokens (optionally with one middle initial)
_HONORIFIC_RE = (r"\b(" + _HON + r")\.?[ ]+([A-Z][a-zA-Z'\-]+(?:[ ]+[A-Z]\.)?(?:[ ]+(?:de |van |von |da |del |di |le |la )?"
                 r"[A-Z][a-zA-Z'\-]+){0,2})")


def _sql_str(s: str) -> str:
    return s.replace("'", "''")


def doc_header_mentions(shards: list[Path]) -> pd.DataFrame:
    """From:/To:/Cc: lines (plain, markdown bold, or table rows) inside extracted document text."""
    con = duckdb.connect()
    rx = _sql_str(_HEADER_RE)
    frames = []
    for path in shards:
        q = f"""
        SELECT id AS thread_id, release_batch AS batch, h FROM (
          SELECT id, release_batch, unnest(regexp_extract_all(extracted_text, '{rx}', 0)) AS h
          FROM read_parquet('{path.as_posix()}') WHERE extracted_text IS NOT NULL)
        """
        df = con.sql(f"""SELECT thread_id, batch,
                         lower(regexp_extract(h, '{rx}', 1)) AS role,
                         regexp_extract(h, '{rx}', 2) AS raw, count(*) AS n
                         FROM ({q}) GROUP BY ALL""").df()
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["role"] = df["role"].str.replace(r"^sent by$|^sender$", "sender", regex=True).replace({"from": "sender"})
    df["source"] = "doc_header"
    return _frame(df)


def doc_honorific_mentions(shards: list[Path]) -> pd.DataFrame:
    """'Mr. First Last', 'Judge Last', 'Dr. First M. Last' ... inside document text."""
    con = duckdb.connect()
    rx = _sql_str(_HONORIFIC_RE)
    frames = []
    for path in shards:
        q = f"""
        SELECT id AS thread_id, release_batch AS batch, m FROM (
          SELECT id, release_batch, unnest(regexp_extract_all(extracted_text, '{rx}', 0)) AS m
          FROM read_parquet('{path.as_posix()}') WHERE extracted_text IS NOT NULL)
        """
        df = con.sql(f"""SELECT thread_id, batch, regexp_extract(m, '{rx}', 1) AS role,
                         regexp_extract(m, '{rx}', 2) AS raw, count(*) AS n
                         FROM ({q}) GROUP BY ALL""").df()
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["source"] = "doc_honorific"
    return _frame(df)


def candidates_csv_entries(path: Path | None = None) -> pd.DataFrame:
    """Names from the hand-made candidates.csv; 'A/B' entries are split into aliases."""
    path = path or ROOT / "data" / "legacy" / "candidates.csv"
    df = pd.read_csv(path)
    rows = []
    for name, notes in zip(df["name"], df["notes"].fillna("")):
        for part in str(name).split("/"):
            part = part.strip()
            if part:
                rows.append({"raw": part, "role": notes, "thread_id": "candidates.csv", "batch": "candidates_csv"})
    out = pd.DataFrame(rows)
    out["source"] = "candidates_csv"
    return _frame(out)


def all_mentions(include_docs: bool = True, verbose: bool = True) -> pd.DataFrame:
    con = connect()
    parts = {
        "people": people_mentions(con),
        "imessage": imessage_mentions(con),
        "email_header": email_header_mentions(con),
    }
    if include_docs:
        shards = doc_shards()
        parts["doc_header"] = doc_header_mentions(shards)
        parts["doc_honorific"] = doc_honorific_mentions(shards)
    if verbose:
        for k, v in parts.items():
            print(f"  mentions[{k}]: {len(v):,} rows, {v['n'].sum():,} occurrences", flush=True)
    return pd.concat(parts.values(), ignore_index=True)
