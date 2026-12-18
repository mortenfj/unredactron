"""Shared helpers for release comparison (roadmap 0.3).

Text in the jmail data is extracted per copy (OCR / vision-model transcription),
so two extractions of the *same* PDF differ in wording. Everything here is built
to tell real redaction differences from that extraction noise.
"""

from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpus.jmail import BASE_URL, cache_path, connect  # noqa: E402

OUT_DIR = ROOT / "data" / "compare"

# release_batch -> documents-full shard view name
SHARD_FOR_BATCH = {
    "VOL00008": "documents_full_vol8",
    "VOL00008-2": "documents_full_vol8",
    "VOL00008-OFFICIAL-DOJ-LATEST": "documents_full_vol8",
    "VOL00009": "documents_full_vol9",
    "VOL00010": "documents_full_vol10",
    "DataSet11": "documents_full_ds11",
}
SHARD_FILES = {
    "documents_full_vol8": "documents-full/VOL00008.parquet",
    "documents_full_vol9": "documents-full/VOL00009.parquet",
    "documents_full_vol10": "documents-full/VOL00010.parquet",
    "documents_full_ds11": "documents-full/DataSet11.parquet",
    "documents_full_other": "documents-full/other.parquet",
}


def shard_for(batch: str | None) -> str:
    return SHARD_FOR_BATCH.get(batch or "", "documents_full_other")


def shard_src(view: str) -> str:
    local = cache_path(view)
    return local.as_posix() if local.exists() else BASE_URL + SHARD_FILES[view]


def get_con(remote: bool = False) -> duckdb.DuckDBPyConnection:
    con = connect(remote=False)
    if remote:
        con.sql("INSTALL httpfs; LOAD httpfs;")
    return con


def load_texts(con: duckdb.DuckDBPyConnection, ids_by_shard: dict[str, list[str]]) -> pd.DataFrame:
    """id, extracted_text for the given document ids, reading only the needed shards."""
    frames = []
    for view, ids in ids_by_shard.items():
        if not ids:
            continue
        src = shard_src(view)
        if src.startswith("http"):
            con.sql("INSTALL httpfs; LOAD httpfs;")
        idf = pd.DataFrame({"id": list(ids)})
        con.register("_ids", idf)
        frames.append(
            con.sql(
                f"SELECT t.id, t.extracted_text FROM read_parquet('{src}') t JOIN _ids USING (id)"
            ).df()
        )
        con.unregister("_ids")
    if not frames:
        return pd.DataFrame(columns=["id", "extracted_text"])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Redaction markers as they appear in extracted text
# ---------------------------------------------------------------------------

R = "\u27eaR\u27eb"  # single token standing for one redaction marker

MARKER_RE = re.compile(
    r"""
    <empty>
  | \\?\[\s*(?:redacted|redaction|withheld|name\ redacted|email\ redacted)[^\]]{0,30}\\?\]
  | \(\s*(?:redacted|redaction)\s*\)
  | \(b\)\s*\(\d\)(?:\s*\([a-z]\))?           # FOIA exemption codes (b)(6), (b)(7)(C)
  | [\u2588\u25a0\u25ac\u2580\u2584\u258c\u2590]+   # full block / black square / bars
  | \bX{4,}\b
  | \bREDACTED\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

WORD_RE = re.compile(R + r"|[^\s]+")
_STRIP = re.compile(r"^[\W_]+|[\W_]+$")

# Words that describe a redaction rather than being hidden content.
META_WORDS = {
    "redacted", "redaction", "redactions", "blacked", "obscured", "black", "bar", "bars",
    "box", "boxes", "blurred", "hidden", "withheld", "illegible", "unreadable", "image",
    "shows", "visible", "blank", "censored", "covered", "masked", "name", "names",
    "address", "addresses", "email", "redacts",
}


def mark(text: str) -> str:
    return MARKER_RE.sub(f" {R} ", text or "")


def tokens(text: str) -> list[str]:
    """Surface tokens with redaction markers collapsed to R."""
    toks = WORD_RE.findall(mark(text))
    out: list[str] = []
    for t in toks:
        if t == R and out and out[-1] == R:
            continue  # merge adjacent markers into one gap
        out.append(t)
    return out


def norm(tok: str) -> str:
    if tok == R:
        return R
    return _STRIP.sub("", tok.lower()) or tok


def norm_words(text: str) -> list[str]:
    """Normalised words without markers (for shingling / similarity)."""
    return [w for w in (norm(t) for t in tokens(text)) if w != R and w]


def shingles(words: list[str], k: int = 5, mod: int = 1) -> set[int]:
    out = set()
    for i in range(max(0, len(words) - k + 1)):
        h = zlib.crc32(" ".join(words[i : i + k]).encode())  # deterministic across runs
        if mod == 1 or h % mod == 0:
            out.add(h)
    return out


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ---------------------------------------------------------------------------
# Shape classification for recovered spans (we report shapes, never content)
# ---------------------------------------------------------------------------

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?:\+?\d[\d\s().-]{6,}\d)")
_DATE = re.compile(
    r"\b(?:\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}|\d{4}-\d{2}-\d{2})\b",
    re.I,
)
_TIME = re.compile(r"\b\d{1,2}:\d{2}\b")


def classify_span(text: str) -> str:
    t = text.strip()
    if _EMAIL.search(t):
        return "email_address"
    if _DATE.search(t):
        return "date"
    if _TIME.search(t):
        return "time"
    if _PHONE.fullmatch(t) or (_PHONE.search(t) and sum(c.isdigit() for c in t) >= 7):
        return "phone_or_number"
    words = t.split()
    if words and all(c.isdigit() or not c.isalnum() for c in t):
        return "number"
    if 1 <= len(words) <= 4 and all(w[:1].isupper() for w in words if w[:1].isalpha()):
        return "name_like"
    if len(words) <= 3:
        return "short_word"
    return "phrase"


def redacted_example(text: str) -> str:
    """Safe display form: only the length."""
    return f"[{len(text)} chars]"
