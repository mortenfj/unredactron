"""Fetch the extracted text of candidate source documents (device extraction
reports, flight manifests, FlightAware alerts) from the remote documents-full
shards into data/context/source_texts.parquet (~20 MB), so parsers run offline.

Selection is by regex over extracted_text (not by AI descriptions).
One scan of all five shards downloads ~470 MB of text column and takes ~2 min.
"""

from __future__ import annotations

from pathlib import Path

from corpus.jmail import REMOTE_DATASETS, ROOT, connect

TEXTS_PATH = ROOT / "data" / "context" / "source_texts.parquet"

SELECT_RE = (r"(?i)(case data: (calendar|calls)|calendar items|passenger manifest|aircraft identification|"
             r"N908JE|N909JE|N212JE|N120JE|N722JE|N491GM|N908GM|JEGE|hyperion air|call log|"
             r"incoming call|outgoing call|missed call)")


def ensure_texts(refresh: bool = False) -> Path:
    if TEXTS_PATH.exists() and not refresh:
        return TEXTS_PATH
    TEXTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = connect(remote=True)
    shards = [v for v in REMOTE_DATASETS if v.startswith("documents_full")]
    union = " UNION ALL ".join(
        f"SELECT id, source, release_batch, original_filename, page_count, extracted_text, '{v}' AS shard "
        f"FROM {v} WHERE regexp_matches(extracted_text, '{SELECT_RE}')" for v in shards)
    tmp = TEXTS_PATH.with_suffix(".part")
    con.execute(f"COPY ({union}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    tmp.rename(TEXTS_PATH)
    return TEXTS_PATH


def connect_texts(con):
    con.execute(f"CREATE OR REPLACE VIEW source_texts AS SELECT * FROM read_parquet('{ensure_texts().as_posix()}')")
    return con
