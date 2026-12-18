"""Access to the jmail Data API (https://jmail.world/docs/llms.txt).

The API is a set of static Parquet files at https://data.jmail.world/v1/.
Small metadata files are cached under data/jmail/ and exposed as DuckDB views
named after the dataset with '-' replaced by '_' (documents, emails_slim, ...).
Large files (emails.parquet, documents-full shards) are queried remotely unless
cached explicitly with ensure_cached().
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import duckdb

BASE_URL = "https://data.jmail.world/v1/"
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "jmail"
USER_AGENT = "unredactron-research/0.3"

# Small enough to cache by default (all under ~50 MB).
METADATA_DATASETS = [
    "documents",
    "emails-slim",
    "people",
    "release_batches",
    "imessage_conversations",
    "imessage_messages",
    "photos",
    "photo_faces",
]

# Remote-only by default (large). Shards: VOL00008, VOL00009, VOL00010, DataSet11, other.
REMOTE_DATASETS = {
    "emails": "emails.parquet",
    "documents_full_vol8": "documents-full/VOL00008.parquet",
    "documents_full_vol9": "documents-full/VOL00009.parquet",
    "documents_full_vol10": "documents-full/VOL00010.parquet",
    "documents_full_ds11": "documents-full/DataSet11.parquet",
    "documents_full_other": "documents-full/other.parquet",
}


def cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.parquet"


def ensure_cached(name: str, remote_file: str | None = None) -> Path:
    """Download BASE_URL/<remote_file> to data/jmail/<name>.parquet if missing."""
    path = cache_path(name)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = BASE_URL + (remote_file or f"{name}.parquet")
    tmp = path.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.rename(path)
    return path


def connect(cache: bool = True, remote: bool = False) -> duckdb.DuckDBPyConnection:
    """DuckDB connection with a view per dataset.

    cache:  create views over the locally cached metadata files (downloading any missing).
    remote: also create views over the large remote files (needs network; uses httpfs).
    """
    con = duckdb.connect()
    if cache:
        for name in METADATA_DATASETS:
            path = ensure_cached(name)
            view = name.replace("-", "_")
            con.sql(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{path.as_posix()}')")
    if remote:
        con.sql("INSTALL httpfs; LOAD httpfs;")
        for view, remote_file in REMOTE_DATASETS.items():
            local = cache_path(view)
            src = local.as_posix() if local.exists() else BASE_URL + remote_file
            con.sql(f"CREATE VIEW {view} AS SELECT * FROM read_parquet('{src}')")
    return con


if __name__ == "__main__":
    con = connect()
    print(con.sql("SELECT source, release_batch, count(*) n FROM documents GROUP BY ALL ORDER BY n DESC LIMIT 15"))
