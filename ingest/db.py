"""SQLite store for ingested documents (data/unredactron.db, gitignored)."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from . import PIPELINE_VERSION
from .bars import Bar
from .pdf import PageData

DEFAULT_DB = Path("data/unredactron.db")

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    sha256 TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    path TEXT,
    size INTEGER,
    n_pages INTEGER,
    pipeline_version INTEGER,
    ingested_at REAL
);
CREATE TABLE IF NOT EXISTS pages (
    doc_sha256 TEXT NOT NULL REFERENCES documents(sha256) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,            -- 0-based
    page_w REAL, page_h REAL,            -- points
    img_xref INTEGER, img_w INTEGER, img_h INTEGER,
    colorspace TEXT, is_gray_native INTEGER, n_images INTEGER,
    img_to_page TEXT,                    -- JSON fitz matrix (unit image square -> page pt)
    img_sha256 TEXT,                     -- sha256 of decoded native pixels
    img_ext TEXT,
    img_bytes BLOB,                      -- lossless bytes from extract_image
    PRIMARY KEY (doc_sha256, page_no)
);
CREATE TABLE IF NOT EXISTS lines (
    doc_sha256 TEXT NOT NULL REFERENCES documents(sha256) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    line_id INTEGER NOT NULL,
    x0 REAL, y0 REAL, x1 REAL, y1 REAL,  -- image px
    text TEXT,
    PRIMARY KEY (doc_sha256, page_no, line_id)
);
CREATE TABLE IF NOT EXISTS words (
    doc_sha256 TEXT NOT NULL REFERENCES documents(sha256) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    text TEXT,
    x0 REAL, y0 REAL, x1 REAL, y1 REAL,  -- image px
    block INTEGER, line INTEGER, wordno INTEGER,  -- PyMuPDF text-layer ids
    line_id INTEGER,                     -- geometric line (lines table)
    PRIMARY KEY (doc_sha256, page_no, idx)
);
CREATE TABLE IF NOT EXISTS bars (
    doc_sha256 TEXT NOT NULL REFERENCES documents(sha256) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    x INTEGER, y INTEGER, w INTEGER, h INTEGER,  -- image px, integer bbox
    left_px REAL, right_px REAL, top_px REAL, bottom_px REAL,  -- sub-pixel edges
    fill REAL, mean_dark REAL, bg REAL,
    n_parts INTEGER, parts TEXT,         -- JSON [[x0,x1,y0,y1],...]
    line_id INTEGER,                     -- NULL = standalone
    left_word INTEGER, right_word INTEGER,
    left_word_text TEXT, right_word_text TEXT,
    left_gap REAL, right_gap REAL,
    edge_profiles TEXT,                  -- JSON
    PRIMARY KEY (doc_sha256, page_no, idx)
);
CREATE INDEX IF NOT EXISTS bars_line ON bars(doc_sha256, page_no, line_id);
"""


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.executescript(SCHEMA)
    return con


def is_current(con: sqlite3.Connection, sha: str) -> bool:
    r = con.execute("SELECT pipeline_version FROM documents WHERE sha256=?", (sha,)).fetchone()
    return bool(r) and r[0] == PIPELINE_VERSION


def store(con: sqlite3.Connection, sha: str, path: str, size: int,
          pages: list[PageData], bars: list[list[Bar]]) -> None:
    """Replace everything stored for this document in one transaction."""
    with con:
        con.execute("DELETE FROM documents WHERE sha256=?", (sha,))  # cascades
        con.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
            (sha, Path(path).name, str(path), size, len(pages), PIPELINE_VERSION, time.time()))
        for pg, bs in zip(pages, bars):
            con.execute(
                "INSERT INTO pages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (sha, pg.page_no, pg.page_w, pg.page_h, pg.img_xref, pg.img_w, pg.img_h,
                 pg.colorspace, int(pg.is_gray_native), pg.n_images,
                 json.dumps(pg.img_to_page), pg.img_sha256, pg.img_ext, pg.img_bytes))
            con.executemany(
                "INSERT INTO lines VALUES (?,?,?,?,?,?,?,?)",
                [(sha, pg.page_no, l.line_id, l.x0, l.y0, l.x1, l.y1, l.text) for l in pg.lines])
            con.executemany(
                "INSERT INTO words VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [(sha, pg.page_no, w.idx, w.text, w.x0, w.y0, w.x1, w.y1,
                  w.block, w.line, w.wordno, w.line_id) for w in pg.words])
            wt = {w.idx: w.text for w in pg.words}
            con.executemany(
                "INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(sha, pg.page_no, b.idx, b.x, b.y, b.w, b.h, b.left, b.right, b.top, b.bottom,
                  b.fill, b.mean_dark, b.bg, b.n_parts, json.dumps(b.parts), b.line_id,
                  b.left_word, b.right_word, wt.get(b.left_word), wt.get(b.right_word),
                  b.left_gap, b.right_gap, json.dumps(b.edge_profiles)) for b in bs])
