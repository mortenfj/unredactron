"""Read-only queries against data/unredactron.db for the viewer.

The purpose gate (ROADMAP Phase 2.5) is enforced here, on the server: bars whose
purpose is `victim_likely` or `uncertain` are returned with their integer
location and size only. Nothing else about them (sub-pixel edges, profiles,
neighbour words, crops, candidates) leaves this module.
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

VICTIM_LIKELY = "victim_likely"
UNCERTAIN = "uncertain"
NON_VICTIM_LIKELY = "non_victim_likely"
STAFF_PRIVACY = "staff_privacy"
UNCLASSIFIED = "unclassified"
KNOWN_PURPOSES = {VICTIM_LIKELY, UNCERTAIN, NON_VICTIM_LIKELY, STAFF_PRIVACY}
RESTRICTED = {VICTIM_LIKELY, UNCERTAIN}
# Candidate-type sections are shown only for these classes.
CANDIDATE_OK = {NON_VICTIM_LIKELY, STAFF_PRIVACY}

CROP_MX, CROP_MY = 40, 14  # context margin around a bar crop (image px)


def normalize_purpose(value) -> str:
    """Missing -> 'unclassified'; any unknown label is treated as 'uncertain'."""
    if value is None or str(value).strip() == "":
        return UNCLASSIFIED
    v = str(value).strip().lower()
    return v if v in KNOWN_PURPOSES else UNCERTAIN


def is_restricted(purpose: str) -> bool:
    return normalize_purpose(purpose) in RESTRICTED


def connect_ro(path: str | Path) -> sqlite3.Connection:
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(str(p))
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=10, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _cols(con, table: str) -> set[str]:
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def purpose_sql(con) -> tuple[str, str, str]:
    """(select-expr for purpose, select-expr for reasons, join clause).

    Supports a `purpose` column on bars, or a `bar_purpose` table keyed like bars
    (doc_sha256, page_no, idx, purpose[, reasons|rule]). Neither -> NULL.
    """
    bcols = _cols(con, "bars")
    if "purpose" in bcols:
        reason = next((f"b.{c}" for c in ("purpose_reasons", "purpose_rule") if c in bcols), "NULL")
        return "b.purpose", reason, ""
    if "bar_purpose" in _tables(con):
        pcols = _cols(con, "bar_purpose")
        reason = next((f"bp.{c}" for c in ("reasons", "rule") if c in pcols), "NULL")
        join = ("LEFT JOIN bar_purpose bp ON bp.doc_sha256=b.doc_sha256 "
                "AND bp.page_no=b.page_no AND bp.idx=b.idx")
        return "bp.purpose", reason, join
    return "NULL", "NULL", ""


# ---------------------------------------------------------------- dashboard
def manifest_counts(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with p.open(newline="") as f:
        return dict(Counter(r.get("status") or "?" for r in csv.DictReader(f)).most_common())


def dashboard(con, manifest: str | Path) -> dict:
    pexpr, _, join = purpose_sql(con)
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    purposes = Counter()
    for r in con.execute(f"SELECT {pexpr} AS p, COUNT(*) FROM bars b {join} GROUP BY p"):
        purposes[normalize_purpose(r[0])] += r[1]
    return {
        "documents": one("SELECT COUNT(*) FROM documents"),
        "pages": one("SELECT COUNT(*) FROM pages"),
        "bars": one("SELECT COUNT(*) FROM bars"),
        "bars_on_line": one("SELECT COUNT(*) FROM bars WHERE line_id IS NOT NULL"),
        "bars_standalone": one("SELECT COUNT(*) FROM bars WHERE line_id IS NULL"),
        "purpose": dict(purposes.most_common()),
        "manifest": manifest_counts(manifest),
        "tables": sorted(_tables(con)),
    }


def documents(con) -> list[dict]:
    q = """SELECT d.sha256, d.filename, d.path, d.n_pages, d.ingested_at,
                  (SELECT COUNT(*) FROM bars b WHERE b.doc_sha256=d.sha256) AS n_bars,
                  (SELECT COUNT(*) FROM bars b WHERE b.doc_sha256=d.sha256
                       AND b.line_id IS NOT NULL) AS n_on_line
           FROM documents d ORDER BY d.filename, d.path"""
    return [dict(r) for r in con.execute(q)]


def document(con, sha: str) -> dict | None:
    r = con.execute("SELECT sha256, filename, path, n_pages FROM documents WHERE sha256=?",
                    (sha,)).fetchone()
    return dict(r) if r else None


# ---------------------------------------------------------------- pages
def page_meta(con, sha: str, page_no: int) -> dict | None:
    r = con.execute("""SELECT doc_sha256, page_no, page_w, page_h, img_w, img_h, colorspace,
                              is_gray_native, img_ext, img_sha256
                       FROM pages WHERE doc_sha256=? AND page_no=?""", (sha, page_no)).fetchone()
    return dict(r) if r else None


def page_image(con, sha: str, page_no: int) -> tuple[bytes, str] | None:
    r = con.execute("SELECT img_bytes, img_ext FROM pages WHERE doc_sha256=? AND page_no=?",
                    (sha, page_no)).fetchone()
    if not r or r[0] is None:
        return None
    data, ext = bytes(r[0]), (r[1] or "png").lower()
    if ext in ("png", "jpg", "jpeg"):
        return data, "image/png" if ext == "png" else "image/jpeg"
    # formats browsers cannot show (jpx, jb2, ...): re-encode losslessly as PNG
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).save(buf, "PNG")
    return buf.getvalue(), "image/png"


def _gray(con, sha: str, page_no: int) -> np.ndarray | None:
    r = con.execute("SELECT img_bytes FROM pages WHERE doc_sha256=? AND page_no=?",
                    (sha, page_no)).fetchone()
    if not r or r[0] is None:
        return None
    return np.array(Image.open(io.BytesIO(bytes(r[0]))).convert("L"))


def page_words(con, sha: str, page_no: int) -> list[dict]:
    return [dict(r) for r in con.execute(
        "SELECT idx, text, x0, y0, x1, y1, line_id FROM words WHERE doc_sha256=? AND page_no=? "
        "ORDER BY idx", (sha, page_no))]


def _bar_rows(con, sha: str, page_no: int, idx: int | None = None):
    pexpr, rexpr, join = purpose_sql(con)
    q = f"SELECT b.*, {pexpr} AS _purpose, {rexpr} AS _reasons FROM bars b {join} " \
        "WHERE b.doc_sha256=? AND b.page_no=?"
    args: list = [sha, page_no]
    if idx is not None:
        q += " AND b.idx=?"
        args.append(idx)
    return con.execute(q + " ORDER BY b.idx", args).fetchall()


def _restricted_view(r, purpose: str) -> dict:
    """Location and size only."""
    return {"idx": r["idx"], "x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"],
            "purpose": purpose, "restricted": True}


def page_bars(con, sha: str, page_no: int) -> list[dict]:
    out = []
    for r in _bar_rows(con, sha, page_no):
        purpose = normalize_purpose(r["_purpose"])
        if purpose in RESTRICTED:
            out.append(_restricted_view(r, purpose))
            continue
        out.append({"idx": r["idx"], "x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"],
                    "left_px": r["left_px"], "right_px": r["right_px"],
                    "top_px": r["top_px"], "bottom_px": r["bottom_px"],
                    "on_line": r["line_id"] is not None, "purpose": purpose,
                    "restricted": False})
    return out


def bar_record(con, sha: str, page_no: int, idx: int):
    """(row, purpose) or None. Internal: callers must apply the purpose gate."""
    rows = _bar_rows(con, sha, page_no, idx)
    if not rows:
        return None
    return rows[0], normalize_purpose(rows[0]["_purpose"])


def crop_box(r, img_w: int, img_h: int) -> list[int]:
    x0 = max(0, r["x"] - CROP_MX)
    y0 = max(0, r["y"] - CROP_MY)
    x1 = min(img_w, r["x"] + r["w"] + CROP_MX)
    y1 = min(img_h, r["y"] + r["h"] + CROP_MY)
    return [x0, y0, x1, y1]


def _edge_series(profiles: dict) -> dict:
    """Per-row sub-pixel estimates for left/right edges (same formula as ingest/bars.py)."""
    bg = float(profiles.get("bg", 255.0))
    k = float(profiles.get("black", 0.0))
    den = max(bg - k, 1.0)
    cov = lambda g: min(1.0, max(0.0, (bg - float(g)) / den))  # noqa: E731
    left = [[row[0], row[1] + 1 - cov(row[2]) - cov(row[3])] for row in profiles.get("left", [])]
    right = [[row[0], row[1] + cov(row[2]) + cov(row[3])] for row in profiles.get("right", [])]
    return {"left": left, "right": right}


def bar_detail(con, sha: str, page_no: int, idx: int) -> dict | None:
    rec = bar_record(con, sha, page_no, idx)
    if rec is None:
        return None
    r, purpose = rec
    if purpose in RESTRICTED:
        d = _restricted_view(r, purpose)
        d["note"] = ("Purpose gate: shown as location and size only. "
                     "No crop, context or candidates.")
        return d
    meta = page_meta(con, sha, page_no)
    try:
        profiles = json.loads(r["edge_profiles"] or "{}")
    except ValueError:
        profiles = {}
    line_text = None
    if r["line_id"] is not None:
        lr = con.execute("SELECT text FROM lines WHERE doc_sha256=? AND page_no=? AND line_id=?",
                         (sha, page_no, r["line_id"])).fetchone()
        line_text = lr[0] if lr else None
    words = {}
    for key in ("left_word", "right_word"):
        if r[key] is not None:
            w = con.execute("SELECT idx, text, x0, y0, x1, y1 FROM words "
                            "WHERE doc_sha256=? AND page_no=? AND idx=?",
                            (sha, page_no, r[key])).fetchone()
            words[key] = dict(w) if w else None
    # gray profile along the bar's centre row, with context on both sides
    cy = int(r["y"] + r["h"] // 2)
    box = crop_box(r, meta["img_w"], meta["img_h"])
    gray = _gray(con, sha, page_no)
    row_profile = gray[cy, box[0]:box[2]].astype(int).tolist() if gray is not None else []
    return {
        "idx": r["idx"], "restricted": False, "purpose": purpose,
        "purpose_reasons": r["_reasons"],
        "bbox": {"x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"]},
        "edges": {"left": r["left_px"], "right": r["right_px"],
                  "top": r["top_px"], "bottom": r["bottom_px"],
                  "width": (r["right_px"] - r["left_px"]) if r["right_px"] is not None else None,
                  "height": (r["bottom_px"] - r["top_px"]) if r["bottom_px"] is not None else None,
                  "left_mad": profiles.get("left_mad"), "right_mad": profiles.get("right_mad")},
        "fill": r["fill"], "mean_dark": r["mean_dark"], "bg": r["bg"],
        "n_parts": r["n_parts"], "parts": json.loads(r["parts"] or "[]"),
        "on_line": r["line_id"] is not None, "line_id": r["line_id"], "line_text": line_text,
        "left_word": words.get("left_word"), "right_word": words.get("right_word"),
        "left_gap": r["left_gap"], "right_gap": r["right_gap"],
        "edge_series": _edge_series(profiles),
        "row_profile": {"y": cy, "x0": box[0], "values": row_profile},
        "crop_box": box,
    }


def bar_crop_png(con, sha: str, page_no: int, idx: int, scale: int) -> bytes | None:
    """Nearest-neighbour magnified crop. Returns None for restricted or missing bars."""
    rec = bar_record(con, sha, page_no, idx)
    if rec is None or rec[1] in RESTRICTED:
        return None
    r = rec[0]
    gray = _gray(con, sha, page_no)
    if gray is None:
        return None
    x0, y0, x1, y1 = crop_box(r, gray.shape[1], gray.shape[0])
    im = Image.fromarray(gray[y0:y1, x0:x1])
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()
