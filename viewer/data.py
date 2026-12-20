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
RESTRICTED = {VICTIM_LIKELY, UNCERTAIN, STAFF_PRIVACY}  # staff_privacy: skipped like uncertain (owner, 2026-12-18)
# Candidate-type sections are shown only for these classes.
CANDIDATE_OK = {NON_VICTIM_LIKELY}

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


def purpose_counts(con) -> dict[str, int]:
    """{purpose class: number of bars}, most common first (counts only)."""
    pexpr, _, join = purpose_sql(con)
    purposes = Counter()
    for r in con.execute(f"SELECT {pexpr} AS p, COUNT(*) FROM bars b {join} GROUP BY p"):
        purposes[normalize_purpose(r[0])] += r[1]
    return dict(purposes.most_common())


def document_count(con) -> int:
    return con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]


def dashboard(con, manifest: str | Path) -> dict:
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    return {
        "documents": one("SELECT COUNT(*) FROM documents"),
        "pages": one("SELECT COUNT(*) FROM pages"),
        "bars": one("SELECT COUNT(*) FROM bars"),
        "bars_on_line": one("SELECT COUNT(*) FROM bars WHERE line_id IS NOT NULL"),
        "bars_standalone": one("SELECT COUNT(*) FROM bars WHERE line_id IS NULL"),
        "purpose": purpose_counts(con),
        "purpose_line": purpose_line_counts(con),
        "bars_per_page": bars_per_page_hist(con),
        "docs_with_bars": one("SELECT COUNT(DISTINCT doc_sha256) FROM bars"),
        "manifest": manifest_counts(manifest),
        "tables": sorted(_tables(con)),
        "recovery": recovery_progress(con),
    }


AMBIGUITY_BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 10, "2-10"), (11, 100, "11-100"), (101, None, "100+")]


def recovery_progress(con) -> dict | None:
    """Phase 3 progress on gate-cleared bars: counts only, never candidate text."""
    tabs = _tables(con)
    if "bar_purpose" not in tabs:
        return None
    one = lambda q: con.execute(q).fetchone()[0]  # noqa: E731
    cleared_join = ("JOIN bar_purpose u ON u.doc_sha256 = t.doc_sha256 AND u.page_no = t.page_no "
                    "AND u.idx = t.idx AND u.purpose = 'non_victim_likely'")
    out = {"cleared": one("SELECT COUNT(*) FROM bar_purpose WHERE purpose = 'non_victim_likely'"),
           "gap_measured": 0, "gap_both_sides": 0, "slots": {}, "ambiguity": [], "context": {}}
    if "bar_gap" in tabs:
        out["gap_measured"] = one(f"SELECT COUNT(*) FROM bar_gap t {cleared_join} "
                                  "WHERE t.status IN ('ok', 'line_start', 'line_end')")
        out["gap_both_sides"] = one(f"SELECT COUNT(*) FROM bar_gap t {cleared_join} WHERE t.status = 'ok'")
    if "bar_candidates" in tabs:
        for slot, status, n in con.execute(f"SELECT t.slot, t.status, COUNT(*) FROM bar_candidates t "
                                           f"{cleared_join} GROUP BY 1, 2"):
            key = slot if not slot.startswith("skip:") else slot
            out["slots"].setdefault(key, {})[status] = n
        fits = [r[0] for r in con.execute(f"SELECT t.n_fit FROM bar_candidates t {cleared_join} "
                                          "WHERE t.status = 'ok'")]
        out["ambiguity"] = [{"label": lab, "bars": sum(1 for f in fits if f >= lo and (hi is None or f <= hi))}
                            for lo, hi, lab in AMBIGUITY_BUCKETS]
        cols = {r[1] for r in con.execute("PRAGMA table_info(bar_candidates)")}
        if "n_fit_context" in cols:
            ctx = con.execute(f"SELECT COUNT(*), SUM(t.n_fit_context = 1), SUM(t.n_fit_context BETWEEN 2 AND 5), "
                              f"SUM(t.n_fit_context > 5), SUM(t.n_fit_context = 0) FROM bar_candidates t "
                              f"{cleared_join} WHERE t.status = 'ok' AND t.context_persons > 0").fetchone()
            out["context"] = dict(zip(["with_person", "one", "two_five", "more", "none"], [c or 0 for c in ctx]))
    return out


def purpose_line_counts(con) -> dict:
    """{purpose: {"on_line": n, "standalone": n}} (counts only)."""
    pexpr, _, join = purpose_sql(con)
    out: dict[str, dict[str, int]] = {}
    for r in con.execute(f"SELECT {pexpr} AS p, b.line_id IS NOT NULL AS ol, COUNT(*) "
                         f"FROM bars b {join} GROUP BY p, ol"):
        d = out.setdefault(normalize_purpose(r[0]), {"on_line": 0, "standalone": 0})
        d["on_line" if r[1] else "standalone"] += r[2]
    return out


PAGE_BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 15, "8-15"),
                (16, 31, "16-31"), (32, None, "32+")]


def bars_per_page_hist(con) -> list[dict]:
    """Pages bucketed by how many bars they carry: [{"label", "pages"}]."""
    per = Counter(r[0] for r in con.execute(
        "SELECT COUNT(*) FROM bars GROUP BY doc_sha256, page_no"))
    per[0] = con.execute("SELECT COUNT(*) FROM pages").fetchone()[0] - sum(per.values())
    out = []
    for lo, hi, label in PAGE_BUCKETS:
        out.append({"label": label, "pages": sum(c for n, c in per.items()
                                                 if n >= lo and (hi is None or n <= hi))})
    return out


def _restricted_by_doc(con, sha: str | None = None) -> Counter:
    """Count of restricted bars per document (or per page of one document)."""
    pexpr, _, join = purpose_sql(con)
    key = "b.page_no" if sha else "b.doc_sha256"
    where = "WHERE b.doc_sha256=?" if sha else ""
    out = Counter()
    for r in con.execute(f"SELECT {key}, {pexpr} AS p, COUNT(*) FROM bars b {join} {where} "
                         f"GROUP BY {key}, p", (sha,) if sha else ()):
        if normalize_purpose(r[1]) in RESTRICTED:
            out[r[0]] += r[2]
    return out


def documents(con) -> list[dict]:
    q = """SELECT d.sha256, d.filename, d.path, d.n_pages, d.ingested_at,
                  (SELECT COUNT(*) FROM bars b WHERE b.doc_sha256=d.sha256) AS n_bars,
                  (SELECT COUNT(*) FROM bars b WHERE b.doc_sha256=d.sha256
                       AND b.line_id IS NOT NULL) AS n_on_line
           FROM documents d ORDER BY d.filename, d.path"""
    restricted = _restricted_by_doc(con)
    out = []
    for r in con.execute(q):
        d = dict(r)
        d["n_restricted"] = restricted.get(d["sha256"], 0)
        d["n_open"] = d["n_bars"] - d["n_restricted"]
        out.append(d)
    return out


def doc_page_counts(con, sha: str) -> list[dict]:
    """Per page of one document: bar count and how many of them are restricted."""
    restricted = _restricted_by_doc(con, sha)
    q = """SELECT p.page_no, (SELECT COUNT(*) FROM bars b WHERE b.doc_sha256=p.doc_sha256
                                 AND b.page_no=p.page_no) AS n_bars
           FROM pages p WHERE p.doc_sha256=? ORDER BY p.page_no"""
    return [{"page_no": r[0], "n_bars": r[1], "n_restricted": restricted.get(r[0], 0)}
            for r in con.execute(q, (sha,))]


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


# ---------------------------------------------------------------- candidates (Phase 3)
# Candidate text is shown ONLY for bars whose purpose is non_victim_likely. Every query below
# joins the purpose source and requires that class in SQL, and each row is checked again here.
CAND_KNOWN_KEYS = {"text", "err", "source", "person", "prior", "fits", "context_person", "evidence",
                   "tier", "n_docs", "person_on_page", "loglik_ratio", "best_offset_px", "posterior", "score"}
TOP_SHOWN_MAX_FIT = 20  # list page: above this many fits the top candidate is marked "1 of N" (still shown)
EVIDENCE_LABEL = {"fits": "Fits (width only)", "width_only": "Fits (width only)", "plausible": "Plausible",
                  "supported": "Supported", "corroborated": "Corroborated"}
# trust tiers written by candidates.generate (cand-v4+), low to high
TIER_ORDER = ("width_only", "plausible", "supported", "corroborated")


def _cleared_sql(con) -> tuple[str, str] | None:
    """(join clause, where clause) restricting bars `b` to non_victim_likely, or None when the
    DB has no purpose source (then nothing is cleared and no candidate is shown)."""
    pexpr, _, join = purpose_sql(con)
    if pexpr == "NULL":
        return None
    if pexpr.startswith("bp."):
        join = join.replace("LEFT JOIN", "JOIN")
    return join, f"{pexpr} = '{NON_VICTIM_LIKELY}'"


def _has_candidates(con) -> bool:
    return "bar_candidates" in _tables(con)


def _tier(c: dict) -> str:
    """Trust tier of a candidate: 'none' when it does not fit; rows from before tiers are width_only."""
    if not c.get("fits"):
        return "none"
    t = str(c.get("tier") or c.get("evidence") or "width_only").lower()
    t = "width_only" if t == "fits" else t
    return t if t in TIER_ORDER else "width_only"


def _evidence(c: dict) -> str:
    t = _tier(c)
    return "Does not fit" if t == "none" else EVIDENCE_LABEL[t]


def _json_obj(v) -> dict:
    try:
        o = json.loads(v or "{}")
    except (TypeError, ValueError):
        return {}
    return o if isinstance(o, dict) else {}


def glm_opinion(con, sha: str, page_no: int, idx: int, cands: list[dict]) -> dict | None:
    """GLM context opinion (candidates.glmcheck run) for a cleared bar, only when it was given exactly
    the current top fitting candidates. Information only: never part of ranking or trust tiers."""
    if "bar_glmcheck" not in _tables(con):
        return None
    r = con.execute("SELECT cands, p, p_none, why, prompt_version FROM bar_glmcheck "
                    "WHERE doc_sha256=? AND page_no=? AND idx=?", (sha, page_no, idx)).fetchone()
    if r is None:
        return None
    try:
        shown, p = json.loads(r["cands"]), json.loads(r["p"])
    except (TypeError, ValueError):
        return None
    fitting = [c.get("text") for c in cands if c.get("fits")][:len(shown)]
    if fitting != shown or len(p) != len(shown):
        return None                                   # stale: candidates changed since the check
    return {"p": dict(zip(shown, p)), "none": r["p_none"], "why": r["why"] or "",
            "prompt_version": r["prompt_version"]}


def glm_status(con, sha: str, page_no: int, idx: int, opinion: dict | None) -> str | None:
    """'ok' when an opinion is shown; 'stale' when a bar_glmcheck row exists but was given other candidates
    (or is unreadable), so the panel can say why nothing is shown; None when the bar was never checked."""
    if opinion is not None:
        return "ok"
    if "bar_glmcheck" not in _tables(con):
        return None
    r = con.execute("SELECT 1 FROM bar_glmcheck WHERE doc_sha256=? AND page_no=? AND idx=?",
                    (sha, page_no, idx)).fetchone()
    return "stale" if r is not None else None


def bar_candidates(con, sha: str, page_no: int, idx: int) -> dict | None:
    """The candidate row of one cleared bar, or None (restricted, unclassified or no row)."""
    if not _has_candidates(con):
        return None
    cl = _cleared_sql(con)
    if cl is None:
        return None
    join, where = cl
    pexpr, _, _ = purpose_sql(con)
    r = con.execute(f"SELECT c.*, {pexpr} AS _purpose FROM bar_candidates c "
                    f"JOIN bars b ON b.doc_sha256=c.doc_sha256 AND b.page_no=c.page_no AND b.idx=c.idx "
                    f"{join} WHERE {where} AND c.doc_sha256=? AND c.page_no=? AND c.idx=?",
                    (sha, page_no, idx)).fetchone()
    if r is None or normalize_purpose(r["_purpose"]) not in CANDIDATE_OK:
        return None
    try:
        cands = json.loads(r["candidates"] or "[]")
    except ValueError:
        cands = []
    try:
        by_src = json.loads(r["n_fit_by_source"] or "{}")
    except ValueError:
        by_src = {}
    keys = r.keys()
    extra: list[str] = []
    out_c = []
    for i, c in enumerate(cands):
        if not isinstance(c, dict):
            continue
        for k, v in c.items():
            if k not in CAND_KNOWN_KEYS and k not in extra and (v is None or isinstance(v, (int, float, str))):
                extra.append(k)
        out_c.append({**c, "rank": i + 1, "evidence_label": _evidence(c), "evidence_tier": _tier(c)})
    glm = glm_opinion(con, sha, page_no, idx, out_c)
    return {
        "slot": r["slot"], "status": r["status"], "font": r["font"], "size_px": r["size_px"],
        "gap_px": r["gap_px"], "sigma_px": r["sigma_px"], "tol_px": r["tol_px"],
        "gap_status": r["gap_status"], "prefix": r["prefix"] or "", "suffix": r["suffix"] or "",
        "right_char": r["right_char"], "pool_size": r["pool_size"], "n_fit": r["n_fit"],
        "n_fit_by_source": by_src,
        "context_persons": r["context_persons"] if "context_persons" in keys else None,
        "n_fit_context": r["n_fit_context"] if "n_fit_context" in keys else None,
        "method": r["method"] if "method" in keys else None,
        "n_fit_by_tier": _json_obj(r["n_fit_by_tier"]) if "n_fit_by_tier" in keys else {},
        "fit_quality": r["fit_quality"] if "fit_quality" in keys else None,
        "pixel_status": r["pixel_status"] if "pixel_status" in keys else None,
        "pixel_method": r["pixel_method"] if "pixel_method" in keys else None,
        "pixel_n_scored": r["pixel_n_scored"] if "pixel_n_scored" in keys else None,
        "left_px": r["left_px"] if "left_px" in keys else None,
        "right_px": r["right_px"] if "right_px" in keys else None,
        # what the stored JSON holds (the generator keeps only its top fits plus a few near misses)
        "n_stored": len(out_c), "n_stored_fit": sum(1 for c in out_c if c.get("fits")),
        "candidates": out_c, "extra_scores": extra,
        "glm": glm, "glm_status": glm_status(con, sha, page_no, idx, glm),
    }


# Pipeline renders (bar_render, written by candidates/renders.py): the scorer's own rendering of a
# candidate at its best pen. Served only for cleared bars (the bar_candidates gate) and only while the
# stored text still equals the candidate at that rank.
RENDER_META = ("rank", "text", "cand_method", "render_method", "wx0", "wy0", "w", "h", "start_px", "offset_px",
               "baseline", "font", "size_px", "loglik_ratio")


def _render_rows(con, sha: str, page_no: int, idx: int, rank: int | None, blobs: bool):
    if "bar_render" not in _tables(con):
        return []
    have = _cols(con, "bar_render")
    want = [c for c in RENDER_META + (("ink", "pred", "cov") if blobs else ()) if c in have]
    if not {"rank", "text", "wx0", "wy0", "w", "h"} <= set(want):
        return []
    q = (f"SELECT {', '.join(want)} FROM bar_render WHERE doc_sha256=? AND page_no=? AND idx=?"
         + (" AND rank=?" if rank is not None else "") + " ORDER BY rank")
    args = (sha, page_no, idx) + ((rank,) if rank is not None else ())
    return [dict(zip(want, r)) for r in con.execute(q, args).fetchall()]


def _cand_text(cand: dict, rank: int) -> str | None:
    for c in cand["candidates"]:
        if c.get("rank") == rank:
            return c.get("text") or ""
    return None


def bar_render_lookup(con, sha: str, page_no: int, idx: int, rank: int,
                      cand: dict | None = None) -> tuple[dict | None, str | None]:
    """(row, status) for candidate `rank` of a cleared bar. status: "ok" (row returned, with ink/pred),
    "stale" (a row exists but its text is not the current candidate at that rank), "missing" (no row or
    no table); None when the bar is not cleared or the rank does not exist (no row ever returned then)."""
    cand = cand if cand is not None else bar_candidates(con, sha, page_no, idx)   # the purpose gate
    if cand is None or cand["status"] != "ok":
        return None, None
    text = _cand_text(cand, rank)
    if text is None:
        return None, None
    rows = _render_rows(con, sha, page_no, idx, rank, blobs=True)
    if not rows:
        return None, "missing"
    r = rows[0]
    if (r["text"] or "") != text:
        return None, "stale"
    return r, "ok"


def bar_render(con, sha: str, page_no: int, idx: int, rank: int) -> dict | None:
    """The stored pipeline render of candidate `rank` of a cleared bar, or None (restricted, unclassified,
    no candidates, no render, or stale: the text no longer matches; see bar_render_lookup for which)."""
    return bar_render_lookup(con, sha, page_no, idx, rank)[0]


def bar_render_meta(con, sha: str, page_no: int, idx: int, cand: dict | None = None) -> dict[int, dict]:
    """{rank: {status, ...numbers}} for every stored candidate of a cleared bar, without the images or
    the stored text. Empty for a bar that is not cleared."""
    cand = cand if cand is not None else bar_candidates(con, sha, page_no, idx)
    if cand is None or cand["status"] != "ok":
        return {}
    rows = {r["rank"]: r for r in _render_rows(con, sha, page_no, idx, None, blobs=False)}
    out = {}
    for c in cand["candidates"]:
        rk = c.get("rank")
        r = rows.get(rk)
        if r is None:
            out[rk] = {"status": "missing"}
        elif (r["text"] or "") != (c.get("text") or ""):
            out[rk] = {"status": "stale"}
        else:
            out[rk] = {"status": "ok", **{k: v for k, v in r.items() if k not in ("text", "rank")}}
    return out


def candidate_bars(con) -> list[dict]:
    """Cleared bars with a candidate row, lowest ambiguity first (list page)."""
    if not _has_candidates(con):
        return []
    cl = _cleared_sql(con)
    if cl is None:
        return []
    join, where = cl
    pexpr, _, _ = purpose_sql(con)
    tiers = ", c.n_fit_by_tier" if "n_fit_by_tier" in {r[1] for r in con.execute("PRAGMA table_info(bar_candidates)")} \
        else ", NULL AS n_fit_by_tier"
    q = (f"SELECT c.doc_sha256, c.page_no, c.idx, c.slot, c.status, c.gap_px, c.sigma_px, c.n_fit, "
         f"c.n_fit_context, c.context_persons, c.candidates{tiers}, d.filename, {pexpr} AS _purpose "
         f"FROM bar_candidates c JOIN bars b ON b.doc_sha256=c.doc_sha256 AND b.page_no=c.page_no "
         f"AND b.idx=c.idx {join} LEFT JOIN documents d ON d.sha256=c.doc_sha256 WHERE {where}")
    out = []
    for r in con.execute(q):
        if normalize_purpose(r["_purpose"]) not in CANDIDATE_OK:
            continue
        top, top_tier = None, None
        by_tier = _json_obj(r["n_fit_by_tier"])
        if r["status"] == "ok" and r["n_fit"]:
            try:
                first = (json.loads(r["candidates"] or "[]") or [None])[0]
            except ValueError:
                first = None
            if isinstance(first, dict) and first.get("fits"):
                # list page: always the stored top candidate; its ambiguity is shown next to it
                top, top_tier = first.get("text"), _tier(first)
        out.append({"sha": r["doc_sha256"], "page_no": r["page_no"], "idx": r["idx"],
                    "filename": r["filename"], "slot": r["slot"], "status": r["status"],
                    "gap_px": r["gap_px"], "sigma_px": r["sigma_px"], "n_fit": r["n_fit"],
                    "n_fit_context": r["n_fit_context"], "context_persons": r["context_persons"],
                    "top": top, "top_tier": top_tier,
                    "top_ambiguous": top is not None and (r["n_fit"] or 0) > TOP_SHOWN_MAX_FIT,
                    "top_label": EVIDENCE_LABEL.get(top_tier or "", None),
                    "n_fit_by_tier": by_tier,
                    "best_tier": max((t for t in TIER_ORDER if (by_tier.get(t) or 0) > 0),
                                     key=TIER_ORDER.index, default=None)})
    order = {"ok": 0, "no_gap": 1, "skipped": 2}
    # best trust tier first; within it 1 fit first, then 2, 3, ...; nothing fits after; unscored last
    out.sort(key=lambda d: (order.get(d["status"], 3),
                            -TIER_ORDER.index(d["best_tier"]) if d["best_tier"] else 1, d["n_fit"] == 0,
                            d["n_fit"] if d["n_fit"] is not None else 1 << 30,
                            d["filename"] or "", d["page_no"], d["idx"]))
    return out


# ---------------------------------------------------------------- purpose and gap panel sections
GAP_MATCH_PX = 0.05   # gap table and candidate row agree when their pens/widths differ by at most this


def bar_purpose_info(con, sha: str, page_no: int, idx: int) -> dict | None:
    """Purpose label and the stored reasons (gate/ writes JSON {reasons: [...], llm: {...}}; older rows
    hold a plain rule string). None for restricted or missing bars: they show location and size only."""
    rec = bar_record(con, sha, page_no, idx)
    if rec is None or rec[1] in RESTRICTED:
        return None
    raw = rec[0]["_reasons"]
    out: dict = {"label": rec[1]}
    if raw is None or raw == "":
        out["reasons"] = None
        return out
    try:
        o = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        o = raw
    if isinstance(o, dict):
        out.update(o)
    elif isinstance(o, list):
        out["reasons"] = o
    else:
        out["rule"] = str(o)
    return out


_GAP_COLS = ("status", "font", "size_px", "baseline", "left_source", "right_source", "left_pen", "right_pen",
             "left_pen_unc", "right_pen_unc", "gap_px", "gap_unc", "space_px")


def bar_gap_info(con, sha: str, page_no: int, idx: int) -> dict | None:
    """The gap estimator's row (bar_gap) next to the pens the candidates were fitted on (bar_candidates;
    only for cleared bars, through bar_candidates' own gate). Numbers only, no text. None when neither."""
    rec = bar_record(con, sha, page_no, idx)
    if rec is None or rec[1] in RESTRICTED:
        return None
    g = None
    if "bar_gap" in _tables(con):
        have = {r[1] for r in con.execute("PRAGMA table_info(bar_gap)")}
        cols = [c for c in _GAP_COLS if c in have]
        if cols:
            r = con.execute(f"SELECT {', '.join(cols)} FROM bar_gap WHERE doc_sha256=? AND page_no=? AND idx=?",
                            (sha, page_no, idx)).fetchone()
            g = dict(zip(cols, r)) if r is not None else None
    c = bar_candidates(con, sha, page_no, idx)
    cr = None if c is None else {k: c.get(k) for k in ("gap_status", "font", "size_px", "left_px", "right_px",
                                                       "gap_px", "sigma_px", "tol_px", "fit_quality", "method")}
    if g is None and cr is None:
        return None
    out: dict = {"gap table (bar_gap)": g if g is not None else "no row"}
    if cr is not None:
        out["candidate fit (bar_candidates)"] = cr
    if g is not None and cr is not None:
        rows = []
        for field, a, b in (("font", g.get("font"), cr["font"]), ("size px", g.get("size_px"), cr["size_px"]),
                            ("left pen", g.get("left_pen"), cr["left_px"]),
                            ("right pen", g.get("right_pen"), cr["right_px"]),
                            ("gap px", g.get("gap_px"), cr["gap_px"])):
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                diff = round(float(b) - float(a), 4)
                agrees = abs(diff) <= GAP_MATCH_PX
            else:
                diff, agrees = None, (a == b) if a is not None and b is not None else None
            rows.append({"field": field, "gap table": a, "candidate row": b, "diff": diff,
                         "agrees": "yes" if agrees else ("no" if agrees is False else "-")})
        out["comparison"] = rows
        out["note"] = (f"Disagreement above {GAP_MATCH_PX} px means the candidates were fitted on other pens "
                       "than the current gap table (e.g. a newer gap run).")
    return out
