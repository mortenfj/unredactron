"""Run the remnant detector over every ingested bar and survey the corpus.

Purpose gate (hard rule): only bars whose `bar_purpose` label is `non_victim_likely` or
`staff_privacy` are *cleared*. For cleared bars the per-bar remnant geometry is stored in
`bar_remnants.detail`. For every other bar (no gate table, unlabelled, `uncertain`,
`victim_likely`) the row holds only the gate state and the detector status; its remnant
measurements are folded into aggregate counts (`remnant_survey`) and then discarded.
No crops are written for real pages.
"""
from __future__ import annotations

import io
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from . import DETECTOR_VERSION
from .detect import EDGES, GLYPH_KINDS, analyse_bar, bar_core, core_rect, learn_aa, line_metrics

DEFAULT_DB = Path("data/unredactron.db")
OUT_DIR = Path("data/remnants")
CLEARED = ("non_victim_likely", "staff_privacy")

SCHEMA = """
CREATE TABLE IF NOT EXISTS bar_remnants (
    doc_sha256 TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    gate TEXT NOT NULL,          -- cleared | withheld
    purpose TEXT,                -- label from bar_purpose (NULL if none)
    status TEXT,                 -- ok | irregular | no_core | page_edge
    detector_version INTEGER,
    -- cleared bars only (NULL when withheld):
    core_x0 INTEGER, core_y0 INTEGER, core_x1 INTEGER, core_y1 INTEGER,
    top_px INTEGER, bottom_px INTEGER, left_px INTEGER, right_px INTEGER,  -- glyph remnant px
    n_remnants INTEGER,
    bar_h_rel REAL,              -- core height / line ink height
    detail TEXT,                 -- JSON: modes, remnants (edge, kind, px, ink, depth, runs), metrics
    computed_at REAL,
    PRIMARY KEY (doc_sha256, page_no, idx)
);
CREATE TABLE IF NOT EXISTS remnant_survey (
    key TEXT PRIMARY KEY,        -- aggregate name
    value TEXT,                  -- JSON
    computed_at REAL
);
"""


def connect(path=DEFAULT_DB) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=60)
    con.execute("PRAGMA busy_timeout = 60000")
    con.executescript(SCHEMA)
    return con


def load_gate(con: sqlite3.Connection) -> dict:
    """{(sha, page, idx): purpose} from bar_purpose if it exists (column names tolerant)."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') "
                       "AND name='bar_purpose'").fetchone():
        return {}
    cols = [r[1] for r in con.execute("PRAGMA table_info(bar_purpose)")]
    pick = lambda *names: next((c for c in names if c in cols), None)  # noqa: E731
    c_sha = pick("doc_sha256", "sha256", "doc")
    c_pg = pick("page_no", "page")
    c_idx = pick("idx", "bar_idx", "bar")
    c_lab = pick("purpose", "label", "class", "purpose_label")
    if not all((c_sha, c_pg, c_idx, c_lab)):
        return {}
    geo = all(c in cols for c in ("bar_x", "bar_y", "bar_w", "bar_h"))
    q = (f"SELECT p.{c_sha}, p.{c_pg}, p.{c_idx}, p.{c_lab}"
         + (", p.bar_x, p.bar_y, p.bar_w, p.bar_h, b.x, b.y, b.w, b.h" if geo else "")
         + f" FROM bar_purpose p JOIN bars b ON b.doc_sha256 = p.{c_sha} AND b.page_no = p.{c_pg}"
         f" AND b.idx = p.{c_idx}")
    out = {}
    for r in con.execute(q):
        # a label whose recorded bar geometry no longer matches (re-ingest drift) does not clear
        if geo and tuple(r[4:8]) != tuple(r[8:12]):
            continue
        out[(r[0], int(r[1]), int(r[2]))] = r[3]
    return out


def _gray(blob: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(blob))
    if im.mode == "L":
        return np.array(im)
    return np.array(im.convert("RGB").convert("L"))


def iter_pages(con):
    for sha, pno, blob in con.execute(
            "SELECT doc_sha256, page_no, img_bytes FROM pages ORDER BY doc_sha256, page_no"):
        yield sha, pno, blob


def page_inputs(con, sha, pno):
    bars = con.execute(
        "SELECT idx, x, y, w, h, bg, line_id FROM bars WHERE doc_sha256=? AND page_no=? ORDER BY idx",
        (sha, pno)).fetchall()
    words = con.execute("SELECT x0, y0, x1, y1 FROM words WHERE doc_sha256=? AND page_no=?",
                        (sha, pno)).fetchall()
    lines = {r[0]: r[1:] for r in con.execute(
        "SELECT line_id, x0, y0, x1, y1 FROM lines WHERE doc_sha256=? AND page_no=?", (sha, pno))}
    return bars, words, lines


def _overlaps(box, rect, min_px: float = 2.0) -> bool:
    a0, b0, a1, b1 = box
    x0, y0, x1, y1 = rect
    ox = min(a1, x1) - max(a0, x0)
    oy = min(b1, y1) - max(b0, y0)
    return ox > min_px and oy > 0.5 * min(b1 - b0, y1 - y0)


def _line_for(rect, line_id, lines):
    if line_id is not None and line_id in lines:
        return lines[line_id]
    # standalone bar: any line band overlapping >= half the bar height (metrics only)
    x0, y0, x1, y1 = rect
    best, bo = None, 0.0
    for ln in lines.values():
        ov = min(ln[3], y1) - max(ln[1], y0)
        if ov > bo:
            best, bo = ln, ov
    return best if best is not None and bo >= 0.5 * (y1 - y0) else None


def analyse_page(gray, bars, words, lines, thr):
    """Yield (bar_idx, BarResult, line_known) for every bar on a page."""
    rects = {}
    for idx, x, y, w, h, bg, lid in bars:
        r, _ = core_rect(gray, x, y, w, h)
        rects[idx] = r if r is not None else (x, y, x + w, y + h)
    all_rects = list(rects.values())
    for idx, x, y, w, h, bg, lid in bars:
        rect = rects[idx]
        others = [r for j, r in rects.items() if j != idx]
        explain = [wb for wb in words if not _overlaps(wb, rect) and not any(_overlaps(wb, r) for r in others)]
        overlap = [wb for wb in words if _overlaps(wb, rect)]
        ln = _line_for(rect, lid, lines)
        m = line_metrics(gray, ln, all_rects, bg or 255.0) if ln is not None else None
        res = analyse_bar(gray, (x, y, w, h), bg=bg or 255.0, other_rects=others,
                          explain_boxes=explain, overlap_boxes=overlap, metrics=m, thr=thr)
        yield idx, res


H_BINS = [(0, 0.7, "<0.70"), (0.7, 0.85, "0.70-0.85"), (0.85, 1.0, "0.85-1.00"),
          (1.0, 1.15, "1.00-1.15"), (1.15, 99, ">=1.15")]


def _hbin(rel):
    if rel is None:
        return "no_line"
    for a, b, name in H_BINS:
        if a <= rel < b:
            return name
    return "no_line"


class Survey:
    """Aggregate-only counters (safe for withheld bars)."""

    def __init__(self):
        self.n = defaultdict(int)
        self.by_h = defaultdict(lambda: defaultdict(int))
        self.kinds = defaultdict(int)
        self.px_hist = defaultdict(int)
        self.cover = defaultdict(int)

    def add(self, gate, res):
        self.n["bars"] += 1
        self.n[f"gate_{gate}"] += 1
        self.n[f"status_{res.status}"] += 1
        if res.status != "ok":
            return
        self.n["stepped"] += res.steps > 0
        s = res.edge_summary(glyph_only=True)
        m = res.metrics
        rel = None
        if m is not None:
            rel = (res.rect[3] - res.rect[1]) / max(m.height, 1)
            self.cover["top_below_ink_top"] += res.rect[1] > m.ink_top
            self.cover["top_below_xheight"] += res.rect[1] > m.xh_top
            self.cover["bottom_above_ink_bot"] += res.rect[3] - 1 < m.ink_bot
            self.cover["bottom_above_baseline"] += res.rect[3] - 1 < m.baseline
            self.cover["with_metrics"] += 1
        hb = _hbin(rel)
        any_e = False
        tot = 0
        for e in EDGES:
            if s[e]["n"]:
                self.n[f"edge_{e}"] += 1
                self.by_h[hb][e] += 1
                any_e = True
                tot += s[e]["px"]
            for k, c in s[e]["kinds"].items():
                self.kinds[f"{e}:{k}"] += c
        for r in res.remnants:
            if r.kind not in GLYPH_KINDS:
                self.kinds[f"{r.edge}:{r.kind}"] += 1
        self.by_h[hb]["bars"] += 1
        # informative: a glyph remnant reaching >= 2 px out or with >= 7 px of ink
        # (1-px marks inside the bar's own AA row mostly give only x positions)
        if any(r.kind in GLYPH_KINDS and (r.depth >= 2 or r.n_px >= 7) for r in res.remnants):
            self.n["ok_informative"] += 1
            self.by_h[hb]["informative"] += 1
        if any_e:
            self.n["ok_any"] += 1
            self.by_h[hb]["any"] += 1
            b = "1-4" if tot < 5 else "5-14" if tot < 15 else "15-39" if tot < 40 else ">=40"
            self.px_hist[b] += 1
            if tot >= 15:
                self.n["ok_ge15px"] += 1
                self.by_h[hb]["ge15px"] += 1
        self.n["ok"] += 1

    def as_dict(self):
        ok = max(self.n["ok"], 1)
        return {
            "counts": dict(self.n),
            "share_ok_with_remnant": {e: round(self.n[f"edge_{e}"] / ok, 4) for e in EDGES}
            | {"any": round(self.n["ok_any"] / ok, 4), "any_ge15px": round(self.n["ok_ge15px"] / ok, 4),
               "informative": round(self.n["ok_informative"] / ok, 4)},
            "by_bar_h_over_line_h": {k: dict(v) for k, v in sorted(self.by_h.items())},
            "kinds": dict(sorted(self.kinds.items())),
            "glyph_px_per_bar_hist": dict(self.px_hist),
            "coverage_vs_line": dict(self.cover),
        }


def rejected_candidates(gray, bars, thr):
    """Bar-like dark shapes that ingest did not accept as bars (aggregate use only).

    Ingest requires the thresholded component to fill >= 70% of its bbox; glyph ink
    attached to a bar (the very remnants measured here) lowers that fill, so bars with
    large remnants can be missed. Candidates: components whose 5x5-opened core is at
    least 8 x 6 px with >= 60 px, fills >= 90% of its bbox, is at most 40 px tall, and
    does not overlap an accepted bar.
    """
    import cv2

    from ingest.bars import DARK_T
    binary = (gray < DARK_T).astype(np.uint8)
    op = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=4)
    taken = np.zeros(gray.shape, bool)
    for _, x, y, w, h, *_r in bars:
        taken[y:y + h, x:x + w] = True
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if h < 8 or w < 6 or a < 60 or h > 40 or a < 0.9 * w * h:
            continue
        if taken[y:y + h, x:x + w].any():
            continue
        out.append(analyse_bar(gray, (x - 1, y - 1, w + 2, h + 2), thr=thr))
    return out


def learn_from_corpus(con, max_bars: int = 2000) -> dict:
    samples = []
    for sha, pno, blob in iter_pages(con):
        gray = _gray(blob)
        for idx, x, y, w, h, bg, lid in con.execute(
                "SELECT idx, x, y, w, h, bg, line_id FROM bars WHERE doc_sha256=? AND page_no=?", (sha, pno)):
            c = bar_core(gray, x, y, w, h)
            if c is None or c.x0 < 3 or c.y0 < 3 or c.x1 > gray.shape[1] - 3 or c.y1 > gray.shape[0] - 3:
                continue
            samples.append((gray, c))
        if len(samples) >= max_bars:
            break
    return learn_aa(samples)


def run(db=DEFAULT_DB, out_dir=OUT_DIR, verbose=True) -> dict:
    con = connect(db)
    t0 = time.time()
    aa = learn_from_corpus(con)
    thr = aa["thr"]
    gate = load_gate(con)
    survey_all, survey_cleared, survey_rejected = Survey(), Survey(), Survey()
    rows = []
    now = time.time()
    for sha, pno, blob in iter_pages(con):
        gray = _gray(blob)
        bars, words, lines = page_inputs(con, sha, pno)
        for idx, res in analyse_page(gray, bars, words, lines, thr):
            purpose = gate.get((sha, pno, idx))
            g = "cleared" if purpose in CLEARED else "withheld"
            survey_all.add(g, res)
            if g == "cleared":
                survey_cleared.add(g, res)
                s = res.edge_summary(glyph_only=True)
                m = res.metrics
                rel = ((res.rect[3] - res.rect[1]) / max(m.height, 1)) if (m and res.rect) else None
                rect = res.rect or (None,) * 4
                rows.append((sha, pno, idx, g, purpose, res.status, DETECTOR_VERSION, *rect,
                             s["top"]["px"], s["bottom"]["px"], s["left"]["px"], s["right"]["px"],
                             len(res.remnants), rel, json.dumps(res.to_json()), now))
            else:
                rows.append((sha, pno, idx, g, purpose, res.status, DETECTOR_VERSION,
                             *([None] * 11), now))
            del res  # withheld measurements are not kept beyond the aggregate
        for res in rejected_candidates(gray, bars, thr):
            survey_rejected.add("withheld", res)
    summary = {
        "detector_version": DETECTOR_VERSION,
        "aa_model": aa,
        "gate_table_present": bool(gate) or bool(con.execute(
            "SELECT 1 FROM sqlite_master WHERE name='bar_purpose'").fetchone()),
        "all_bars": survey_all.as_dict(),
        "cleared_bars": survey_cleared.as_dict(),
        "ingest_rejected_candidates": survey_rejected.as_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    with con:
        con.execute("DELETE FROM bar_remnants")
        con.executemany(f"INSERT INTO bar_remnants VALUES ({','.join('?' * 19)})", rows)
        con.execute("DELETE FROM remnant_survey")
        con.executemany("INSERT INTO remnant_survey VALUES (?,?,?)",
                        [(k, json.dumps(v), now) for k, v in summary.items()])
    con.close()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "survey.json").write_text(json.dumps(summary, indent=2))
    return summary
