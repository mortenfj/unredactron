"""End-to-end real-page self-test of candidate generation (ROADMAP Phase 3).

    uv run python -m candidates.selftest --e2e --n 300 [--shard 0/2]   # rows per shard
    uv run python -m candidates.selftest --e2e --summarize             # merge shards, print the report

VISIBLE text on real pages is hidden under painted bars and the real pipeline runs on it:

* names: visible spans of 1-3 capitalised tokens that match a lexicon person form, inside a fitted
  run (data/render/corpus_fit.parquet), sampled evenly over the run's fit quality
  (exact / good / fair / poor);
* emails: synthetic 'Name <local@domain>' (or a bare address) drawn with the line's fitted font into
  a real 'From:' / 'To:' / 'Cc:' header line in place of its value; the address is an attested pool
  address and the display name its owner's attested full name.

The bar is painted on the hidden text's advance box (the measured corpus style) with MuPDF's
anti-aliasing (17 horizontal samples per pixel, paint_bar), and the bar box handed on is the one
ingest would record (columns at least half covered). Samples come from a frozen copy of the
autofit runs (SNAPSHOT), skip lines that touch a real bar, and keep the page's paper gray. Then: slot typing (candidates.slots), the
leave-doc-out pool (candidates.loo: the test document's own attestations removed), and
candidates.generate.rank_bar (width fit, tiers, pixel evidence, ranking), the same code the
generator runs. Pixel evidence is computed on every fit quality for the diagnostics; the production
ranking (pixels on exact/good only) is recomputed from the stored features with the generator's own
assign_tiers / rank_score.

Samples are split by document into a tuning half and a held-out half (hash of the doc sha with a
fixed salt, decided before any tuning). Tune on the tuning half only.

Writes nothing to the database. Rows (numbers only, no text) go to data/candidates/ (gitignored);
only aggregate counts are printed. Docs in Data Set 8 and pages with victim_likely bars are skipped.
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import sqlite3
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from render.autofit import DB, OWord, load_db_page, spec_for
from render.engine import ENGINES

from . import generate as G
from . import loo as LOO
from . import pool as P
from .slots import ATTEMPTED, slot_type

OUT = P.ROOT / "data" / "candidates"
SPLIT_SALT = "cand-e2e-split-v1"     # fixed 2026-12-19, before any tuning
QUALITIES = ("exact", "good", "fair", "poor")
LABELS = ("From:", "To:", "Cc:", "CC:")
ROLE = {"name": "person name", "email": "email address of the sender or recipient"}
ALL_QUALITIES = QUALITIES + (None,)
MAX_PER_DOC = 2
DIAG_N_RERANK = 60   # pixel-scored fits on fair/poor lines (diagnostics only; the truth is always scored)


def split_of(sha: str) -> str:
    """'tune' or 'held', by document."""
    return "tune" if int(hashlib.sha256((SPLIT_SALT + sha).encode()).hexdigest()[:8], 16) % 2 == 0 else "held"


# ----------------------------------------------------------------------------------------- sampling
def _excluded(con) -> tuple[set, set, dict]:
    """Data Set 8 docs, pages with victim_likely bars, and every real bar's rows per page (sampled
    lines must not touch a real bar)."""
    docs = {r[0] for r in con.execute("SELECT sha256 FROM documents WHERE path LIKE '%VOL00008%'")}
    pages = {(s, int(p)) for s, p in con.execute(
        "SELECT DISTINCT doc_sha256, page_no FROM bar_purpose WHERE purpose = 'victim_likely'")}
    bars: dict = collections.defaultdict(list)
    for s, p, y, h in con.execute("SELECT doc_sha256, page_no, y, h FROM bars"):
        bars[(s, int(p))].append((float(y), float(y) + float(h)))
    return docs, pages, bars


def _touches_bar(bars: dict, sha: str, pg: int, ws: list[dict]) -> bool:
    b, size = ws[0]["baseline"], ws[0]["size_px"]
    y0, y1 = b - 0.9 * size, b + 0.4 * size
    return any(by0 < y1 and by1 > y0 for by0, by1 in bars.get((sha, pg), ()))


SNAPSHOT = OUT / "e2e_fit_snapshot.parquet"


def _fit_frame() -> pd.DataFrame:
    """Fitted runs to sample from: a frozen copy (data/candidates/e2e_fit_snapshot.parquet) so the sample
    stays the same while render.autofit refits the corpus; made from corpus_fit.parquet when missing."""
    if not SNAPSHOT.exists():
        import shutil
        OUT.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(P.ROOT / "data" / "render" / "corpus_fit.parquet", SNAPSHOT)
    return pd.read_parquet(SNAPSHOT, columns=["sha", "page", "line_id", "font", "size_px", "baseline", "quality",
                                              "words_json"])


def _cap_token(t: str) -> bool:
    return len(t) >= 2 and t[0].isupper() and any(c.isalpha() for c in t)


def _lines(fit: pd.DataFrame, seed: int) -> list[tuple[tuple, list[dict]]]:
    """Fitted lines in random order: ((sha, page, line_id), words sorted by pen, each with its run's
    font/size/baseline/quality)."""
    by: dict = collections.defaultdict(list)
    for r in fit.itertuples(index=False):
        for w in json.loads(r.words_json):
            by[(r.sha, int(r.page), int(r.line_id))].append(
                {**w, "font": r.font, "size_px": float(r.size_px), "baseline": int(r.baseline), "quality": r.quality})
    keys = sorted(by)
    random.Random(seed).shuffle(keys)
    return [(k, sorted(by[k], key=lambda w: w["pen0"])) for k in keys]


def _worst(qs) -> str:
    return max(qs, key=QUALITIES.index)


def sample_names(lines, n: int, seed: int, ex_docs: set, ex_pages: set, bars: dict) -> list[dict]:
    """Spans of 1-3 capitalised tokens matching a pool name form, with a visible word next to them on
    the line; even over quality (worst run quality of the span and its neighbours); multi-token spans
    preferred (single tokens kept with probability 0.35)."""
    words = set(P.pool("name").words) - P.nodot_forms()
    rng = random.Random(seed)
    per_q = {q: int(np.ceil(n / len(QUALITIES))) for q in QUALITIES}
    got, out, used, per_doc = collections.Counter(), [], set(), collections.Counter()
    for (sha, pg, lid), ws in lines + [((None, None, None), None)] + lines:   # second pass: any quality
        if sha is None:
            per_q = {q: n for q in QUALITIES}
            continue
        if sum(got.values()) >= n:
            break
        if sha in ex_docs or (sha, pg) in ex_pages or (sha, pg) in used or per_doc[sha] >= MAX_PER_DOC:
            continue
        if _touches_bar(bars, sha, pg, ws):
            continue
        spans = []
        for j in range(len(ws)):
            for k in range(j + 1, min(len(ws), j + 3) + 1):
                toks = [w["text"] for w in ws[j:k]]
                if not all(_cap_token(t) for t in toks):
                    break
                text = " ".join(toks)
                if len(text) >= 3 and text in words and (j > 0 or k < len(ws)) and \
                        all(ws[i + 1]["pen0"] - ws[i]["pen1"] < 12 for i in range(j, k - 1)):
                    spans.append((k - j, j, k))
        if not spans:
            continue
        best = max(s[0] for s in spans)
        if best == 1 and rng.random() > 0.35:
            continue
        _, j, k = rng.choice([s for s in spans if s[0] == best])
        q = _worst([w["quality"] for w in ws[max(0, j - 1):k + 1]])
        if got[q] >= per_q[q]:
            continue
        span = ws[j:k]
        out.append({"kind": "name", "sha": sha, "page": pg, "line_id": lid, "run_quality": q,
                    "truth": " ".join(w["text"] for w in span), "hidden": [w["idx"] for w in span],
                    "pen0": span[0]["pen0"], "pen1": span[-1]["pen1"], "n_tokens": k - j,
                    "font": span[0]["font"], "size_px": span[0]["size_px"], "baseline": span[0]["baseline"]})
        used.add((sha, pg))
        per_doc[sha] += 1
        got[q] += 1
    return out


def _address_choices() -> list[tuple[str, str]]:
    """(address, owner's attested full name) for attested single-owner pool addresses."""
    pl = P.pool("email")
    v = P._variants()
    full = v[(v.kind == "full") & v.attested].sort_values("n_total", ascending=False).drop_duplicates("person_key")
    name_of = dict(zip(full.person_key, full.variant))
    out = []
    for w, s, p in zip(pl.words, pl.source, pl.person):
        if s == "lexicon" and p and p in name_of and "@" in w and w.isascii() and name_of[p].isascii():
            out.append((w, name_of[p]))
    return sorted(out)


def sample_emails(lines, n: int, seed: int, ex_docs: set, ex_pages: set, bars: dict) -> list[dict]:
    rng = random.Random(seed + 1)
    choices = _address_choices()
    per_q = {q: int(np.ceil(n / len(QUALITIES))) for q in QUALITIES}
    got, out, used, per_doc = collections.Counter(), [], set(), collections.Counter()
    for (sha, pg, lid), ws in lines + [((None, None, None), None)] + lines:   # second pass: any quality
        if sha is None:
            per_q = {q: n for q in QUALITIES}
            continue
        if sum(got.values()) >= n:
            break
        if sha in ex_docs or (sha, pg) in ex_pages or (sha, pg) in used or per_doc[sha] >= MAX_PER_DOC:
            continue
        if _touches_bar(bars, sha, pg, ws):
            continue
        if len(ws) < 2 or ws[0]["text"] not in LABELS:
            continue
        val = ws[1:]
        q = val[0]["quality"]
        if got[q] >= per_q[q] or val[0]["font"].endswith("_bold"):
            continue
        addr, name = rng.choice(choices)
        with_name = rng.random() < 0.75
        out.append({"kind": "email", "sha": sha, "page": pg, "line_id": lid, "run_quality": q,
                    "truth": addr, "display": name if with_name else None, "ocr_brackets": rng.random() < 0.5,
                    "hidden": [w["idx"] for w in val], "label_pen1": ws[0]["pen1"], "pen0": val[0]["pen0"],
                    "pen1": val[-1]["pen1"], "font": val[0]["font"], "size_px": val[0]["size_px"],
                    "baseline": val[0]["baseline"], "n_tokens": 1})
        used.add((sha, pg))
        per_doc[sha] += 1
        got[q] += 1
    return out


def sample(con, n: int, seed: int) -> list[dict]:
    ex_docs, ex_pages, bars = _excluded(con)
    lines = _lines(_fit_frame(), seed)
    n_email = n // 3
    names = sample_names(lines, n - n_email, seed, ex_docs, ex_pages, bars)
    emails = sample_emails(lines, n_email, seed, ex_docs, ex_pages, bars)
    out = names + emails
    random.Random(seed).shuffle(out)
    for k, t in enumerate(out):
        t["sid"] = k
        t["split"] = split_of(t["sha"])
    return out


# ------------------------------------------------------------------------------------- page edits
def _cover(i: int, lo: float, hi: float, q: int) -> float:
    pos = i + np.arange(q) / q
    return float(((pos >= lo) & (pos < hi)).mean())


def paint_bar(gray: np.ndarray, x0f: float, x1f: float, y0, y1, q: int | None = None) -> np.ndarray:
    """Solid black bar [x0f, x1f) x [y0, y1), anti-aliased as MuPDF rasterises a filled rectangle: a pixel's
    coverage is the share of its sample positions (i + k/q; q = gap.bars.QX across, QY down) inside the
    rectangle, and the paper keeps the rest (gray * (1 - coverage)). Integer y0/y1 give whole rows."""
    from gap.bars import QX, QY
    q = q or QX
    g = gray.astype(np.float64)
    ry = [(j, _cover(j, y0, y1, QY)) for j in range(max(0, int(np.floor(y0))), min(g.shape[0], int(np.ceil(y1)) + 1))]
    ry = [(j, c) for j, c in ry if c > 0]
    a, b = int(np.floor(x0f)), int(np.ceil(x1f))
    for i in range(max(0, a), min(g.shape[1], b + 1)):
        cx = _cover(i, x0f, x1f, q)
        if cx > 0:
            for j, cy in ry:
                g[j, i] *= 1.0 - cx * cy
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


# Real bars on exact-fit lines cover the font's line box: top at 0.998 x ascent above the baseline,
# bottom at 0.989 x descent below it (medians over cleared bars, bar_gap; 5-95%: 0.96-1.11 / 0.99-2.3),
# so descender and ascender tips that reach past the box show in the half-covered edge rows.
# "ink" is the earlier style: whole rows one past the ink (nothing peeks out vertically).
BAR_STYLE = "line_box"
LINE_BOX_TOP, LINE_BOX_BOTTOM = 0.998, 0.989
INTERIOR_COVER = 0.85      # ingest: a row/column counts as bar interior when darker than DARK_T (~85% covered)


# Real bar edges are not rasterised exactly as modelled: over ink-free edge pixels of cleared bars on
# exact/good fits, 67% match to the level and the rest are off by 3-8 levels (none more; rms 2.7), while
# fully visible ink-free pixels always match. "real" edges reproduce that: each edge independently, with
# probability EDGE_ERR_P, has its partly covered pixels offset by +-3..8 levels along its length.
EDGE_STYLE = "real"
EDGE_ERR_P = 0.33
EDGE_ERR_LEVELS = (3, 8)


def edge_errors(gray: np.ndarray, x0f: float, x1f: float, y0: float, y1: float, seed: int) -> np.ndarray:
    if EDGE_STYLE != "real":
        return gray
    from gap.bars import QX, QY
    rng = np.random.default_rng(seed)
    g = gray.astype(np.float64)
    H, W = g.shape
    xs = range(max(0, int(np.floor(x0f))), min(W, int(np.ceil(x1f)) + 1))
    ys = range(max(0, int(np.floor(y0))), min(H, int(np.ceil(y1)) + 1))
    cx = {i: _cover(i, x0f, x1f, QX) for i in xs}
    cy = {j: _cover(j, y0, y1, QY) for j in ys}
    part = lambda c: 0.02 < c < 0.995                           # noqa: E731
    edges = {"left": [(j, i) for i in xs if part(cx[i]) and i < (x0f + x1f) / 2 for j in ys if cy[j] > 0.02],
             "right": [(j, i) for i in xs if part(cx[i]) and i >= (x0f + x1f) / 2 for j in ys if cy[j] > 0.02],
             "top": [(j, i) for j in ys if part(cy[j]) and j < (y0 + y1) / 2 for i in xs if cx[i] > 0.02],
             "bottom": [(j, i) for j in ys if part(cy[j]) and j >= (y0 + y1) / 2 for i in xs if cx[i] > 0.02]}
    for name in ("left", "right", "top", "bottom"):
        if rng.random() < EDGE_ERR_P and edges[name]:
            off = float(rng.integers(EDGE_ERR_LEVELS[0], EDGE_ERR_LEVELS[1] + 1)) * (1 if rng.random() < 0.5 else -1)
            for j, i in edges[name]:
                g[j, i] += off
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


def bar_rows(font: str, size: float, base: float, ink_rows: tuple[int, int]) -> tuple[float, float]:
    """(y0, y1) of the bar to paint: the line box (fractional) or, for style 'ink', whole rows around the ink."""
    if BAR_STYLE == "ink":
        return ink_rows[0] - 1, ink_rows[1] + 1
    from gap.model import font_vmetrics
    from render.autofit import FONTS
    asc, desc = font_vmetrics(FONTS[font], float(size))
    y0, y1 = base - LINE_BOX_TOP * asc, base + LINE_BOX_BOTTOM * desc
    # a loose fit can misplace the box: never leave more than a 1 px tip of the ink uncovered
    return min(y0, ink_rows[0] + 1.0), max(y1, ink_rows[1] - 1.0)


def ingest_rows(y0: float, y1: float) -> tuple[int, int]:
    """Rows ingest would record as the bar: those covered at least INTERIOR_COVER."""
    from gap.bars import QY
    rows = [j for j in range(int(np.floor(y0)), int(np.ceil(y1)) + 1) if _cover(j, y0, y1, QY) >= INTERIOR_COVER]
    return (rows[0], rows[-1] + 1) if rows else (int(round(y0)), int(round(y1)))


def _ink_rows(gray: np.ndarray, x0: float, x1: float, y0: int, y1: int) -> tuple[int, int] | None:
    sub = gray[max(0, y0):y1, max(0, int(np.floor(x0))):int(np.ceil(x1))] < 160
    rows = np.flatnonzero(sub.any(1))
    return (max(0, y0) + int(rows[0]), max(0, y0) + int(rows[-1]) + 1) if len(rows) else None


def hide_name(page, t: dict):
    """Bar over the hidden span's advance box (covering its ink when the fit is loose)."""
    hid = set(t["hidden"])
    ws = [w for w in page.words if w.idx in hid]
    if not ws:
        return None
    ix0, ix1 = min(w.x0 for w in ws), max(w.x1 for w in ws)
    y0w, y1w = int(min(w.y0 for w in ws)), int(np.ceil(max(w.y1 for w in ws)))
    sub = page.gray[y0w:y1w + 1, max(0, int(ix0) - 2):int(np.ceil(ix1)) + 2] < 160
    cols, rows = np.flatnonzero(sub.any(0)), np.flatnonzero(sub.any(1))
    if not len(cols):
        return None
    ink0, ink1 = max(0, int(ix0) - 2) + cols[0], max(0, int(ix0) - 2) + cols[-1] + 1
    x0f, x1f = float(t["pen0"]), float(t["pen1"])
    if t["run_quality"] in ("fair", "poor"):     # loose fit: the bar must still cover the ink
        x0f, x1f = min(x0f, float(ink0)), max(x1f, float(ink1))
    y0, y1 = bar_rows(t["font"], t["size_px"], t["baseline"], (y0w + int(rows[0]), y0w + int(rows[-1]) + 1))
    gray = edge_errors(paint_bar(page.gray, x0f, x1f, y0, y1), x0f, x1f, y0, y1, int(t.get("sid", 0)))
    words = [w for w in page.words if w.idx not in hid]
    return (gray, words, x0f, x1f) + ingest_rows(y0, y1)


def draw_email(page, t: dict):
    """Replace a header line's value with 'Name <addr>' (or 'addr') and bar the address."""
    spec = spec_for(t["font"], float(t["size_px"]))
    size, base = float(t["size_px"]), int(t["baseline"])
    hid = set(t["hidden"])
    old = [w for w in page.words if w.idx in hid]
    gray = page.gray.astype(np.float64)
    ya, yb = base - int(np.ceil(0.8125 * size)), base + int(np.ceil(0.3125 * size)) + 1
    xa = int(np.floor(t["pen0"])) - 1
    xb = int(np.ceil(max([t["pen1"]] + [w.x1 for w in old]))) + 3
    xa = max(xa, int(np.ceil(t["label_pen1"])) + 1)
    band = gray[max(0, ya):yb, xa:xb]
    vals, cnt = np.unique(np.rint(band), return_counts=True)
    paper = float(vals[np.argmax(cnt)]) if band.size else 255.0     # paper gray (not always 255)
    gray[max(0, ya):yb, xa:xb] = paper
    text = f"{t['display']} <{t['truth']}>" if t["display"] else t["truth"]
    r = ENGINES["freetype"].render_line(text, spec, (float(t["pen0"]), base))
    h, w = r.coverage.shape
    if r.left < 0 or r.left + w > gray.shape[1] or r.top < 0 or r.top + h > gray.shape[0]:
        return None
    gray[r.top:r.top + h, r.left:r.left + w] *= 1.0 - r.coverage
    gray = np.clip(np.round(gray), 0, 255).astype(np.uint8)
    t["paper"] = paper
    pens = r.pens
    a = text.index(t["truth"])
    b = a + len(t["truth"])
    x0f, x1f = float(pens[a]), float(pens[b])
    rows = _ink_rows(gray, x0f, x1f, ya, yb)
    if rows is None:
        return None
    y0, y1 = bar_rows(t["font"], size, base, rows)
    gray = edge_errors(paint_bar(gray, x0f, x1f, y0, y1), x0f, x1f, y0, y1, int(t.get("sid", 0)))
    # OCR words: the display name's tokens, optionally '<' and '>' as separate words
    keep = [w for w in page.words if w.idx not in hid]
    nxt = max([w.idx for w in page.words] + [0]) + 1
    yw0, yw1 = (min(w.y0 for w in old), max(w.y1 for w in old)) if old else (y0, y1)
    new = []
    pos = 0
    if t["display"]:
        for tok in t["display"].split(" "):
            i = text.index(tok, pos)
            pos = i + len(tok)
            new.append(OWord(nxt + len(new), tok, float(pens[i]), yw0, float(pens[i + len(tok)]), yw1, t["line_id"]))
        if t["ocr_brackets"]:
            new.append(OWord(nxt + len(new), "<", float(pens[a - 1]), yw0, float(pens[a]), yw1, t["line_id"]))
            new.append(OWord(nxt + len(new), ">", float(pens[b]), yw0, float(pens[b + 1]), yw1, t["line_id"]))
    return (gray, keep + new, x0f, x1f) + ingest_rows(y0, y1)


# --------------------------------------------------------------------------------------- one sample
_VIEWS: dict = {}


def _view(slot: str, doc: str):
    k = (slot, LOO.doc_key(doc))
    if k not in _VIEWS:
        if len(_VIEWS) > 16:
            _VIEWS.clear()
        _VIEWS[k] = LOO.view(slot, doc)
    return _VIEWS[k]


def run_sample(con, t: dict, n_rerank: int = G.N_RERANK) -> tuple[dict, pd.DataFrame | None]:
    page = load_db_page(con, t["sha"], t["page"])
    row = {k: t[k] for k in ("sid", "kind", "split", "run_quality", "n_tokens")}
    row.update(doc_hash=hashlib.sha256(t["sha"].encode()).hexdigest()[:12], ok=False, bar_style=BAR_STYLE,
               edge_style=EDGE_STYLE)
    edit = hide_name(page, t) if t["kind"] == "name" else draw_email(page, t)
    if edit is None:
        row["fail"] = "edit"
        return row, None
    gray, words, x0f, x1f, y0, y1 = edit
    line = sorted((w for w in words if w.line_id == t["line_id"]), key=lambda w: w.x0)
    lt = next((w.text for w in reversed(line) if w.x1 <= x0f + 1), None)
    rt = next((w.text for w in line if w.x0 >= x1f - 1), None)
    x = int(np.ceil(x0f - 0.5))          # ingest boxes: columns at least half covered
    bar = {"doc_sha256": None, "page_no": t["page"], "idx": 0, "x": x, "y": int(y0), "w": int(np.floor(x1f + 0.5)) - x,
           "h": int(y1 - y0), "line_id": t["line_id"], "n_parts": 1, "left_word_text": lt, "right_word_text": rt,
           "role": ROLE[t["kind"]]}
    page2 = replace(page, gray=gray, words=words)
    slot = slot_type(bar["role"], lt, rt)
    row.update(slot=slot, slot_ok=slot == t["kind"], has_left=lt is not None, has_right=rt is not None)
    if slot not in ATTEMPTED or slot in ("phone", "address"):
        row["fail"] = "slot"
        return row, None
    pslot = G.pool_slot(slot, page2, bar)
    view = _view(pslot, page.doc)
    pl = P.pool(pslot)
    truth = t["truth"].upper() if pslot == "name_upper" else t["truth"]
    ti = LOO._word_index(pslot).get(truth)
    row.update(in_full_pool=ti is not None, in_pool=bool(ti is not None and view.keep[ti]),
               loo_dropped=view.n_dropped, loo_reduced=view.n_reduced)
    t0 = time.time()
    try:
        rk = G.rank_bar(bar, page2, slot, view=view, flank=False, pixels=True, n_rerank=n_rerank,
                        pixel_qualities=ALL_QUALITIES, always_score=[ti] if ti is not None else [],
                        diag_n_rerank=DIAG_N_RERANK)
    except Exception as e:  # noqa: BLE001
        row["fail"] = f"error:{type(e).__name__}"
        return row, None
    row["secs"] = round(time.time() - t0, 2)
    if rk.status != "ok":
        row["fail"] = rk.status
        return row, None
    est = rk.est
    tw = None
    if ti is not None:
        tw = float(rk.err[ti])
    row.update(ok=True, font=rk.font, font_est=est["font"], face_probe=json.dumps(rk.pixel.get("face_probe")),
               size=float(est["size_px"]), quality=str(rk.quality),
               left_q=str(est.get("left_quality")), right_q=str(est.get("right_quality")),
               gap_status=str(est.get("status")), sigma=float(est["sigma_px"]), tol=rk.tol,
               absorbed=json.dumps(est.get("absorbed") or {}), prefix_empty=rk.pre == "", suffix_len=len(rk.suf),
               truth_err=tw, truth_fits=bool(ti is not None and rk.keep[ti] and abs(tw) <= rk.tol),
               n_fit=int(len(rk.fit)), pixel_status=rk.pixel.get("status"), pixel_n=rk.pixel.get("n_scored"),
               pixel_secs=rk.pixel.get("secs"), pixel_ctx_quality=str(rk.pixel.get("pixel_context_quality")),
               n_ctx=len(rk.ctx))
    feats = pd.DataFrame({"sid": t["sid"], "err": rk.err[rk.fit], "ndocs": rk.n_docs[rk.fit],
                          "prior": rk.prior[rk.fit], "in_ctx": rk.in_ctx, "in_doc": rk.in_doc, "llr": rk.llr,
                          "offset": rk.offset, "truth": rk.fit == (ti if ti is not None else -1)})
    feats["llr_prod"] = feats.llr
    feats["text"] = [rk.pl.words[i] for i in rk.fit]       # pool entries (visible-text self-test only)
    hb = rk.pixel.get("hist_by_text") or {}
    feats["hist"] = [json.dumps(hb.get(rk.pl.words[i])) if rk.pl.words[i] in hb else None for i in rk.fit]
    row["baseline_hists"] = json.dumps(rk.pixel.get("baseline_hists"))
    if row["truth_fits"]:
        k = int(np.flatnonzero(rk.fit == ti)[0])
        wr = int((np.abs(rk.err[rk.fit]) < abs(tw)).sum()) + 1
        # the truth is always pixel-scored here (diagnostics); the generator scores it only when it is
        # among the N_RERANK nearest widths or a supported-tier fit: the production ranking uses that
        natural = wr <= n_rerank or bool(rk.seen[k] and (rk.in_ctx[k] or rk.in_doc[k]))
        if not natural:
            feats.loc[feats.index[k], "llr_prod"] = np.nan
        row.update(truth_llr=None if not np.isfinite(rk.llr[k]) else float(rk.llr[k]),
                   truth_offset=None if not np.isfinite(rk.offset[k]) else float(rk.offset[k]),
                   truth_width_rank=wr, truth_natural=natural)
    return row, feats


# ---------------------------------------------------------------------------------------- ranking
def production_rank(f: pd.DataFrame, sigma: float, quality: str, weights: dict | None = None,
                    qualities=G.PIXEL_QUALITIES) -> int | None:
    """Rank of the truth under the generator's own tiering/scoring (pixels only where they apply)."""
    if not f.truth.any():
        return None
    col = f.llr_prod if "llr_prod" in f else f.llr
    apply = quality in qualities and np.isfinite(col.to_numpy()).any()
    llr = col.to_numpy() if apply else np.full(len(f), np.nan)
    tier = G.assign_tiers(f.ndocs.to_numpy() > 0, f.in_ctx.to_numpy(), f.in_doc.to_numpy(), llr, apply)
    score = G.rank_score(f.err.to_numpy(), sigma, llr, f.ndocs.to_numpy(), f.prior.to_numpy(),
                         f.in_ctx.to_numpy(), f.in_doc.to_numpy(), weights)
    order = np.lexsort((-score, -tier))
    return int(np.flatnonzero(f.truth.to_numpy()[order])[0]) + 1


def add_ranks(rows: pd.DataFrame, feats: pd.DataFrame, weights: dict | None = None, qualities=G.PIXEL_QUALITIES):
    by = dict(tuple(feats.groupby("sid")))
    ranks = []
    for r in rows.itertuples():
        f = by.get(r.sid)
        ranks.append(production_rank(f, r.sigma, r.quality, weights, qualities)
                     if (f is not None and r.ok and r.truth_fits) else None)
    return rows.assign(rank=pd.array(ranks, dtype="Int64"))


def _stats(g: pd.DataFrame) -> dict:
    ok = g[g.ok]
    rk = ok["rank"].astype("float")
    d = {"n": int(len(g)), "estimated": int(len(ok)),
         "in_pool": round(float(g.in_pool.fillna(False).mean()), 3) if len(g) else None,
         "truth_fits": round(float(ok.truth_fits.mean()), 3) if len(ok) else None,
         "top1": round(float((rk == 1).sum() / max(len(g), 1)), 3),
         "top20": round(float((rk <= 20).sum() / max(len(g), 1)), 3),
         "median_rank": float(np.nanmedian(rk)) if rk.notna().any() else None}
    sc = ok[ok.truth_llr.notna()] if "truth_llr" in ok else ok.iloc[:0]
    if len(sc):
        d["truth_llr_lt_m3"] = round(float((sc.truth_llr < -3).mean()), 3)
        d["truth_llr_gt0"] = round(float((sc.truth_llr > 0).mean()), 3)
        d["n_llr"] = int(len(sc))
    return d


def summarize(rows: pd.DataFrame, feats: pd.DataFrame, weights: dict | None = None) -> dict:
    rows = add_ranks(rows, feats, weights)
    out: dict = {}
    for split in ("tune", "held"):
        s = rows[rows.split == split]
        rep = {"all": _stats(s)}
        for k in ("name", "email"):
            rep[k] = _stats(s[s.kind == k])
        for q in QUALITIES + ("None",):
            g = s[s.quality == q]
            if len(g):
                rep[f"quality={q}"] = _stats(g)
        for f in sorted(s.font.dropna().unique()):
            rep[f"font={f}"] = _stats(s[s.font == f])
        out[split] = rep
    fails = collections.Counter(rows.fail.dropna()) if "fail" in rows else {}
    out["fails"] = dict(fails)
    out["slot_ok"] = round(float(rows.slot_ok.fillna(False).mean()), 3) if "slot_ok" in rows else None
    if "secs" in rows:
        out["median_secs"] = float(rows.secs.median())
    return out


# -------------------------------------------------------------------------------------------- main
def run(n: int = 300, seed: int = 7, shard: tuple[int, int] = (0, 1), db=DB, n_rerank: int = G.N_RERANK,
        tag: str = "") -> None:
    from evidence import pixels as PX
    PX.DIAG = True          # residual histograms per scored candidate, for offline noise-model work
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=300)
    con.execute("PRAGMA busy_timeout = 300000")
    targets = sample(con, n, seed)
    i, k = shard
    targets = [t for t in targets if t["sid"] % k == i]
    print(f"samples: {len(targets)} (shard {i}/{k}), kinds {dict(collections.Counter(t['kind'] for t in targets))}",
          flush=True)
    rows, feats = [], []
    t0 = time.time()
    suffix = f"{tag}_{i}of{k}" if k > 1 or tag else ""
    for j, t in enumerate(targets):
        try:
            r, f = run_sample(con, t, n_rerank)
        except sqlite3.OperationalError:
            continue
        rows.append(r)
        if f is not None:
            feats.append(f)
        if (j + 1) % 10 == 0 or j + 1 == len(targets):
            print(f"  {j + 1}/{len(targets)} {time.time() - t0:.0f}s", flush=True)
            _save(rows, feats, suffix)
    con.close()


def _save(rows, feats, suffix: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / f"selftest_e2e_rows{suffix}.parquet", index=False)
    if feats:
        pd.concat(feats).to_parquet(OUT / f"selftest_e2e_cands{suffix}.parquet", index=False)


def load(tag: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    rf = sorted(OUT.glob(f"selftest_e2e_rows{tag}_*of*.parquet")) or [OUT / f"selftest_e2e_rows{tag}.parquet"]
    cf = sorted(OUT.glob(f"selftest_e2e_cands{tag}_*of*.parquet")) or [OUT / f"selftest_e2e_cands{tag}.parquet"]
    rows = pd.concat([pd.read_parquet(f) for f in rf if f.exists()], ignore_index=True)
    feats = pd.concat([pd.read_parquet(f) for f in cf if f.exists()], ignore_index=True)
    return rows, feats


def report(tag: str = "", weights: dict | None = None) -> dict:
    rows, feats = load(tag)
    if len(list(OUT.glob(f"selftest_e2e_rows{tag}_*of*.parquet"))):   # merged copy of the shards
        rows.to_parquet(OUT / f"selftest_e2e_rows{tag}.parquet", index=False)
        feats.to_parquet(OUT / f"selftest_e2e_cands{tag}.parquet", index=False)
    out = summarize(rows, feats, weights)
    print(json.dumps(out, indent=1))
    return out
