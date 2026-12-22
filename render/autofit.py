"""Automatic line fitting over the ingested corpus (no hand transcriptions).

    uv run python -m render.autofit                       # all ingested pages -> data/render/corpus_fit.parquet
    uv run python -m render.autofit --doc EFTA00037366    # one document, verbose
    uv run python -m render.autofit --workers 6 --limit 50
    uv run python -m render.autofit --cleared             # pages with gate-cleared bars not yet fitted,
                                                          # appended to corpus_fit.parquet

Text hypothesis = the OCR text-layer words stored by ingest (words table). For every OCR line:

1. choose a render spec (font file + size) for the line: the page's earlier specs first, then
   the Phase 1 default (Times New Roman 16 px, MuPDF), then a font x size search when those fit
   poorly (sizes estimated from ink width, 0.5 pt steps at 96 dpi);
2. fit every visible word on its own (integer shifts x quarter-pixel phases, then 1/64 px);
   words that fit poorly try OCR variants (O/0, l/1/I, quote styles, rn/m, edge junk, ...) and
   the bold / regular counterpart, and keep the best by render error;
3. chain neighbouring words into runs when the fitted pens agree with the layout model
   (word + k spaces, kerning included), then refit each run as one string at 1/64 px,
   recording the feasible origin interval (pens are quantised to 1/4 px, so a range of origins
   renders identically).

Only visible text is fitted. Words under redaction bars (OCR misreadings of the bar) are dropped.
Output, one row per run: spec, origin interval, baseline, error stats, and per-word pens
(pen before the first glyph and after the last glyph's advance) used by gap/.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from render.engine import ENGINES, FontSpec, render_line
from render.fit import DEFAULT_SPEC, bar_mask
from render.page import REPO

DB = REPO / "data" / "unredactron.db"
OUT = REPO / "data" / "render"

# --------------------------------------------------------------------------- fonts
LIB = "/usr/share/fonts/truetype/liberation/"
FONTS = {
    "times": str(REPO / "fonts/fonts/times.ttf"),
    "times_bold": LIB + "LiberationSerif-Bold.ttf",  # metric-compatible stand-in (TNR Bold not available)
    "arial": str(REPO / "fonts/fonts/arial.ttf"),
    "arial_bold": LIB + "LiberationSans-Bold.ttf",
    "calibri": str(REPO / "fonts/fonts/calibri.ttf"),
    "courier": str(REPO / "fonts/fonts/cour.ttf"),
    "verdana": str(REPO / "fonts/fonts/verdana.ttf"),
    "garamond": str(REPO / "fonts/fonts/GARA.TTF"),
    "century": str(REPO / "fonts/fonts/CENTURY.TTF"),
    "cambria_bold": str(REPO / "fonts/fonts/cambriab.ttf"),
}
# Microsoft fonts copied locally into fonts/ms/ (gitignored, not redistributable): used when present.
# times_bold/arial_bold stay the Liberation stand-ins (the bench renders bold with them); the real
# faces are separate search fonts so a page picks whichever matches its pixels.
MS_FONTS = {"tnr_bold": "timesbd.ttf", "arial_bold_ms": "arialbd.ttf", "calibri_bold": "calibrib.ttf",
            "segoe": "segoeui.ttf", "segoe_bold": "segoeuib.ttf", "tahoma": "tahoma.ttf", "tahoma_bold": "tahomabd.ttf"}
for _k, _f in MS_FONTS.items():
    if (REPO / "fonts/ms" / _f).exists():
        FONTS[_k] = str(REPO / "fonts/ms" / _f)
FONT_NAME = {v: k for k, v in FONTS.items()}
BOLD_PAIR = {"times": "times_bold", "times_bold": "times", "arial": "arial_bold", "arial_bold": "arial"}
BOLD_PAIR.update({a: b for a, b in (("tnr_bold", "times"), ("arial_bold_ms", "arial"), ("calibri", "calibri_bold"),
                                     ("calibri_bold", "calibri"), ("segoe", "segoe_bold"), ("segoe_bold", "segoe"),
                                     ("tahoma", "tahoma_bold"), ("tahoma_bold", "tahoma")) if a in FONTS and b in FONTS})

# Fit-quality levels on mean absolute gray error over ink pixels (page or model ink), 0..255.
EXACT_MAE = 1.0     # Phase 1 sample lines: 0.05-0.3
GOOD_MAE = 6.0      # right font/size, minor glyph differences
FAIR_MAE = 15.0
VARIANT_MAX_MAE = 100.0  # words worse than this are another font/style, not an OCR slip


def spec_for(font: str, size_px: float) -> FontSpec:
    return replace(DEFAULT_SPEC, path=FONTS[font], size_px=round(size_px, 4))


def spec_key(spec: FontSpec) -> tuple[str, float]:
    return FONT_NAME.get(spec.path, Path(spec.path).name), round(spec.size_px, 3)


def quality(mae_ink: float) -> str:
    return ("exact" if mae_ink <= EXACT_MAE else "good" if mae_ink <= GOOD_MAE
            else "fair" if mae_ink <= FAIR_MAE else "poor")


# --------------------------------------------------------------------------- page loading
@dataclass
class OWord:
    idx: int
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    line_id: int


@dataclass
class DBPage:
    sha: str
    doc: str
    page_no: int
    gray: np.ndarray
    words: list[OWord]
    bars: list[dict]
    colorspace: str


def connect(path: Path | str = DB, readonly: bool = True) -> sqlite3.Connection:
    if readonly:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
    else:
        con = sqlite3.connect(str(path), timeout=60)
    con.execute("PRAGMA busy_timeout = 60000")
    return con


def decode_gray(img_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(img_bytes))
    if im.mode == "L":
        return np.ascontiguousarray(np.asarray(im, np.uint8))
    if im.mode not in ("RGB",):
        im = im.convert("RGB")
    a = np.asarray(im)
    if (a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all():
        return np.ascontiguousarray(a[..., 0])
    return np.asarray(im.convert("L"), np.uint8)


def list_pages(con: sqlite3.Connection, doc: str | None = None) -> list[tuple[str, str, int]]:
    q = ("SELECT p.doc_sha256, d.filename, p.page_no FROM pages p JOIN documents d ON d.sha256=p.doc_sha256"
         + (" WHERE d.filename LIKE ?" if doc else "") + " ORDER BY d.filename, p.page_no")
    return [(s, f.rsplit(".", 1)[0], int(p)) for s, f, p in con.execute(q, ((f"{doc}%",) if doc else ()))]


def load_db_page(con: sqlite3.Connection, sha: str, page_no: int) -> DBPage:
    fn, b, cs = con.execute(
        "SELECT d.filename, p.img_bytes, p.colorspace FROM pages p JOIN documents d ON d.sha256=p.doc_sha256 "
        "WHERE p.doc_sha256=? AND p.page_no=?", (sha, page_no)).fetchone()
    words = [OWord(int(i), t or "", x0, y0, x1, y1, -1 if l is None else int(l)) for i, t, x0, y0, x1, y1, l in con.execute(
        "SELECT idx, text, x0, y0, x1, y1, line_id FROM words WHERE doc_sha256=? AND page_no=? ORDER BY idx",
        (sha, page_no))]
    bars = [dict(idx=int(i), x=x, y=y, w=w, h=h, line_id=l) for i, x, y, w, h, l in con.execute(
        "SELECT idx, x, y, w, h, line_id FROM bars WHERE doc_sha256=? AND page_no=? ORDER BY idx", (sha, page_no))]
    return DBPage(sha, fn.rsplit(".", 1)[0], page_no, decode_gray(b), words, bars, cs)


# --------------------------------------------------------------------------- core fitter
@dataclass
class Fit:
    text: str
    spec: FontSpec
    x: float        # chosen origin (pen before first char), middle of the feasible interval
    x_lo: float     # feasible interval of origins rendering identically best (1/64 px grid)
    x_hi: float
    base: int
    sse: float
    ink: float      # fitted ink level a: gray = 255 - a * coverage (255 = black text)
    mae_ink: float
    rmse_ink: float
    exact_frac_ink: float
    n_ink: int
    pens: list[float]

    @property
    def end(self) -> float:
        return self.pens[-1]


def _score(T: np.ndarray, V: np.ndarray, C: np.ndarray, oy: int, ox: int, free_ink: bool) -> tuple[float, float]:
    """SSE of target T (=255-page, window) vs a*C pasted at (oy, ox), over valid V. Returns (sse, a)."""
    H, W = T.shape
    h, w = C.shape
    ys, xs = max(0, oy), max(0, ox)
    ye, xe = min(H, oy + h), min(W, ox + w)
    tt = float(np.dot(T[V], T[V]))
    if ye <= ys or xe <= xs:
        return tt, 255.0
    c = C[ys - oy:ye - oy, xs - ox:xe - ox]
    t = T[ys:ye, xs:xe]
    v = V[ys:ye, xs:xe]
    cv = c * v
    tc = float((t * cv).sum())
    cc = float((c * cv).sum())
    # coverage pasted outside the window counts as unexplained model ink
    lost = float((C * C).sum()) - float((c * c).sum())
    if cc <= 0:
        return tt, 255.0
    a = min(255.0, max(60.0, tc / cc)) if free_ink else 255.0
    return tt - 2 * a * tc + a * a * (cc + lost), a


class Target:
    """Page gray + validity mask (bars masked out) with per-call column restrictions."""

    def __init__(self, gray: np.ndarray, valid: np.ndarray):
        self.gray = gray
        self.T = 255.0 - gray.astype(np.float32)
        self.valid = valid


def fit_text(tg: Target, text: str, spec: FontSpec, xg: float, bg: int, xr: int = 4, br: int = 3,
             cols: tuple[float, float] | None = None, free_ink: bool = True, fine: bool = True) -> Fit:
    """Fit origin (x, baseline) of `text` near (xg, bg): integer shifts in +-xr / +-br for each
    pen phase, then 1/64 px around the winner. `cols` restricts scored columns (exclude neighbours)."""
    H, W = tg.gray.shape
    q = spec.subpixel
    xf = math.floor(xg)
    rs = [render_line(text, spec, (xf + ph / q, bg)) for ph in range(q)]
    L = min(r.left for r in rs) - xr - 2
    R = max(r.left + r.coverage.shape[1] for r in rs) + xr + 2
    Tp = min(r.top for r in rs) - br - 2
    B = max(r.top + r.coverage.shape[0] for r in rs) + br + 2
    if cols is not None:
        L, R = max(L, int(math.floor(cols[0]))), min(R, int(math.ceil(cols[1])))
    L, R, Tp, B = max(0, L), min(W, R), max(0, Tp), min(H, B)
    T = tg.T[Tp:B, L:R]
    V = tg.valid[Tp:B, L:R]
    best = (math.inf, 0, 0, 0, 255.0)
    for ph, r in enumerate(rs):
        for dy in range(-br, br + 1):
            for dx in range(-xr, xr + 1):
                e, a = _score(T, V, r.coverage, r.top + dy - Tp, r.left + dx - L, free_ink)
                if e < best[0] - 1e-6 or (abs(e - best[0]) <= 1e-6 and abs(dx) + abs(dy) < abs(best[2]) + abs(best[1])):
                    best = (e, dy, dx, ph, a)
    e, dy, dx, ph, a = best
    x0 = xf + dx + ph / q
    b = bg + dy
    xs = [x0]
    if fine:
        # The render depends on x only through the quantised glyph pens round(q*(x + A_i))/q, so it
        # is piecewise constant between breakpoints x = (m - 1/2)/q - A_i. Enumerate every distinct
        # render within +-1/4 px of the coarse winner (exact feasible interval, no grid).
        r0 = render_line(text, spec, (x0, b))
        A = sorted({round((p - x0) % (1.0 / q), 9) for p, ch in zip(r0.pens[:-1], text) if ch.strip()})
        lo, hi = x0 - FINE_HALF, x0 + FINE_HALF
        bps = {lo, hi}
        for a_ in A:
            m0 = math.floor((lo + a_) * q + 0.5)
            for m in range(m0 - 1, m0 + 4):
                v = (m - 0.5) / q - a_
                if lo < v < hi:
                    bps.add(v)
        bps = sorted(bps)
        cands = []
        for u, v in zip(bps, bps[1:]):
            if v - u < 1e-9:
                continue
            r = render_line(text, spec, ((u + v) / 2, b))
            ek, ak = _score(T, V, r.coverage, r.top - Tp, r.left - L, free_ink)
            cands.append((ek, u, v, ak))
        emin = min(c[0] for c in cands)
        k = min(range(len(cands)), key=lambda i: (cands[i][0], abs((cands[i][1] + cands[i][2]) / 2 - x0)))
        i0 = i1 = k  # grow over adjacent tied intervals
        while i0 > 0 and cands[i0 - 1][0] <= emin + 1e-3:
            i0 -= 1
        while i1 + 1 < len(cands) and cands[i1 + 1][0] <= emin + 1e-3:
            i1 += 1
        xs = [cands[i0][1], cands[i1][2]]
        e, a = emin, cands[k][3]
    x = (min(xs) + max(xs)) / 2
    r = render_line(text, spec, (x, b))
    # stats
    C = np.zeros(T.shape, np.float32)
    h, w = r.coverage.shape
    oy, ox = r.top - Tp, r.left - L
    ys, xs_, ye, xe = max(0, oy), max(0, ox), min(T.shape[0], oy + h), min(T.shape[1], ox + w)
    if ye > ys and xe > xs_:
        C[ys:ye, xs_:xe] = r.coverage[ys - oy:ye - oy, xs_ - ox:xe - ox]
    pred = np.rint(255.0 - a * C)
    page = 255.0 - T
    d = (pred - page)[V]
    ink = ((page < 255) | (pred < 255))[V]
    di = d[ink]
    n = int(di.size)
    return Fit(text, spec, x, min(xs) if xs else x, max(xs) if xs else x, b, float(e), float(a),
               float(np.abs(di).mean()) if n else 0.0, float(np.sqrt((di ** 2).mean())) if n else 0.0,
               float((di == 0).mean()) if n else 1.0, n, list(r.pens))


# --------------------------------------------------------------------------- OCR variants
SUBS = {
    "O": "0QDo", "0": "Oo", "o": "0ec", "Q": "O", "D": "O",
    "l": "1I|it", "1": "lI|", "I": "l1|", "|": "lI1", "i": "l", "t": "l",
    "S": "5s", "5": "S", "s": "S", "B": "8", "8": "B", "Z": "2", "2": "Z", "z": "Z",
    "g": "q9", "q": "g", "9": "g", "6": "b", "b": "6h", "h": "b", "n": "u", "u": "n",
    "c": "eoC", "e": "c", "C": "c", "v": "V", "V": "v", "w": "W", "W": "w", "x": "X", "X": "x",
    "k": "K", "K": "k", "p": "P", "P": "p", "y": "Y", "Y": "y", "f": "t", "j": "i",
    "'": "\u2019\u2018`", "\u2019": "'\u2018", "\u2018": "'\u2019", "`": "'",
    '"': "\u201c\u201d", "\u201c": '"\u201d', "\u201d": '"\u201c',
    "-": "\u2013\u2014", "\u2013": "-\u2014", "\u2014": "-\u2013",
    ",": ".;", ".": ",", ":": ";", ";": ":", "!": "l", "(": "[", ")": "]", "[": "(", "]": ")",
    "@": "", "\u00b7": ".", "\u2022": ".",
}
MULTI = [("rn", "m"), ("m", "rn"), ("cl", "d"), ("d", "cl"), ("vv", "w"), ("w", "vv"), ("li", "h"),
         ("ri", "n"), ("fi", "\ufb01"), ("\ufb01", "fi"), ("fl", "\ufb02"), ("\ufb02", "fl")]
JUNK = set("=_~^*|\u2022\u00b7")


def variants(word: str) -> list[str]:
    out: list[str] = []
    for i, ch in enumerate(word):
        for s in SUBS.get(ch, ""):
            out.append(word[:i] + s + word[i + 1:])
        if ch.swapcase() != ch and len(ch.swapcase()) == 1:
            out.append(word[:i] + ch.swapcase() + word[i + 1:])
    for a, b in MULTI:
        for m in re.finditer(re.escape(a), word):
            out.append(word[:m.start()] + b + word[m.end():])
    if len(word) > 1:  # edge junk / bar debris
        out += [word[1:], word[:-1]]
    if len(word) > 2:
        out.append(word[1:-1])
    seen, res = {word}, []
    for v in out:
        if v and v not in seen and v.strip():
            seen.add(v)
            res.append(v)
    return res


# --------------------------------------------------------------------------- line fitting
@lru_cache(maxsize=4096)
def run_offset(spec: FontSpec, a: str, b: str, nsp: int) -> float:
    """Layout distance from the pen before `a` to the pen before `b` in 'a<nsp spaces>b'."""
    t = a + " " * nsp + b
    return ENGINES["freetype"].render_line(t, replace(spec, raster="ft", subpixel=64), (0.0, 50)).pens[len(a) + nsp]


@lru_cache(maxsize=4096)
def text_width(spec: FontSpec, text: str) -> float:
    return ENGINES["freetype"].render_line(text, replace(spec, raster="ft", subpixel=64), (0.0, 50)).pens[-1]


def ink_extent(gray: np.ndarray, valid: np.ndarray, w: OWord) -> tuple[int, int] | None:
    y0, y1 = max(0, int(w.y0)), min(gray.shape[0], int(math.ceil(w.y1)))
    x0, x1 = max(0, int(w.x0) - 2), min(gray.shape[1], int(math.ceil(w.x1)) + 2)
    sub = (gray[y0:y1, x0:x1] < 160) & valid[y0:y1, x0:x1]
    cols = np.flatnonzero(sub.any(axis=0))
    if cols.size == 0:
        return None
    return x0 + int(cols[0]), x0 + int(cols[-1]) + 1


def base_guess(w: OWord) -> int:
    return int(round(w.y0 + 0.81 * (w.y1 - w.y0)))


def model_ink_width(spec: FontSpec, text: str) -> float:
    r = ENGINES["freetype"].render_line(text, replace(spec, raster="ft", subpixel=64), (0.0, 50))
    cols = np.flatnonzero((r.coverage > 0.37).any(axis=0))
    return float(cols[-1] - cols[0] + 1) if cols.size else 0.0


MAX_SEARCHES_PER_PAGE = 4
FINE_HALF = 0.1875  # fine search half-width around the coarse quarter-pixel winner
# Specs tried on every page after the page's own: the four with the most exact/good words in
# data/render/corpus_fit.parquet (2026-12-19, 875 pages, 802 docs), most common first. Fixed on purpose:
# learning them during a run made a page's fit depend on which pages the process had fitted before.
CORPUS_SPECS: tuple[tuple[str, float], ...] = tuple(
    k for k in (("times", 16.0), ("times", 17.333), ("tnr_bold", 16.0), ("calibri", 14.667)) if k[0] in FONTS)

SEARCH_FONTS = ["times", "arial", "calibri", "times_bold", "arial_bold", "courier", "verdana",
                "garamond", "century", "cambria_bold"] + [k for k in MS_FONTS if k in FONTS]


def size_candidates(gray, valid, w: OWord, font: str) -> list[float]:
    ext = ink_extent(gray, valid, w)
    if ext is None:
        return []
    iw = ext[1] - ext[0]
    mw = model_ink_width(spec_for(font, 16.0), w.text)
    if mw <= 0:
        return []
    est = 16.0 * iw / mw
    out = []
    for half_pt in range(12, 61):  # 6 .. 30 pt in 0.5 pt steps
        px = half_pt * 0.5 * 4 / 3
        if 0.9 * est <= px <= 1.1 * est:
            out.append(px)
    return out


class PageFitter:
    def __init__(self, page: DBPage, verbose: bool = False):
        self.p = page
        self.verbose = verbose
        mask = bar_mask(page.gray)
        for b in page.bars:  # also the ingest bars (thin/merged ones), dilated 1 px
            mask[max(0, b["y"] - 1):b["y"] + b["h"] + 1, max(0, b["x"] - 1):b["x"] + b["w"] + 1] = True
        self.mask = mask
        self.tg = Target(page.gray, ~mask)
        self.page_specs: dict[tuple, int] = {}
        self.stats = {"spec_search": 0}

    # ---- helpers
    def visible_words(self, ws: list[OWord]) -> list[OWord]:
        out = []
        for w in ws:
            if not w.text.strip() or w.x1 - w.x0 < 1:
                continue
            x0, x1 = int(math.floor(w.x0)), int(math.ceil(w.x1))
            y0, y1 = int(w.y0), int(math.ceil(w.y1))
            sub = self.mask[max(0, y0):y1, max(0, x0):x1]
            if sub.size == 0:
                continue
            col_masked = sub.mean(axis=0) > 0.5
            if col_masked.mean() > 0.4:
                # OCR text read off a redaction bar; keep only punctuation that the token carries
                # outside the bar ("[bar]," / "([bar]"): it anchors the hidden text's edge
                out.extend(self._punct_outside(w, col_masked, x0))
                continue
            if all(c in JUNK for c in w.text):
                continue
            out.append(w)
        return out

    def _punct_outside(self, w: OWord, col_masked: np.ndarray, x0: int) -> list[OWord]:
        """Words for trailing and/or leading punctuation of a token that straddles a bar
        ("[bar],", "([bar]", "<[bar]>"), where the unmasked part of the token box on that side
        holds ink. Letters are never kept (a partly covered letter is ambiguous)."""
        t = w.text.strip()
        out: list[OWord] = []
        m_end = re.search(r"[,.;:)!?>\]'\"\u2019\u201d]+$", t)
        m_beg = re.match(r"^[(<\['\"\u2018\u201c]+", t)
        cols = np.flatnonzero(~col_masked)
        if not len(cols):
            return out
        y0, y1 = int(w.y0), int(math.ceil(w.y1))
        if re.fullmatch(r"[,.;:)(!?<>\[\]'\"\u2018\u2019\u201c\u201d]+", t):
            # a punctuation-only token mostly under the bar's (dilated) mask: keep its uncovered
            # columns if they hold ink, on whichever side of the bar they lie
            xa, xb = x0 + int(cols[0]), x0 + int(cols[-1]) + 1
            if xb - xa >= 1 and (self.p.gray[max(0, y0):y1, xa:xb] < 128).any():
                out.append(OWord(-(abs(w.idx) * 4 + 3), t, float(max(w.x0, xa)), w.y0, float(min(w.x1, xb)),
                                 w.y1, w.line_id))
            return out
        y0, y1 = int(w.y0), int(math.ceil(w.y1))
        if m_end and m_end.end() - m_end.start() < len(t) and cols[-1] == len(col_masked) - 1:
            run_start = cols[-1]
            while run_start - 1 >= 0 and not col_masked[run_start - 1]:
                run_start -= 1
            if run_start > 0:  # the visible part lies right of masked columns
                xa = x0 + run_start
                if (self.p.gray[max(0, y0):y1, xa:int(math.ceil(w.x1))] < 128).any():
                    out.append(OWord(-(abs(w.idx) * 4 + 1), m_end.group(0), float(xa), w.y0, w.x1, w.y1, w.line_id))
        if m_beg and m_beg.end() < len(t) and cols[0] == 0:
            run_end = cols[0]
            while run_end + 1 < len(col_masked) and not col_masked[run_end + 1]:
                run_end += 1
            if run_end < len(col_masked) - 1:
                xb = x0 + run_end + 1
                if (self.p.gray[max(0, y0):y1, max(0, int(math.floor(w.x0))):xb] < 128).any():
                    out.insert(0, OWord(-(abs(w.idx) * 4 + 2), m_beg.group(0), w.x0, w.y0, float(xb), w.y1, w.line_id))
        return out

    def cols_for(self, ws: list[OWord], i: int, j: int | None = None) -> tuple[float, float]:
        """Scoring columns for words i..j: up to the midpoint towards the neighbouring OCR boxes."""
        j = i if j is None else j
        lo = ws[i].x0 - 8
        hi = ws[j].x1 + 8
        if i > 0:
            lo = max(lo, (ws[i - 1].x1 + ws[i].x0) / 2)
        if j + 1 < len(ws):
            hi = min(hi, (ws[j].x1 + ws[j + 1].x0) / 2)
        return lo, hi

    def fit_word(self, ws, i, spec, text=None, xr=5, br=3, fine=True) -> Fit:
        w = ws[i]
        return fit_text(self.tg, text if text is not None else w.text, spec, w.x0, base_guess(w),
                        xr=xr, br=br, cols=self.cols_for(ws, i), fine=fine)

    # ---- spec choice
    def _score(self, ws, probe, spec, fast=False) -> float:
        # searches rank with FreeType exact-area glyphs (no MuPDF glyph cache to warm per spec)
        sp = replace(spec, raster="ft", composite="add") if fast else spec
        m = [self.fit_word(ws, i, sp, xr=4, br=3) for i in probe]
        return float(np.median([f.mae_ink for f in m]))

    def search(self, ws, probe, tried: dict) -> FontSpec:
        """Full font x size search on the probe words (sizes from the longest word's ink width)."""
        self.stats["spec_search"] += 1
        lw = ws[probe[0]]
        fast = {}
        for font in SEARCH_FONTS:
            for px in size_candidates(self.p.gray, self.tg.valid, lw, font):
                sp = spec_for(font, px)
                if sp not in tried:
                    fast[sp] = self._score(ws, probe, sp, fast=True)
        for sp in sorted(fast, key=fast.get)[:3]:  # confirm the best few with MuPDF glyphs
            tried[sp] = self._score(ws, probe, sp)
        return min(tried, key=tried.get)

    def known_specs(self) -> list[tuple[str, float]]:
        order = [k for k, _ in sorted(self.page_specs.items(), key=lambda kv: -kv[1])]
        order += [k for k in CORPUS_SPECS if k not in order]
        if spec_key(DEFAULT_SPEC) not in order:
            order.append(spec_key(DEFAULT_SPEC))
        for f, sz in list(order[:3]):  # bold / regular counterparts of the main specs
            if f in BOLD_PAIR and (BOLD_PAIR[f], sz) not in order:
                order.append((BOLD_PAIR[f], sz))
        return order[:9]

    def discover_specs(self, lines: dict[int, list[OWord]]) -> None:
        """Page-level spec discovery on a few long words from different lines, so that the search
        budget is not spent on lines that no available font fits (e.g. Calibri Bold labels)."""
        probes = []
        for lid, lw in lines.items():
            ws = sorted(self.visible_words(lw), key=lambda w: w.x0)
            for i, w in enumerate(ws):
                if len(w.text) >= 5 and sum(c.isalpha() for c in w.text) >= 4:
                    probes.append((len(w.text), lid, ws, i))
        probes.sort(key=lambda t: -t[0])
        seen_lines, picked = set(), []
        for t in probes:
            if t[1] not in seen_lines:
                seen_lines.add(t[1])
                picked.append(t)
            if len(picked) >= 8:
                break
        for _, lid, ws, i in picked:
            tried = {}
            ok = False
            for k in self.known_specs():
                sp = spec_for(*k)
                tried[sp] = self._score(ws, [i], sp)
                if tried[sp] <= GOOD_MAE:
                    self.page_specs[k] = self.page_specs.get(k, 0) + 1
                    ok = True
                    break
            if ok or self.stats["spec_search"] >= MAX_SEARCHES_PER_PAGE:
                continue
            best = self.search(ws, [i], tried)
            if tried[best] <= GOOD_MAE:
                k = spec_key(best)
                self.page_specs[k] = self.page_specs.get(k, 0) + 1

    def line_spec(self, ws: list[OWord]) -> tuple[FontSpec, str]:
        probe = sorted(range(len(ws)), key=lambda i: -len(ws[i].text))[:3]
        probe = [i for i in probe if len(ws[i].text) >= 2] or probe
        tried = {}
        for f, sz in self.known_specs():
            sp = spec_for(f, sz)
            tried[sp] = self._score(ws, probe, sp)
            if tried[sp] <= GOOD_MAE:
                src = "page" if (f, sz) in self.page_specs else "default" if sp == DEFAULT_SPEC else "corpus"
                return sp, src
        if self.stats["spec_search"] >= MAX_SEARCHES_PER_PAGE or len(ws[probe[0]].text) < 4:
            return min(tried, key=tried.get), "fallback"
        return self.search(ws, probe, tried), "search"

    # ---- variants
    def improve_word(self, ws, i, f: Fit, spec: FontSpec, variants_ok: bool = True) -> Fit:
        best = f
        specs = [spec]
        bp = BOLD_PAIR.get(spec_key(spec)[0])
        if bp:
            specs.append(spec_for(bp, spec.size_px))
        for k, _ in sorted(self.page_specs.items(), key=lambda kv: -kv[1])[:3]:
            sp = spec_for(*k)
            if sp not in specs:
                specs.append(sp)
        for sp in specs[1:]:
            g = self.fit_word(ws, i, sp)
            if g.sse < best.sse * 0.7:
                best = g
        for _round in range(3):
            if (not variants_ok or best.mae_ink <= EXACT_MAE or best.mae_ink > VARIANT_MAX_MAE
                    or len(best.text) > 25):
                break
            cur = best
            for v in variants(cur.text):
                g = self.fit_word(ws, i, cur.spec, text=v)
                if g.sse < best.sse * 0.85 and g.mae_ink < best.mae_ink:
                    best = g
            if best is cur:
                break
        return best

    # ---- line
    def fit_line(self, line_words: list[OWord]) -> list[dict]:
        ws = sorted(self.visible_words(line_words), key=lambda w: w.x0)
        if not ws:
            return []
        spec, src = self.line_spec(ws)
        fits = [self.fit_word(ws, i, spec) for i in range(len(ws))]
        # OCR variants only where the spec is right for this line (some word fits); on lines no
        # available font fits, substitutions would just chase noise
        line_ok = any(f.mae_ink <= GOOD_MAE for f in fits)
        for i, f in enumerate(fits):
            if f.mae_ink > EXACT_MAE:
                fits[i] = self.improve_word(ws, i, f, spec, variants_ok=line_ok)
        # chain words into runs
        runs: list[list[int]] = [[0]]
        nsp: list[list[int]] = [[]]
        for i in range(1, len(ws)):
            a, b = fits[i - 1], fits[i]
            joined = None
            if a.spec == b.spec and b.base == a.base and quality(a.mae_ink) != "poor" and quality(b.mae_ink) != "poor":
                for k in (1, 2, 3):
                    off = run_offset(a.spec, a.text, b.text, k)
                    if abs((b.x - a.x) - off) <= 0.3 + (b.x_hi - b.x_lo) / 2 + (a.x_hi - a.x_lo) / 2:
                        joined = k
                        break
            if joined:
                runs[-1].append(i)
                nsp[-1].append(joined)
            else:
                runs.append([i])
                nsp.append([])
        out = []
        for ri, (idxs, sps) in enumerate(zip(runs, nsp)):
            f0 = fits[idxs[0]]
            text = fits[idxs[0]].text
            starts = [0]
            for k, i in zip(sps, idxs[1:]):
                text += " " * k
                starts.append(len(text))
                text += fits[i].text
            rf = fit_text(self.tg, text, f0.spec, f0.x, f0.base, xr=1, br=1,
                          cols=self.cols_for(ws, idxs[0], idxs[-1]))
            if len(idxs) > 1 and rf.sse > sum(fits[i].sse for i in idxs) * 1.5 + 1000:
                # the joined run renders worse than its words: keep the words as separate runs
                for i in idxs:
                    wf = fit_text(self.tg, fits[i].text, fits[i].spec, fits[i].x, fits[i].base, xr=1, br=1,
                                  cols=self.cols_for(ws, i))
                    out.append(self._row(ws, [i], [0], wf, None, src))
                continue
            out.append(self._row(ws, idxs, starts, rf, None, src, fits))
        for r in out:
            k = (r["font"], round(r["size_px"], 3))
            if r["quality"] in ("exact", "good"):
                self.page_specs[k] = self.page_specs.get(k, 0) + r["n_words"]
        return out

    def _row(self, ws, idxs, starts, rf: Fit, single: Fit | None, src, fits=None) -> dict:
        words = []
        for k, (i, s) in enumerate(zip(idxs, starts)):
            wt = (fits[i].text if fits else rf.text)
            e = s + len(wt)
            words.append({"idx": ws[i].idx, "ocr": ws[i].text, "text": wt, "pen0": round(rf.pens[s], 4),
                          "pen1": round(rf.pens[e], 4),
                          "word_mae_ink": round((fits[i] if fits else rf).mae_ink, 3)})
        font, size = spec_key(rf.spec)
        ocr_text = " ".join(ws[i].text for i in idxs)
        n_corr = sum(1 for w in words if w["text"] != w["ocr"])
        return {
            "doc": self.p.doc, "sha": self.p.sha, "page": self.p.page_no, "line_id": ws[idxs[0]].line_id,
            "font": font, "size_px": size, "size_pt": round(size * 0.75, 3), "spec_source": src,
            "x": round(rf.x, 5), "x_lo": round(rf.x_lo, 5), "x_hi": round(rf.x_hi, 5), "baseline": rf.base,
            "x_end": round(rf.end, 4), "ink": round(rf.ink, 1),
            "text_ocr": ocr_text, "text": rf.text, "n_words": len(words), "n_corrected": n_corr,
            "mae_ink": round(rf.mae_ink, 4), "rmse_ink": round(rf.rmse_ink, 4),
            "exact_frac_ink": round(rf.exact_frac_ink, 5), "n_ink_px": rf.n_ink,
            "quality": quality(rf.mae_ink), "words_json": json.dumps(words, ensure_ascii=False),
        }

    def fit_page(self, max_lines: int | None = None) -> list[dict]:
        lines: dict[int, list[OWord]] = {}
        for w in self.p.words:
            lines.setdefault(w.line_id, []).append(w)
        order = sorted(lines)
        if max_lines and len(order) > max_lines:
            # lines carrying bars first, then the rest in page order
            bar_lines = {b["line_id"] for b in self.p.bars if b.get("line_id") is not None}
            order = sorted([l for l in order if l in bar_lines][:max_lines]
                           + [l for l in order if l not in bar_lines][:max(0, max_lines - len(bar_lines))])
        rows = []
        self.discover_specs({l: lines[l] for l in order})
        for lid in order:
            try:
                rows += self.fit_line(lines[lid])
            except Exception as ex:  # noqa: BLE001
                print(f"{self.p.doc} p{self.p.page_no} line {lid}: {ex!r}", file=sys.stderr)
        return rows


# --------------------------------------------------------------------------- driver
def fit_page_task(args) -> list[dict]:
    db, sha, page_no, max_lines = args
    con = connect(db)
    try:
        page = load_db_page(con, sha, page_no)
    finally:
        con.close()
    t0 = time.time()
    rows = PageFitter(page).fit_page(max_lines)
    for r in rows:
        r["page_secs"] = round(time.time() - t0, 2)
        r["colorspace"] = page.colorspace
        r["img_w"], r["img_h"] = int(page.gray.shape[1]), int(page.gray.shape[0])
    return rows


def select_pages(con, doc=None, per_doc: int | None = None) -> list[tuple[str, str, int]]:
    """All pages, or per document the first `per_doc` pages, preferring pages with bars on text lines."""
    pages = list_pages(con, doc)
    if not per_doc:
        return pages
    barred = {(s, p) for s, p in con.execute("SELECT DISTINCT doc_sha256, page_no FROM bars WHERE line_id IS NOT NULL")}
    by_doc: dict = {}
    for s, f, p in pages:
        by_doc.setdefault(s, []).append((s, f, p))
    out = []
    for s, ps in by_doc.items():
        ps.sort(key=lambda t: ((t[0], t[2]) not in barred, t[2]))
        out += ps[:per_doc]
    return sorted(out, key=lambda t: (t[1], t[2]))


def cleared_pages(con, done: set) -> list[tuple[str, str, int]]:
    """Pages holding a gate-cleared (non_victim_likely) bar on a text line, minus pages in `done`."""
    want = {(s, int(p)) for s, p in con.execute(
        "SELECT DISTINCT b.doc_sha256, b.page_no FROM bars b JOIN bar_purpose u "
        "USING (doc_sha256, page_no, idx) WHERE u.purpose='non_victim_likely' AND b.line_id IS NOT NULL")}
    return [t for t in list_pages(con) if (t[0], t[2]) in want and (t[0], t[2]) not in done]


def run_corpus(db=DB, doc=None, workers=6, limit=None, out=None, per_doc=None, max_lines=None,
               checkpoint: int = 25, cleared: bool = False, refit: bool = False) -> "pd.DataFrame":
    import pandas as pd
    from multiprocessing import Pool

    out = Path(out) if out else OUT / "corpus_fit.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = None
    con = connect(db)
    if cleared:
        keep = pd.read_parquet(out) if out.exists() else pd.DataFrame()
        done = set(zip(keep.sha, keep.page.astype(int))) if len(keep) else set()
        if refit:
            # fit every cleared page again (e.g. after adding fonts); their old rows are replaced
            pages = cleared_pages(con, set())
            want = {(s, p) for s, _, p in pages}
            if len(keep):
                keep = keep[[(s, int(p)) not in want for s, p in zip(keep.sha, keep.page)]]
            print(f"cleared-bar pages to refit: {len(pages)}", flush=True)
        else:
            pages = cleared_pages(con, done)
            print(f"cleared-bar pages to fit: {len(pages)} (already fitted: {len(done)} pages)", flush=True)
    else:
        pages = select_pages(con, doc, per_doc)
    con.close()
    if limit:
        pages = pages[:limit]
    tasks = [(str(db), s, p, max_lines) for s, _, p in pages]
    rows = []
    t0 = time.time()

    def save():
        new = pd.DataFrame(rows)
        (pd.concat([keep, new], ignore_index=True) if keep is not None and len(keep) else new).to_parquet(out, index=False)

    if workers <= 1:
        for k, t in enumerate(tasks):
            rows += fit_page_task(t)
    else:
        with Pool(workers, maxtasksperchild=50) as pool:
            for k, rs in enumerate(pool.imap_unordered(fit_page_task, tasks, chunksize=1)):
                rows += rs
                if (k + 1) % checkpoint == 0:
                    save()
                    print(f"  {k + 1}/{len(tasks)} pages, {len(rows)} runs, {time.time() - t0:.0f}s", flush=True)
    save()
    df = pd.DataFrame(rows)
    print(f"wrote {out}: {len(df)} new runs from {len(tasks)} pages in {time.time() - t0:.0f}s")
    return df


def correction_kind(ocr: str, fit: str) -> str:
    if ocr.lower() == fit.lower():
        return "case"
    if len(ocr) != len(fit):
        return "edge_trim" if (fit in ocr) else "length_change"
    diffs = [(a, b) for a, b in zip(ocr, fit) if a != b]
    quotes = set("'\"`\u2018\u2019\u201c\u201d")
    if all(a in quotes and b in quotes for a, b in diffs):
        return "quote_style"
    if all((a.isdigit() != b.isdigit()) for a, b in diffs):
        return "digit_letter"
    if all(not a.isalnum() and not b.isalnum() for a, b in diffs):
        return "punctuation"
    return "letter_letter"


def summarize(df) -> dict:
    """Corpus statistics: ink error, spec coverage, spec clusters, OCR correction rate."""
    import collections
    import pandas as pd

    out: dict = {"pages": int(df.groupby(["sha", "page"]).ngroups), "docs": int(df.sha.nunique()),
                 "runs": int(len(df)), "words": int(df.n_words.sum())}
    q = df.groupby("quality").n_words.sum()
    out["word_share_by_quality"] = {k: round(float(v / q.sum()), 4) for k, v in q.items()}
    out["run_mae_ink_percentiles"] = {f"p{p}": round(float(np.percentile(df.mae_ink, p)), 3)
                                      for p in (10, 25, 50, 75, 90)}
    good = df[df.quality.isin(["exact", "good"])]
    out["good_run_mae_ink_percentiles"] = {f"p{p}": round(float(np.percentile(good.mae_ink, p)), 3)
                                           for p in (50, 90, 99)} if len(good) else {}
    out["exact_frac_ink_median_good"] = round(float(good.exact_frac_ink.median()), 4) if len(good) else None
    # spec usage among well-fitted words
    sk = good.groupby(["font", "size_px"]).n_words.sum().sort_values(ascending=False)
    out["specs_good_words"] = {f"{f} {s:g}px ({s * 0.75:g}pt)": int(n) for (f, s), n in sk.head(15).items()}
    # per document: share of words well fitted, dominant spec, signature cluster
    docs = []
    for sha, g in df.groupby("sha"):
        tot = g.n_words.sum()
        gg = g[g.quality.isin(["exact", "good"])]
        share = gg.n_words.sum() / tot if tot else 0.0
        by = gg.groupby(["font", "size_px"]).n_words.sum()
        sig = tuple(sorted(f"{f} {s:g}" for (f, s), n in by.items() if n >= 0.1 * max(1, gg.n_words.sum())))
        tnr = by.get(("times", 16.0), 0) / tot if tot else 0.0
        docs.append({"sha": sha, "share_good": share, "sig": sig, "tnr16_share": tnr,
                     "colorspace": g.colorspace.iloc[0] if "colorspace" in g else None})
    d = pd.DataFrame(docs)
    out["doc_share_good_words"] = {"median": round(float(d.share_good.median()), 3),
                                   "docs_ge_0.8": int((d.share_good >= 0.8).sum()),
                                   "docs_ge_0.5": int((d.share_good >= 0.5).sum()),
                                   "docs_lt_0.2": int((d.share_good < 0.2).sum())}
    out["docs_tnr16_model_fits"] = {"tnr16_majority": int((d.tnr16_share >= 0.5).sum()),
                                    "tnr16_any_ge_0.1": int((d.tnr16_share >= 0.1).sum()),
                                    "other_spec_fits": int(((d.tnr16_share < 0.5) & (d.share_good >= 0.5)).sum()),
                                    "no_model_fits": int((d.share_good < 0.2).sum()), "docs": int(len(d))}
    out["spec_clusters"] = {" + ".join(k) if k else "(none fits)": int(v)
                            for k, v in collections.Counter(d.sig).most_common(15)}
    # OCR corrections among words in exact/good runs
    n_w, n_c, kinds = 0, 0, collections.Counter()
    for wj in good.words_json:
        for w in json.loads(wj):
            n_w += 1
            if w["text"] != w["ocr"]:
                n_c += 1
                kinds[correction_kind(w["ocr"], w["text"])] += 1
    out["ocr_correction"] = {"words": n_w, "corrected": n_c, "rate": round(n_c / n_w, 4) if n_w else None,
                             "kinds": dict(kinds.most_common())}
    out["runs_per_line_median"] = float(df.groupby(["sha", "page", "line_id"]).size().median())
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m render.autofit")
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--doc", help="filename prefix, e.g. EFTA00037366")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--summary", action="store_true", help="only summarise an existing corpus_fit.parquet")
    ap.add_argument("--per-doc", type=int, help="at most N pages per document (bar pages first)")
    ap.add_argument("--max-lines", type=int, help="at most N lines per page (bar lines first)")
    ap.add_argument("--cleared", action="store_true",
                    help="fit only pages with gate-cleared bars that the output file lacks; append to it")
    ap.add_argument("--refit", action="store_true",
                    help="with --cleared: fit every cleared page again and replace its rows (e.g. after adding fonts)")
    a = ap.parse_args(argv)
    if a.summary:
        import pandas as pd
        df = pd.read_parquet(a.out or OUT / "corpus_fit.parquet")
        s = summarize(df)
        (OUT / "corpus_fit_summary.json").write_text(json.dumps(s, indent=1))
        print(json.dumps(s, indent=1))
        return
    out = a.out
    if a.doc and not out:
        out = OUT / f"autofit_{a.doc}.parquet"
    df = run_corpus(a.db, a.doc, a.workers, a.limit, out, a.per_doc, a.max_lines, cleared=a.cleared,
                    refit=a.refit)
    if a.doc and len(df):
        import pandas as pd
        with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 200):
            print(df[["page", "line_id", "font", "size_px", "x", "baseline", "mae_ink", "exact_frac_ink",
                      "n_corrected", "text"]])


if __name__ == "__main__":
    main()
