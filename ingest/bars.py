"""Redaction-bar detection on the native page image (96 DPI).

Ported from reference/unredact/unredact/pipeline/detect_redactions.py
(threshold < 40, contours, aspect/fill filters), rescaled for 96 DPI:

* The reference closes with a 15x3 kernel at 300 DPI. At 96 DPI the bars are
  already solid and adjacent bars are separated by gaps of only 3-5 px, so we
  do NOT close (closing merged distinct bars like "[a], [b] [c]").
* Instead of a pure aspect-ratio test (which rejects single-letter bars), we
  require a solid core: the component must survive a 5x5 erosion with at least
  30% of its pixels. Glyph strokes at 96 DPI are 1-3 px and never survive.
  Bars are then measured on the 5x5-opened core, which cuts off touching glyph
  ink; see detect_bars for the rescue of bars that attached ink hides.
* Size limits: h >= 8 px, w >= 6 px (reference MIN_AREA 500 @300 DPI ~ 50 px
  @96 DPI; we use 60 px of ink).

Bars are anti-aliased at their edges (e.g. outer column 187 -> 27% covered).
We estimate each edge to sub-pixel precision from the coverage of the boundary
column/row pair and keep the raw per-row/per-column gray profiles.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from .pdf import PageData, Word, Line

DARK_T = 40
MIN_H = 8
MIN_W = 6
MIN_INK = 60
MIN_FILL = 0.7
CORE_K = 5
MIN_CORE_FRAC = 0.3
# rescue of bars whose component fails the fill test (glyph ink attached)
RESCUE_MIN_H = 7
RESCUE_MIN_W = 12
RESCUE_MAX_MEAN = 6.0


@dataclass
class Bar:
    idx: int
    x: int  # integer bbox of thresholded component (image px)
    y: int
    w: int
    h: int
    fill: float  # component pixels / bbox area
    mean_dark: float  # mean gray inside component (0 = black)
    left: float  # sub-pixel edges (image px; left/top = edge coordinate,
    right: float  # right/bottom = exclusive edge coordinate)
    top: float
    bottom: float
    n_parts: int  # constant-span column segments (1 = clean rectangle)
    parts: list = field(default_factory=list)  # [[x0, x1_excl, y0, y1_excl], ...]
    edge_profiles: dict = field(default_factory=dict)
    bg: float = 255.0
    line_id: int | None = None
    left_word: int | None = None  # word idx
    right_word: int | None = None
    left_gap: float | None = None  # px between neighbor word bbox and bar edge
    right_gap: float | None = None

    def as_dict(self):
        return asdict(self)


def _cov(g, bg, k):
    den = max(bg - k, 1.0)
    return float(np.clip((bg - float(g)) / den, 0.0, 1.0))


def _segments(mask: np.ndarray, x0: int, y0: int):
    """Split a component mask into runs of columns with identical vertical span."""
    parts = []
    cur = None
    for cx in range(mask.shape[1]):
        ys = np.flatnonzero(mask[:, cx])
        span = (int(ys[0]), int(ys[-1]) + 1) if len(ys) else None
        if cur and span == cur[2]:
            cur[1] = cx + 1
        else:
            if cur and cur[2]:
                parts.append(cur)
            cur = [cx, cx + 1, span]
    if cur and cur[2]:
        parts.append(cur)
    # drop 1-column slivers caused by AA/noise when merging is obvious
    out = [[x0 + a, x0 + b, y0 + s[0], y0 + s[1]] for a, b, s in parts]
    return out


def _edges(gray: np.ndarray, comp: np.ndarray, x: int, y: int, w: int, h: int, k: float, bg: float):
    """Sub-pixel edges from boundary coverage.

    Left edge for a row whose first dark column is c:
        edge = c + 1 - cov(c-1) - cov(c)
    (an exactly aligned edge gives cov(c-1)=0, cov(c)=1 -> edge=c). Only rows
    whose first dark column equals the bbox x0 (the straight edge) are used;
    the estimate is the median. Right/top/bottom are symmetric.
    """
    H, W = gray.shape
    prof = {"left": [], "right": [], "top": [], "bottom": []}
    est = {}

    def px(yy, xx):
        if 0 <= yy < H and 0 <= xx < W:
            return float(gray[yy, xx])
        return bg

    lv, rv = [], []
    for r in range(h):
        cols = np.flatnonzero(comp[r])
        if not len(cols):
            continue
        yy = y + r
        c0, c1 = x + int(cols[0]), x + int(cols[-1])
        o0, i0 = px(yy, c0 - 1), px(yy, c0)
        i1, o1 = px(yy, c1), px(yy, c1 + 1)
        prof["left"].append([yy, c0, o0, i0])
        prof["right"].append([yy, c1, i1, o1])
        if c0 == x and o0 >= DARK_T:
            lv.append(c0 + 1 - _cov(o0, bg, k) - _cov(i0, bg, k))
        if c1 == x + w - 1 and o1 >= DARK_T:
            rv.append(c1 + _cov(i1, bg, k) + _cov(o1, bg, k))
    tv, bv = [], []
    for c in range(w):
        rows = np.flatnonzero(comp[:, c])
        if not len(rows):
            continue
        xx = x + c
        r0, r1 = y + int(rows[0]), y + int(rows[-1])
        o0, i0 = px(r0 - 1, xx), px(r0, xx)
        i1, o1 = px(r1, xx), px(r1 + 1, xx)
        prof["top"].append([xx, r0, o0, i0])
        prof["bottom"].append([xx, r1, i1, o1])
        if r0 == y and o0 >= DARK_T:
            tv.append(r0 + 1 - _cov(o0, bg, k) - _cov(i0, bg, k))
        if r1 == y + h - 1 and o1 >= DARK_T:
            bv.append(r1 + _cov(i1, bg, k) + _cov(o1, bg, k))
    est["left"] = float(np.median(lv)) if lv else float(x)
    est["right"] = float(np.median(rv)) if rv else float(x + w)
    est["top"] = float(np.median(tv)) if tv else float(y)
    est["bottom"] = float(np.median(bv)) if bv else float(y + h)
    # spread of the per-row estimates (indicates a non-vertical / noisy edge)
    est["left_mad"] = float(np.median(np.abs(np.array(lv) - est["left"]))) if lv else None
    est["right_mad"] = float(np.median(np.abs(np.array(rv) - est["right"]))) if rv else None
    return est, prof


def _make_bar(gray: np.ndarray, comp: np.ndarray, x: int, y: int, w: int, h: int, fill: float) -> Bar:
    k = float(np.median(gray[y:y + h, x:x + w][comp]))
    # local background: non-dark pixels in a 4 px ring around the bbox
    y0r, y1r = max(0, y - 4), min(gray.shape[0], y + h + 4)
    x0r, x1r = max(0, x - 4), min(gray.shape[1], x + w + 4)
    ring = gray[y0r:y1r, x0r:x1r].copy().astype(np.int32)
    ring[y - y0r:y - y0r + h, x - x0r:x - x0r + w] = -1
    rv = ring[ring >= 200]
    bg = float(np.median(rv)) if rv.size else 255.0
    est, prof = _edges(gray, comp, x, y, w, h, k, bg)
    parts = _segments(comp, x, y)
    return Bar(
        idx=-1, x=x, y=y, w=w, h=h, fill=round(fill, 4),
        mean_dark=round(float(gray[y:y + h, x:x + w][comp].mean()), 3),
        left=round(est["left"], 3), right=round(est["right"], 3),
        top=round(est["top"], 3), bottom=round(est["bottom"], 3),
        n_parts=len(parts), parts=parts,
        edge_profiles={"black": k, "bg": bg, "left_mad": est["left_mad"],
                       "right_mad": est["right_mad"], **prof},
        bg=bg,
    )


def detect_bars(gray: np.ndarray) -> list[Bar]:
    """Bars from dark components, measured on their solid core.

    The dark mask is also opened with a CORE_K x CORE_K square ("core"): glyph
    strokes vanish, bars survive unchanged, and glyph ink touching a bar (a
    remnant, an underline, a ')' set close) is cut off.

    * A component that passes the original tests (fill >= MIN_FILL, solid core
      fraction >= MIN_CORE_FRAC) is measured on its core pieces instead of the
      raw component, so touching ink no longer moves the bbox and edges. Core
      pieces of stacked bars become separate bars. If no piece is large enough
      the raw component is kept.
    * A component that fails them (attached ink lowers the fill) is rescued only
      for core pieces that look like digital redaction bars: pure black
      (mean gray inside the bbox, inset 1 px, <= RESCUE_MAX_MEAN), at least RESCUE_MIN_W x RESCUE_MIN_H
      and filling >= MIN_FILL. This keeps logo strokes, photos and scan noise out.
    """
    binary = (gray < DARK_T).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((CORE_K, CORE_K), np.uint8))
    no, olab, ostats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    core = cv2.erode(binary, np.ones((CORE_K, CORE_K), np.uint8))
    # core pieces grouped by the dark component they belong to (opened is a subset of binary)
    pieces: dict[int, list[int]] = {}
    for j in range(1, no):
        x, y, w, h, _a = (int(v) for v in ostats[j])
        ys, xs = np.nonzero(olab[y:y + h, x:x + w] == j)
        pieces.setdefault(int(lab[y + ys[0], x + xs[0]]), []).append(j)
    bars: list[Bar] = []
    for i in range(1, n):
        x, y, w, h, ink = (int(v) for v in stats[i])
        if h < min(MIN_H, RESCUE_MIN_H) or w < MIN_W or ink < MIN_INK:
            continue
        comp = lab[y:y + h, x:x + w] == i
        fill = ink / (w * h)
        ok = (h >= MIN_H and fill >= MIN_FILL and
              int((core[y:y + h, x:x + w].astype(bool) & comp).sum()) >= MIN_CORE_FRAC * ink)
        found = []
        for j in pieces.get(i, []):
            px, py, pw, ph, pa = (int(v) for v in ostats[j])
            pfill = pa / (pw * ph)
            if pa < MIN_INK or pfill < MIN_FILL:
                continue
            if ok:
                if ph < MIN_H or pw < MIN_W:
                    continue
            elif (ph < RESCUE_MIN_H or pw < RESCUE_MIN_W
                  or float(gray[py + 1:py + ph - 1, px + 1:px + pw - 1].mean()) > RESCUE_MAX_MEAN):
                continue
            found.append(_make_bar(gray, olab[py:py + ph, px:px + pw] == j, px, py, pw, ph, pfill))
        if not found and ok:
            found = [_make_bar(gray, comp, x, y, w, h, fill)]
        bars.extend(found)
    bars.sort(key=lambda b: (b.y, b.x))
    for j, b in enumerate(bars):
        b.idx = j
    return bars


def assign_lines(bars: list[Bar], words: list[Word], lines: list[Line],
                 min_vov: float = 0.5) -> None:
    """Attach each bar to the text line it sits on (if any) + neighbor words.

    A bar belongs to a line if their vertical overlap is >= min_vov of the bar
    height (OCR word boxes are taller than the ink, so the bar is usually fully
    inside the line band). Words overlapping the bar horizontally by more than
    half their width are not neighbors (they are candidates for leaks).
    """
    for b in bars:
        best, best_ov = None, 0.0
        for ln in lines:
            ov = min(ln.y1, b.y + b.h) - max(ln.y0, b.y)
            if ov > best_ov:
                best, best_ov = ln, ov
        if best is None or best_ov < min_vov * b.h:
            continue
        # also require the line to come near the bar horizontally
        lw = [words[i] for i in best.word_idxs]
        b.line_id = best.line_id
        lefts = [w for w in lw if w.x1 <= b.left + 0.5 * (w.x1 - w.x0) and w.cx < b.x]
        rights = [w for w in lw if w.x0 >= b.right - 0.5 * (w.x1 - w.x0) and w.cx > b.x + b.w]
        if lefts:
            lw_ = max(lefts, key=lambda w: w.x1)
            b.left_word, b.left_gap = lw_.idx, round(b.left - lw_.x1, 3)
        if rights:
            rw_ = min(rights, key=lambda w: w.x0)
            b.right_word, b.right_gap = rw_.idx, round(rw_.x0 - b.right, 3)
        # a bar far from any word on the line band is standalone
        gaps = [g for g in (b.left_gap, b.right_gap) if g is not None]
        if not gaps or min(gaps) > 200:
            b.line_id, b.left_word, b.right_word = None, None, None
            b.left_gap = b.right_gap = None


def page_bars(page: PageData) -> list[Bar]:
    bars = detect_bars(page.gray)
    assign_lines(bars, page.words, page.lines)
    return bars
