"""Remnant detector: ink at a bar's edges that belongs to covered glyphs.

Model
-----
* **Bar core.** The ingest component can include dark glyph strokes that touch the bar,
  so the bar shape is re-estimated by a 5x5 morphological opening of the dark mask
  (glyph strokes at 96 DPI are 1-3 px wide and vanish), then short outward steps of the
  per-column/per-row edge profiles are pulled back. Longer steps are kept: about 10% of
  bar edges are unions of several rectangles with different edges.
* **Bar anti-aliasing.** A bar edge at a fractional position leaves one partly covered
  row/column outside the core, with the *same* gray value all along each straight edge
  segment (the source images are lossless). The expected gray of the rows/columns at
  distance 1 and 2 is that segment's mode; corners combine two coverages; 1-2 px around
  each step between segments is excluded. Remnant ink is darkness beyond that
  expectation. The edge noise is learned from the corpus (`learn_aa`) and sets the
  ink threshold.
* **Explained ink.** Pixels inside other bars (dilated by the AA ring) and inside the OCR
  boxes of visible words that do not overlap this bar are excluded. Words whose box
  overlaps the bar (partly covered words, or OCR misreads of the bar) do not explain ink.
* **Remnants.** Hysteresis components (strong >= thr, grown over >= thr/2) of the excess
  ink that touch the ring of pixels adjacent to the core. Each is assigned to the edge
  it touches most, with its contact positions along the edge, its outward depth, pixel
  count and ink (sum of coverage), and a coarse shape kind from the text line's metrics.

Kinds (geometry, not characters): top: ascender (narrow stem), cap_top (wide flat top),
xheight_top (bar too short for lowercase bodies); bottom: descender, baseline_fragment;
left/right: tall_fragment (reaches cap height: digits, capitals, ascender letters),
lowercase_fragment; any edge: rule (a straight line along most of the edge, e.g. an
underline) and large (component leaves the analysis window: visible text or graphics).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

DARK_T = 40          # same dark threshold as ingest.bars
OPEN_K = 5           # opening kernel for the bar core
MIN_FILL = 0.6        # core fill of its bbox below this: not a bar-like shape
MARGIN = 14          # analysis window around the core (px)
THR_MIN = 20.0       # min excess darkness (gray levels) for strong remnant ink
THR = 32.0           # default ink threshold (synthetic validation, see synth.py)
STEP_H = 12          # min length (px) of a real bar step on top/bottom edges (shorter: glyph ink)
STEP_V = 6           # same for left/right edges
LONG_H = 8           # min constant run (px) that counts as bar AA on top/bottom edges
LONG_V = 6           # same for left/right edges
EDGES = ("top", "bottom", "left", "right")
GLYPH_KINDS = {"ascender", "cap_top", "xheight_top", "descender", "baseline_fragment",
               "tall_fragment", "lowercase_fragment", "fragment"}


# --------------------------------------------------------------------------- geometry
def _rle(v: np.ndarray) -> list:
    """[(start, end, value)] runs of equal values."""
    out, i = [], 0
    n = len(v)
    while i < n:
        j = i + 1
        while j < n and v[j] == v[i]:
            j += 1
        out.append((i, j, v[i]))
        i = j
    return out


def _smooth(v: np.ndarray, min_run: int, interior: int) -> np.ndarray:
    """Remove short outward protrusions from a per-column (per-row) edge position profile.

    interior=+1: larger values are further inside the bar (top/left edges); -1 otherwise.
    A run shorter than min_run that sticks out beyond a long neighbouring run is pulled
    back to that neighbour: thin glyph strokes merged with the bar, not bar rectangles.
    """
    v = v.copy()
    for _ in range(8):
        runs = _rle(v)
        changed = False
        for i, (s0, s1, val) in enumerate(runs):
            if s1 - s0 >= min_run:
                continue
            nb = [runs[j][2] for j in (i - 1, i + 1)
                  if 0 <= j < len(runs) and runs[j][1] - runs[j][0] >= min_run]
            if not nb:
                continue
            new = max(nb) if interior > 0 else min(nb)
            if (interior > 0 and val < new) or (interior < 0 and val > new):
                v[s0:s1] = new
                changed = True
        if not changed:
            break
    return v


@dataclass
class Core:
    """Bar core in page coordinates: mask over bbox (x0, y0, x1, y1) + edge profiles."""
    x0: int
    y0: int
    x1: int
    y1: int
    mask: np.ndarray          # bool (y1-y0, x1-x0)
    top: np.ndarray           # per column: first core row (page y), -1 if column empty
    bottom: np.ndarray        # per column: last core row + 1
    left: np.ndarray          # per row: first core column (page x)
    right: np.ndarray         # per row: last core column + 1
    fill: float

    @property
    def rect(self):
        return (self.x0, self.y0, self.x1, self.y1)

    @property
    def steps(self) -> int:
        """Number of extra straight segments (0 = plain rectangle)."""
        n = 0
        for v in (self.top, self.bottom, self.left, self.right):
            v = v[v >= 0]
            n += max(0, len(_rle(v)) - 1)
        return n


def bar_core(gray: np.ndarray, x: int, y: int, w: int, h: int, dark_t: int = DARK_T) -> Core | None:
    """Bar shape without attached glyph strokes.

    A 5x5 opening of the dark mask removes 1-3 px glyph strokes; short (< STEP_H / STEP_V px) outward
    steps of the per-column top/bottom and per-row left/right profiles are then
    pulled back (a glyph stroke flush with a dark edge row can survive the opening).
    Longer steps are kept: bars are often unions of several rectangles.
    """
    H, W = gray.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    sub = (gray[y0:y1, x0:x1] < dark_t).astype(np.uint8)
    if sub.size == 0:
        return None
    op = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((OPEN_K, OPEN_K), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=4)
    if n <= 1:
        return None
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    m = lab == j
    hh = m.shape[0]
    cols = m.any(axis=0)
    t = np.where(cols, m.argmax(axis=0), -1)
    bt = np.where(cols, hh - m[::-1].argmax(axis=0), -1)
    ci = np.flatnonzero(cols)
    t[ci] = _smooth(t[ci], STEP_H, +1)
    bt[ci] = _smooth(bt[ci], STEP_H, -1)
    rr = np.arange(hh)[:, None]
    m &= (rr >= t[None, :]) & (rr < bt[None, :])
    rows = m.any(axis=1)
    ww = m.shape[1]
    lf = np.where(rows, m.argmax(axis=1), -1)
    rt = np.where(rows, ww - m[:, ::-1].argmax(axis=1), -1)
    ri = np.flatnonzero(rows)
    if ri.size == 0:
        return None
    lf[ri] = _smooth(lf[ri], STEP_V, +1)
    rt[ri] = _smooth(rt[ri], STEP_V, -1)
    cc = np.arange(ww)[None, :]
    m &= (cc >= lf[:, None]) & (cc < rt[:, None])
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return None
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = m[by0:by1, bx0:bx1]
    cols = m.any(axis=0)
    rows = m.any(axis=1)
    ox, oy = x0 + bx0, y0 + by0
    return Core(
        x0=int(ox), y0=int(oy), x1=int(ox + m.shape[1]), y1=int(oy + m.shape[0]), mask=m,
        top=np.where(cols, oy + m.argmax(axis=0), -1),
        bottom=np.where(cols, oy + m.shape[0] - m[::-1].argmax(axis=0), -1),
        left=np.where(rows, ox + m.argmax(axis=1), -1),
        right=np.where(rows, ox + m.shape[1] - m[:, ::-1].argmax(axis=1), -1),
        fill=float(m.mean()))


def core_rect(gray: np.ndarray, x: int, y: int, w: int, h: int, dark_t: int = DARK_T):
    """(x0, y0, x1, y1) bbox of the bar core and its fill, or (None, 0.0)."""
    c = bar_core(gray, x, y, w, h, dark_t)
    return (c.rect, c.fill) if c is not None else (None, 0.0)


def _mode(v: np.ndarray) -> tuple[float, float]:
    """(mode, share of values equal to it) of uint8 values."""
    if v.size == 0:
        return float("nan"), 0.0
    c = np.bincount(v.astype(np.int64).ravel(), minlength=256)
    m = int(np.argmax(c))
    return float(m), float(c[m]) / v.size


def edge_segments(gray: np.ndarray, core: Core):
    """Yield (edge, d, ys, xs) for each straight edge segment and distance d in (1, 2).

    A segment is a run of columns (rows) sharing the same top/bottom (left/right) core
    position, i.e. one rectangle's edge: its AA row has a single gray value.
    """
    H, W = gray.shape
    for edge, prof, along0 in (("top", core.top, core.x0), ("bottom", core.bottom, core.x0),
                               ("left", core.left, core.y0), ("right", core.right, core.y0)):
        for s0, s1, val in _rle(prof):
            if val < 0:
                continue
            along = np.arange(s0, s1) + along0
            for d in (1, 2):
                if edge == "top":
                    ys, xs = np.full_like(along, val - d), along
                elif edge == "bottom":
                    ys, xs = np.full_like(along, val - 1 + d), along
                elif edge == "left":
                    ys, xs = along, np.full_like(along, val - d)
                else:
                    ys, xs = along, np.full_like(along, val - 1 + d)
                ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
                yield edge, d, ys[ok], xs[ok]


def piecewise_expected(v: np.ndarray, edge: str, fallback: float) -> np.ndarray:
    """Expected AA gray along one straight edge segment.

    Overlapping rectangles can share an integer edge but differ in their sub-pixel edge,
    so the AA row is piecewise constant. Runs of one exact value at least LONG_H (top/
    bottom) or LONG_V (left/right; and touching an end of the segment) px long are bar
    AA; shorter runs (glyph remnants and 1-px transitions) take the darker of the
    neighbouring long runs' values.
    """
    horiz = edge in ("top", "bottom")
    lmin = LONG_H if horiz else LONG_V
    runs = _rle(v)
    n = len(v)
    if horiz:
        longs = [(a, b, val) for a, b, val in runs if b - a >= lmin]
    else:
        # a glyph stem past a left/right edge is itself a long constant run; a bar
        # rectangle's AA column reaches the end of its segment (bars are rarely stacked)
        longs = [(a, b, val) for a, b, val in runs
                 if b - a >= lmin and (a == 0 or b == n or b - a >= 0.9 * n)]
        if not longs and n and v[0] == v[-1]:
            return np.full(v.shape, float(v[0]), np.float32)
    if not longs:
        m, share = _mode(v)
        base = m if share >= 0.5 else fallback
        return np.full(v.shape, float(base), np.float32)
    out = np.empty(v.shape, np.float32)
    for a, b, val in runs:
        if b - a >= lmin:
            out[a:b] = val
            continue
        left = [lv for (la, lb, lv) in longs if lb <= a]
        right = [rv for (ra, rb, rv) in longs if ra >= b]
        nb = ([left[-1]] if left else []) + ([right[0]] if right else [])
        out[a:b] = float(min(nb))
    return out


def expected_image(gray: np.ndarray, core: Core, win, bg: float, black: float = 0.0,
                   min_seg: int = 4):
    """Expected gray (bar + paper, no text) over window `win`, step mask, per-edge modes.

    Each straight segment's AA rows (d = 1, 2) take the mode of that segment (short
    segments use the edge-wide mode). Pixels in the AA of two edges (corners) combine
    both coverages. Returns (expected, step_mask, modes).
    """
    wx0, wy0, wx1, wy1 = win
    exp = np.full((wy1 - wy0, wx1 - wx0), bg, np.float32)
    covmap = np.zeros_like(exp)
    den = max(bg - black, 1.0)
    segs = list(edge_segments(gray, core))
    modes = {}
    for e in EDGES:
        for d in (1, 2):
            v = [gray[ys, xs] for (ee, dd, ys, xs) in segs if ee == e and dd == d]
            if v:
                modes[(e, d)] = _mode(np.concatenate(v))
    for (e, d, ys, xs) in segs:
        if ys.size == 0:
            continue
        ev = piecewise_expected(gray[ys, xs], e, modes.get((e, d), (bg, 0.0))[0])
        if d == 2:  # paper 2 px out: darker long runs are rules or text, not bar AA
            ev = np.where(ev < bg - 2 * THR_MIN, bg, ev)
        c = (bg - np.minimum(ev, bg)) / den
        iy, ix = ys - wy0, xs - wx0
        ok = (iy >= 0) & (iy < exp.shape[0]) & (ix >= 0) & (ix < exp.shape[1])
        iy, ix, c = iy[ok], ix[ok], c[ok]
        # combine with coverage already there (pixel in the AA of two edges)
        prev = covmap[iy, ix]
        covmap[iy, ix] = 1 - (1 - prev) * (1 - c)
    # outer corners of the bbox: product of the two edges' coverages
    x0, y0, x1, y1 = core.rect
    cov = {k: (bg - v[0]) / den for k, v in modes.items()}
    for ve in ("top", "bottom"):
        for he in ("left", "right"):
            for dv in (1, 2):
                for dh in (1, 2):
                    cy = y0 - dv if ve == "top" else y1 - 1 + dv
                    cx = x0 - dh if he == "left" else x1 - 1 + dh
                    if wy0 <= cy < wy1 and wx0 <= cx < wx1:
                        covmap[cy - wy0, cx - wx0] = max(covmap[cy - wy0, cx - wx0],
                                                         cov.get((ve, dv), 0) * cov.get((he, dh), 0))
    exp = bg - covmap * den
    # step transitions: the AA of a step's short face is not modelled; exclude 1 px around it
    step = np.zeros(exp.shape, bool)
    for prof, along0, horiz in ((core.top, core.x0, True), (core.bottom, core.x0, True),
                                (core.left, core.y0, False), (core.right, core.y0, False)):
        for k in range(1, len(prof)):
            a, b_ = prof[k - 1], prof[k]
            if a < 0 or b_ < 0 or a == b_:
                continue
            lo, hi = min(a, b_) - 2, max(a, b_) + 2
            p = along0 + k
            if horiz:
                step[max(0, lo - wy0):max(0, hi - wy0), max(0, p - 2 - wx0):max(0, p + 2 - wx0)] = True
            else:
                step[max(0, p - 2 - wy0):max(0, p + 2 - wy0), max(0, lo - wx0):max(0, hi - wx0)] = True
    return exp, step, modes


# --------------------------------------------------------------------------- line metrics
@dataclass
class LineMetrics:
    ink_top: int        # first row with any ink (ascender/cap tops)
    xh_top: int         # first row of the dense x-height body
    baseline: int       # last row of the dense body (row just above the baseline)
    ink_bot: int        # last row with any ink (descender bottoms)
    n_cols: int         # visible columns used

    @property
    def height(self) -> int:
        return self.ink_bot - self.ink_top + 1


def line_metrics(gray: np.ndarray, band, exclude_rects, bg: float = 255.0,
                 min_cols: int = 20) -> LineMetrics | None:
    """Vertical ink metrics of a text line from its visible (non-bar) columns.

    band = (x0, y0, x1, y1) of the line (OCR line box); exclude_rects are bar rects.
    """
    H, W = gray.shape
    bx0, by0 = max(0, int(np.floor(band[0]))), max(0, int(np.floor(band[1])) - 1)
    bx1, by1 = min(W, int(np.ceil(band[2]))), min(H, int(np.ceil(band[3])) + 1)
    if bx1 - bx0 < min_cols or by1 - by0 < 4:
        return None
    keep = np.ones(bx1 - bx0, bool)
    for (x0, y0, x1, y1) in exclude_rects:
        if y1 <= by0 or y0 >= by1:
            continue
        a, b = max(bx0, x0 - 3) - bx0, min(bx1, x1 + 3) - bx0
        if b > a:
            keep[a:b] = False
    if keep.sum() < min_cols:
        return None
    ink = np.clip((bg - gray[by0:by1, bx0:bx1][:, keep].astype(np.float32)) / max(bg, 1.0), 0, 1)
    prof = ink.sum(axis=1)
    mx = float(prof.max())
    if mx < 2.0:
        return None
    faint = np.flatnonzero(prof >= max(0.04 * mx, 0.5))
    top, bot = int(faint[0]), int(faint[-1])
    if bot - top < 4:
        return None
    # x-height line and baseline: the sharpest rise / fall of the ink profile in the
    # upper / lower half (capitals, digits and ascenders only add a weaker shoulder)
    d = np.diff(prof[top:bot + 2], prepend=0.0)
    mid = (bot - top) // 2
    xh = top + int(np.argmax(d[:mid + 1]))
    base = top + mid + int(np.argmin(d[mid + 1:])) if bot - top > mid else bot
    return LineMetrics(ink_top=by0 + top, xh_top=by0 + xh, baseline=by0 + base,
                       ink_bot=by0 + bot, n_cols=int(keep.sum()))


# --------------------------------------------------------------------------- detection
@dataclass
class Remnant:
    edge: str
    kind: str
    n_px: int                # pixels in the component (weak mask)
    ink: float               # sum of excess coverage (pixel units)
    depth: int               # outward extent beyond the core edge (px)
    runs: list               # contact runs along the edge, bar-relative [start, end)
    extent: list             # [along0, along1, out0, out1] bar-relative bbox
    in_word_box: bool = False  # touches an OCR box of a word overlapping the bar


@dataclass
class BarResult:
    status: str                       # ok | irregular | no_core | page_edge
    rect: tuple | None = None         # core bbox (x0, y0, x1, y1)
    steps: int = 0                    # extra straight edge segments (multi-rectangle bar)
    thr: float = THR
    modes: dict = field(default_factory=dict)   # "top1": [gray, share], ...
    remnants: list = field(default_factory=list)
    explained_px: int = 0             # ink touching the ring but explained (words/bars)
    metrics: LineMetrics | None = None

    def edge_summary(self, glyph_only: bool = True) -> dict:
        out = {e: {"n": 0, "px": 0, "ink": 0.0, "kinds": {}} for e in EDGES}
        for r in self.remnants:
            if glyph_only and r.kind not in GLYPH_KINDS:
                continue
            s = out[r.edge]
            s["n"] += 1
            s["px"] += r.n_px
            s["ink"] = round(s["ink"] + r.ink, 2)
            s["kinds"][r.kind] = s["kinds"].get(r.kind, 0) + 1
        return out

    def to_json(self) -> dict:
        d = {"status": self.status, "rect": self.rect, "steps": self.steps, "thr": self.thr, "modes": self.modes,
             "explained_px": self.explained_px,
             "remnants": [asdict(r) for r in self.remnants],
             "metrics": asdict(self.metrics) if self.metrics else None}
        return d


def _runs(pos: np.ndarray) -> list:
    if pos.size == 0:
        return []
    pos = np.unique(pos)
    br = np.flatnonzero(np.diff(pos) > 1)
    starts = np.r_[pos[0], pos[br + 1]]
    ends = np.r_[pos[br], pos[-1]] + 1
    return [[int(a), int(b)] for a, b in zip(starts, ends)]


def _is_rule(edge, ys, xs, rect, runs, depth, col_ink) -> bool:
    """A straight uniform line along the edge (underline, table rule), not glyph tops.

    One contact run over >= 90% of the edge, at most 3 px deep, and nearly constant ink
    per position along the edge (glyph tops vary letter to letter).
    """
    x0, y0, x1, y1 = rect
    elen = (x1 - x0) if edge in ("top", "bottom") else (y1 - y0)
    if elen < 15 or depth > 3 or len(runs) != 1 or runs[0][1] - runs[0][0] < 0.9 * elen:
        return False
    v = np.asarray(col_ink, np.float64)
    return v.size > 0 and float(v.std()) <= 0.15 * max(float(v.mean()), 1e-6)


def _classify(edge: str, ys: np.ndarray, xs: np.ndarray, rect, runs, depth: int,
              m: LineMetrics | None, large: bool, col_ink=()) -> str:
    x0, y0, x1, y1 = rect
    if large:
        return "large"
    if _is_rule(edge, ys, xs, rect, runs, depth, col_ink):
        return "rule"
    if edge == "top":
        width = max(b - a for a, b in runs)
        if m is not None and ys.min() >= m.xh_top - 1:
            return "xheight_top"
        return "ascender" if width <= 3 else "cap_top"
    if edge == "bottom":
        if m is not None:
            return "descender" if ys.max() >= m.baseline + 2 else "baseline_fragment"
        return "descender" if depth >= 3 else "baseline_fragment"
    # left / right
    if m is not None:
        return "tall_fragment" if ys.min() <= m.xh_top - 2 else "lowercase_fragment"
    return "fragment"


def analyse_bar(gray: np.ndarray, hint, bg: float = 255.0, other_rects=(), explain_boxes=(),
                overlap_boxes=(), metrics: LineMetrics | None = None, thr: float = THR,
                black: float = 0.0) -> BarResult:
    """Detect remnant ink around one bar.

    hint: ingest bbox (x, y, w, h). other_rects: other bars' core rects (x0, y0, x1, y1).
    explain_boxes: OCR boxes of visible words not overlapping this bar (x0, y0, x1, y1 float).
    overlap_boxes: OCR boxes of words overlapping this bar (do not explain ink; flagged).
    """
    H, W = gray.shape
    core = bar_core(gray, *hint)
    if core is None:
        return BarResult("no_core", thr=thr)
    rect = core.rect
    if core.fill < MIN_FILL:
        return BarResult("irregular", rect=rect, thr=thr)
    x0, y0, x1, y1 = rect
    if x0 < 2 or y0 < 2 or x1 > W - 2 or y1 > H - 2:
        return BarResult("page_edge", rect=rect, thr=thr)
    win = (max(0, x0 - MARGIN), max(0, y0 - MARGIN), min(W, x1 + MARGIN), min(H, y1 + MARGIN))
    wx0, wy0, wx1, wy1 = win
    g = gray[wy0:wy1, wx0:wx1].astype(np.float32)
    exp, step, modes = expected_image(gray, core, win, bg, black)
    exc = exp - g
    cm = np.zeros(g.shape, bool)
    cm[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = core.mask
    excl = cm | step
    for (a0, b0, a1, b1) in other_rects:
        excl[max(0, b0 - 2 - wy0):max(0, b1 + 2 - wy0), max(0, a0 - 2 - wx0):max(0, a1 + 2 - wx0)] = True

    def boxmask(boxes):
        mk = np.zeros(g.shape, bool)
        for (a0, b0, a1, b1) in boxes:
            ia0, ib0 = int(np.floor(a0)) - wx0, int(np.floor(b0)) - wy0
            ia1, ib1 = int(np.ceil(a1)) - wx0, int(np.ceil(b1)) - wy0
            mk[max(0, ib0):max(0, ib1), max(0, ia0):max(0, ia1)] = True
        return mk

    explained = boxmask(explain_boxes) & ~cm
    ovl = boxmask(overlap_boxes)
    weak_t = max(thr * 0.5, 8.0)
    weak_all = (exc >= weak_t) & ~excl
    strong = exc >= thr
    ring = cv2.dilate(cm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~cm
    res = BarResult("ok", rect=rect, thr=thr, metrics=metrics, steps=core.steps,
                    modes={f"{e}{d}": [round(v[0], 1), round(v[1], 3)] for (e, d), v in modes.items()})
    # explained ink touching the ring (bookkeeping only)
    ne, labe = cv2.connectedComponents(weak_all.astype(np.uint8), connectivity=8)
    for j in set(np.unique(labe[ring & weak_all])) - {0}:
        comp = labe == j
        if (comp & strong).any():
            res.explained_px += int((comp & explained).sum())
    weak = weak_all & ~explained
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    # per-pixel edge side from the core profiles (window coordinates)
    tcol = np.full(g.shape[1], -1)
    bcol = np.full(g.shape[1], -1)
    lrow = np.full(g.shape[0], -1)
    rrow = np.full(g.shape[0], -1)
    tcol[x0 - wx0:x1 - wx0] = np.where(core.top >= 0, core.top - wy0, -1)
    bcol[x0 - wx0:x1 - wx0] = np.where(core.bottom >= 0, core.bottom - wy0, -1)
    lrow[y0 - wy0:y1 - wy0] = np.where(core.left >= 0, core.left - wx0, -1)
    rrow[y0 - wy0:y1 - wy0] = np.where(core.right >= 0, core.right - wx0, -1)
    for j in range(1, n):
        comp = lab == j
        if not (comp & ring).any() or not (comp & strong).any():
            continue
        cy, cx = np.nonzero(comp)
        ry, rx = np.nonzero(comp & ring)
        side = np.full(ry.size, "", object)
        tv, bv = tcol[rx], bcol[rx]
        lv, rv = lrow[ry], rrow[ry]
        side[(tv >= 0) & (ry < tv)] = "top"
        side[(side == "") & (bv >= 0) & (ry >= bv)] = "bottom"
        side[(side == "") & (lv >= 0) & (rx < lv)] = "left"
        side[(side == "") & (rv >= 0) & (rx >= rv)] = "right"
        counts = {e: int((side == e).sum()) for e in EDGES}
        if max(counts.values()) == 0:  # corner-only contact: dominant outward direction
            out_v = max(y0 - wy0 - cy.min(), cy.max() - (y1 - 1 - wy0))
            out_h = max(x0 - wx0 - cx.min(), cx.max() - (x1 - 1 - wx0))
            if out_v >= out_h:
                edge = "top" if cy.min() < y0 - wy0 else "bottom"
            else:
                edge = "left" if cx.min() < x0 - wx0 else "right"
        else:
            edge = max(counts, key=counts.get)
        sel = side == edge
        if edge in ("top", "bottom"):
            pos = rx[sel] + wx0 - x0
            prof = tcol[cx] if edge == "top" else bcol[cx]
            okp = prof >= 0
            if edge == "top":
                depth = int((prof[okp] - cy[okp]).max()) if okp.any() else int(y0 - wy0 - cy.min())
            else:
                depth = int((cy[okp] - prof[okp] + 1).max()) if okp.any() else int(cy.max() - (y1 - 1 - wy0))
            extent = [int(cx.min() + wx0 - x0), int(cx.max() + 1 + wx0 - x0), 0, max(depth, 1)]
        else:
            pos = ry[sel] + wy0 - y0
            prof = lrow[cy] if edge == "left" else rrow[cy]
            okp = prof >= 0
            if edge == "left":
                depth = int((prof[okp] - cx[okp]).max()) if okp.any() else int(x0 - wx0 - cx.min())
            else:
                depth = int((cx[okp] - prof[okp] + 1).max()) if okp.any() else int(cx.max() - (x1 - 1 - wx0))
            extent = [int(cy.min() + wy0 - y0), int(cy.max() + 1 + wy0 - y0), 0, max(depth, 1)]
        depth = max(depth, 1)
        runs = _runs(pos) or [[int(extent[0]), int(extent[0]) + 1]]
        large = bool(cy.min() == 0 or cx.min() == 0 or cy.max() == g.shape[0] - 1
                     or cx.max() == g.shape[1] - 1)
        e_c = np.where(comp, np.clip(exc, 0, None), 0.0)
        if edge in ("top", "bottom"):
            col_ink = e_c.sum(axis=0)[x0 - wx0:x1 - wx0]
        else:
            col_ink = e_c.sum(axis=1)[y0 - wy0:y1 - wy0]
        if len(runs) == 1:
            col_ink = col_ink[runs[0][0]:runs[0][1]]
        kind = _classify(edge, cy + wy0, cx + wx0, rect, runs, depth, metrics, large, col_ink)
        res.remnants.append(Remnant(
            edge=edge, kind=kind, n_px=int(comp.sum()),
            ink=round(float(np.clip(exc[comp], 0, None).sum() / max(bg - black, 1.0)), 2),
            depth=depth, runs=runs, extent=extent, in_word_box=bool((comp & ovl).any())))
    return res


# --------------------------------------------------------------------------- AA learning
def learn_aa(samples: list[tuple[np.ndarray, Core]], min_seg: int = 8) -> dict:
    """Learn the bar-edge AA model from straight edge segments.

    samples: (gray, Core) pairs. For every segment of >= min_seg px, the outer row (d=1)
    should hold one gray value. Reports how often that holds exactly, the residual
    quantiles of the non-mode pixels lighter than the mode (darker ones may be remnants;
    lighter ones can only be noise or a mis-modelled edge), and the ink threshold.
    """
    shares, light, modes1, modes2 = [], [], [], []
    n_seg = 0
    for gray, core in samples:
        for (e, d, ys, xs) in edge_segments(gray, core):
            if ys.size < min_seg:
                continue
            v = gray[ys, xs].astype(np.float32)
            m, share = _mode(gray[ys, xs])
            if d == 1:
                n_seg += 1
                shares.append(share)
                modes1.append(m)
                ev = piecewise_expected(gray[ys, xs], e, m)
                light.append(v[v > ev] - ev[v > ev])
            else:
                modes2.append(m)
    lr = np.concatenate(light) if light else np.zeros(0)
    lr = lr[lr > 0]
    shares = np.array(shares) if shares else np.zeros(1)
    tot = float(sum(len(x) for x in light)) if light else 0.0
    q = {f"p{p}": float(np.percentile(lr, p)) if lr.size else 0.0 for p in (50, 90, 99)}
    # The pages are lossless renders: most segments are exactly constant, so there is no
    # pixel noise to learn a threshold from. Lighter-than-expected residuals come from
    # transitions between AA levels and short AA runs the piecewise model does not
    # capture; they are reported, and the ink threshold stays at THR (set from the
    # synthetic validation: px precision vs recall).
    thr = THR
    return {
        "n_segments": n_seg,
        "exact_segments": float((shares >= 0.999).mean()),
        "segments_share_ge_0.9": float((shares >= 0.9).mean()),
        "median_share": float(np.median(shares)),
        "lighter_than_mode_px": int(tot),
        "lighter_residual_quantiles": q,
        "aa_d1_gray_hist": np.histogram(modes1, bins=[0, 40, 80, 120, 160, 200, 240, 254, 256])[0].tolist(),
        "d2_is_paper": float(np.mean(np.array(modes2) >= 250)) if modes2 else None,
        "thr": thr,
    }
