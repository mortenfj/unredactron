"""Edge enhancement: amplify what is already in the pixels around a cleared bar. PROTOTYPE.

Self-contained (numpy + Pillow, like the rest of the viewer image); served at /enhance (app.py) behind
the same purpose gate as /overlay and drawn by the 'enhance edges' toggle (page.js), opt-in. Every method is a deterministic function of the observed pixels with the
formula stated below. Nothing is drawn, inpainted, sharpened by a learned model or guessed.

Notation: g = observed gray (0..255), bg = paper gray, black = bar gray, k = slider in [0, 1].

Global monotone maps (the same curve for every pixel; order of gray values is kept):
* gamma       out = 255 * (g/255)^(1/G), G = 1 + 11k.               Lifts the dark end only.
* endstretch  u = 2g/255 - 1; out = 127.5 * (1 + sign(u)*|u|^G), G = 1 + 15k.
              Stretches both ends (near black and near paper), compresses the middle.
* window      three straight segments: [0, w] -> [0, 110], [w, 255-w] -> [110, 145],
              [255-w, 255] -> [145, 255], w = 127.5 * (3/127.5)^k.  The strongest end stretch.
* levels      out = 255 * rank(g) / (n - 1), rank among the n distinct gray values present in the
              window; blended with g by k. Every distinct value gets its own step. On a noisy
              page all 256 values occur and it turns into the identity.

Bar-model methods. The model E is "this bar over blank paper": for each pixel line parallel to a
bar edge, within ZONE px of that edge, the expected gray is the value the line itself holds over
long runs (lossless pages: an anti-aliased bar edge has one gray value all along a straight edge),
or the line's running light envelope (85% quantile over 31 px) when it has no long runs (noisy
pages; ink can only darken a line, so the envelope is the bar's cover over bare paper). Corners use the product of
the two edges' coverages (the 1-4 pixels where both edges are partial are left unmodelled and
never amplified). Deeper inside the bar E = black, elsewhere E = bg. The model takes
nothing from fonts, text or candidates.
* unmix       T = (g - black) / (E - black); out = 255 * (1 - A*(1 - T)), A = 1 + 7k.
              A partly covered pixel holds g = t*(1 - B) + black*B (t = what lies under the bar's
              partial cover, B = cover). T is t/bg with B taken from E. Reads: "share of the
              expected light that arrived"; 255 = exactly the bar over blank paper. Pixels with
              E - black < UNMIX_MIN_SPAN carry no usable signal: shown black (bar) or as observed. Lighter than
              expected by more than 4%: tinted blue.
* residual    r = E - g; red tint for r > 0 (darker than expected), blue for r < 0, tint strength
              min(1, A*|r|/255), A = 4^(4k) (1..256), over a dimmed copy of the page.
              Reads: "darker / lighter than the bar-over-paper model by |r| gray levels".
* along       d = |g[i+1] - g[i-1]| / 2 along each edge-parallel line in the zone (no model at
              all: the bar's own edge is constant along the line, so d = 0 there);
              out = 255 - min(255, A*d), A = 4^(4k), over white.

Purpose gate (same pattern as overlay.py): enhance_png returns None unless the bar's purpose is in
data.CANDIDATE_OK. The layer covers the bar's crop box only. Every other bar on the page whose
purpose is not in CANDIDATE_OK (victim_likely, uncertain, staff_privacy, unclassified) blanks a
guard zone of GUARD px around its bbox: those pixels are replaced by paper before any computation
and are fully transparent in the output, so their neighbourhood is never enhanced.
"""
from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image

from . import data

ZONE = 3               # lines modelled on each side of a bar edge (px)
LONG_H, LONG_V = 8, 6  # min constant run that counts as bar edge (as remnants.detect)
ENVELOPE_WIN = 31      # lines without long runs (noisy pages): running quantile over this many px
ENVELOPE_Q = 0.85      # ... at this quantile (light envelope: hidden or visible ink only darkens)
DARK_T = 40            # as ingest.bars: darker than this counts as bar interior
UNMIX_MIN_SPAN = 8.0   # E - black below this: one gray level is > 12% of the span, not shown
UNMIX_DEEP_SPAN = 3.0  # advanced "deep rim" mode: shown down to this span (coarse steps: 1 level = 1/3..1/8)
GUARD = 8              # px around non-cleared bars that are never enhanced
MX, MY = 14, 8         # window margin around the bar (inside data.crop_box)
MODEL_METHODS = ("unmix", "residual", "along")
GLOBAL_METHODS = ("gamma", "endstretch", "window", "levels")
METHODS = GLOBAL_METHODS + MODEL_METHODS


# ------------------------------------------------------------------ global monotone maps
def lut(method: str, k: float, present: np.ndarray | None = None) -> np.ndarray:
    """256-entry float lookup table of a global monotone map."""
    g = np.arange(256, dtype=np.float64)
    k = float(min(1.0, max(0.0, k)))
    if method == "gamma":
        return 255.0 * (g / 255.0) ** (1.0 / (1.0 + 11.0 * k))
    if method == "endstretch":
        u = 2.0 * g / 255.0 - 1.0
        return 127.5 * (1.0 + np.sign(u) * np.abs(u) ** (1.0 + 15.0 * k))
    if method == "window":
        w = 127.5 * (3.0 / 127.5) ** k
        return np.interp(g, [0.0, w, 255.0 - w, 255.0], [0.0, 110.0, 145.0, 255.0])
    if method == "levels":
        vals = np.unique(present) if present is not None and present.size else g
        rank = np.searchsorted(vals, g, side="right") - 1
        spread = 255.0 * np.clip(rank, 0, None) / max(len(vals) - 1, 1)
        return (1.0 - k) * g + k * spread
    raise ValueError(method)


# ------------------------------------------------------------------ bar-over-paper model
def _runs(v: np.ndarray) -> list[tuple[int, int]]:
    cut = np.flatnonzero(np.diff(v) != 0) + 1
    b = np.concatenate([[0], cut, [len(v)]])
    return list(zip(b[:-1].tolist(), b[1:].tolist()))


def _running_envelope(v: np.ndarray, win: int) -> np.ndarray:
    """Running ENVELOPE_Q quantile: the light envelope of a noisy line (ink only darkens it)."""
    n = len(v)
    win = min(win, n if n % 2 else n - 1)
    if win < 3:
        return np.full(n, float(np.quantile(v, ENVELOPE_Q)))
    h = win // 2
    p = np.pad(v.astype(np.float64), h, mode="edge")
    return np.quantile(np.lib.stride_tricks.sliding_window_view(p, win), ENVELOPE_Q, axis=1)


def line_expected(v: np.ndarray, horizontal: bool) -> tuple[np.ndarray, bool]:
    """(expected gray along one edge-parallel line, exact?).

    Long constant runs are the bar edge (or paper); short runs between them (glyph ink, 1-px
    transitions) take the lighter neighbouring long run, so that ink is never under-reported and
    a line of visible text crossing the zone cannot make the model darker than the page.
    Lines with no long run are noisy: running light envelope, exact = False.
    """
    n = len(v)
    lmin = LONG_H if horizontal else LONG_V
    runs = _runs(v)
    if horizontal:
        longs = [(a, b) for a, b in runs if b - a >= lmin]
    else:  # a glyph stem beside a left/right edge is itself a long run: require a segment end
        longs = [(a, b) for a, b in runs if b - a >= lmin and (a == 0 or b == n or b - a >= 0.9 * n)]
    if not longs:
        return _running_envelope(v, ENVELOPE_WIN), False
    out = np.empty(n, np.float64)
    for a, b in runs:
        if (a, b) in longs:
            out[a:b] = v[a]
            continue
        nb = [float(v[la]) for la, lb in longs if lb <= a][-1:] + [float(v[ra]) for ra, rb in longs if ra >= b][:1]
        out[a:b] = max(nb)
    return out, True


def bar_cover(g: np.ndarray, x: int, y: int, w: int, h: int, bg: float, black: float):
    """(cover B of one bar over the window from its own edge lines, share of exact lines,
    mask of corner pixels where both edges are partial and the model is not trusted).

    g: window gray (float), bar bbox (x, y, w, h) in window coordinates.
    """
    H, W = g.shape
    den = max(bg - black, 1.0)
    cov = lambda e: np.clip((bg - e) / den, 0.0, 1.0)  # noqa: E731
    B = np.zeros((H, W))
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return B, 1.0, np.zeros((H, W), bool)
    B[y0:y1, x0:x1] = 1.0
    unmodelled = np.zeros((H, W), bool)
    z = max(1, min(ZONE, (x1 - x0) // 2, (y1 - y0) // 2))
    n_exact = n_lines = 0
    cy = np.ones(H)   # typical cover of each row / column (for the corners)
    cx = np.ones(W)
    cy[:max(0, y0 - z)] = 0.0
    cy[min(H, y1 + z):] = 0.0
    cx[:max(0, x0 - z)] = 0.0
    cx[min(W, x1 + z):] = 0.0
    sx0, sx1 = (x0 + z, x1 - z) if x1 - x0 > 2 * z + 4 else (x0, x1)
    sy0, sy1 = (y0 + z, y1 - z) if y1 - y0 > 2 * z + 4 else (y0, y1)
    for edge in (y0, y1):
        for r in range(max(0, edge - z), min(H, edge + z)):
            e, exact = line_expected(g[r, sx0:sx1], True)
            c = cov(e)
            B[r, sx0:sx1] = c
            cy[r] = float(np.median(c))
            n_lines += 1
            n_exact += exact
    for edge in (x0, x1):
        for c_ in range(max(0, edge - z), min(W, edge + z)):
            e, exact = line_expected(g[sy0:sy1, c_], False)
            c = cov(e)
            B[sy0:sy1, c_] = c
            cx[c_] = float(np.median(c))
            n_lines += 1
            n_exact += exact
    # corner squares: separable product of the two edges' typical covers
    for ra, rb in ((max(0, y0 - z), sy0), (sy1, min(H, y1 + z))):
        for ca, cb in ((max(0, x0 - z), sx0), (sx1, min(W, x1 + z))):
            if rb > ra and cb > ca:
                B[ra:rb, ca:cb] = np.outer(cy[ra:rb], cx[ca:cb])
                py, px = (cy[ra:rb] > 0.02) & (cy[ra:rb] < 0.98), (cx[ca:cb] > 0.02) & (cx[ca:cb] < 0.98)
                unmodelled[ra:rb, ca:cb] = np.outer(py, px)   # both edges partial: MuPDF is not separable
    return B, (n_exact / n_lines if n_lines else 1.0), unmodelled


def expected(g: np.ndarray, bars: list[tuple[int, int, int, int]], bg: float = 255.0,
             black: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """(E = bars over blank paper, zone mask of modelled edge lines, share of exact lines)."""
    keep = np.ones(g.shape)
    zone = np.zeros(g.shape, bool)
    shares = []
    skip = np.zeros(g.shape, bool)
    for (x, y, w, h) in bars:
        B, share, um = bar_cover(g, x, y, w, h, bg, black)
        keep *= 1.0 - B
        skip |= um
        shares.append(share)
        zone[max(0, y - ZONE):y + h + ZONE, max(0, x - ZONE):x + w + ZONE] = True
        zone[max(0, y + ZONE):max(0, y + h - ZONE), max(0, x + ZONE):max(0, x + w - ZONE)] = False
    E = black + (bg - black) * keep
    skip |= (keep < 1e-9) & (g >= DARK_T)   # bbox interior that is not dark: not this bar, not modelled
    E[skip] = g[skip]          # unmodelled corner pixels: shown as "as expected", never amplified
    return E, zone, (min(shares) if shares else 1.0)


def _gray3(v: np.ndarray) -> np.ndarray:
    v = np.clip(np.rint(v), 0, 255).astype(np.uint8)
    return np.stack([v, v, v], axis=-1)


def _tint(base: np.ndarray, amount: np.ndarray, colour) -> np.ndarray:
    a = np.clip(amount, 0.0, 1.0)[..., None]
    return base * (1.0 - a) + np.asarray(colour, np.float64) * a


RED, BLUE = (214, 30, 40), (30, 90, 230)


def enhance_array(g: np.ndarray, bars: list[tuple[int, int, int, int]], method: str, k: float,
                  bg: float = 255.0, black: float = 0.0, min_span: float = UNMIX_MIN_SPAN) -> np.ndarray:
    """RGB uint8 of the window `g` (gray) under `method`; bars = cleared bar bboxes in window coords."""
    g = np.asarray(g, np.float64)
    k = float(min(1.0, max(0.0, k)))
    if method == "raw":
        return _gray3(g)
    if method in GLOBAL_METHODS:
        return _gray3(lut(method, k, g.astype(np.uint8))[np.clip(np.rint(g), 0, 255).astype(np.int64)])
    if method not in MODEL_METHODS:
        raise ValueError(method)
    E, zone, _ = expected(g, bars, bg, black)
    if method == "unmix":
        span = E - black
        ok = span >= min_span
        T = np.where(ok, (g - black) / np.where(ok, span, 1.0), 0.0)
        a = 1.0 + 7.0 * k
        out = np.stack([255.0 * np.clip(1.0 - a * (1.0 - np.minimum(T, 1.0)), 0.0, 1.0)] * 3, axis=-1)
        out = _tint(out, np.where(ok & (T > 1.04), a * (T - 1.0), 0.0), BLUE)
        out[~ok] = np.where(g[~ok] < DARK_T, 0.0, g[~ok])[:, None]
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    a = 4.0 ** (4.0 * k)
    if method == "residual":
        r = E - g
        base = np.stack([96.0 + 0.6 * g] * 3, axis=-1)
        out = _tint(base, a * np.maximum(r, 0) / 255.0, RED)
        out = _tint(out, a * np.maximum(-r, 0) / 255.0, BLUE)
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    # along: derivative parallel to the nearest edge, inside the edge zones only
    d = np.zeros(g.shape)
    for (x, y, w, h) in bars:
        H, W = g.shape
        dx = np.zeros(g.shape)
        dx[:, 1:-1] = np.abs(g[:, 2:] - g[:, :-2]) / 2.0
        dy = np.zeros(g.shape)
        dy[1:-1, :] = np.abs(g[2:, :] - g[:-2, :]) / 2.0
        for edge in (y, y + h):
            r0, r1 = max(0, edge - ZONE), min(H, edge + ZONE)
            c0, c1 = max(0, x + ZONE), min(W, x + w - ZONE)
            if r1 > r0 and c1 > c0:
                d[r0:r1, c0:c1] = np.maximum(d[r0:r1, c0:c1], dx[r0:r1, c0:c1])
        for edge in (x, x + w):
            c0, c1 = max(0, edge - ZONE), min(W, edge + ZONE)
            r0, r1 = max(0, y + ZONE), min(H, y + h - ZONE)
            if r1 > r0 and c1 > c0:
                d[r0:r1, c0:c1] = np.maximum(d[r0:r1, c0:c1], dy[r0:r1, c0:c1])
    return _gray3(255.0 - np.minimum(255.0, a * d))


# ------------------------------------------------------------------ gate + PNG
def window_box(bar, img_w: int, img_h: int) -> list[int]:
    return [max(0, bar["x"] - MX), max(0, bar["y"] - MY),
            min(img_w, bar["x"] + bar["w"] + MX), min(img_h, bar["y"] + bar["h"] + MY)]


def guard_mask(box: list[int], others: list[dict]) -> np.ndarray:
    """True where the window lies within GUARD px of a bar that is not cleared."""
    x0, y0, x1, y1 = box
    m = np.zeros((y1 - y0, x1 - x0), bool)
    for o in others:
        a0, b0 = max(x0, o["x"] - GUARD), max(y0, o["y"] - GUARD)
        a1, b1 = min(x1, o["x"] + o["w"] + GUARD), min(y1, o["y"] + o["h"] + GUARD)
        if a1 > a0 and b1 > b0:
            m[b0 - y0:b1 - y0, a0 - x0:a1 - x0] = True
    return m


def auto_k(exact_share: float) -> float:
    """Default strength for method=auto (always unmix): full on lossless edges, gentler on noisy ones."""
    return 0.6 if exact_share >= 0.5 else 0.3


def _rects(r) -> list[tuple[int, int, int, int]]:
    """Rectangles (x, y, w, h) of a bar row: its parts when it is a union of several, else its bbox."""
    try:
        parts = json.loads(r["parts"] or "[]") if (r["n_parts"] or 1) > 1 else []
        out = [(int(a), int(c), int(b) - int(a), int(d) - int(c)) for a, b, c, d in parts]
    except (TypeError, ValueError):
        out = []
    return [q for q in out if q[2] > 0 and q[3] > 0] or [(r["x"], r["y"], r["w"], r["h"])]


def enhance_png(con, sha: str, page_no: int, idx: int, method: str = "auto", k: float | None = None,
                scale: int = 1, deep: bool = False) -> tuple[bytes, dict] | None:
    """(RGBA PNG of the bar's window, info) for a cleared bar; None if not allowed / missing."""
    rec = data.bar_record(con, sha, page_no, idx)
    if rec is None or rec[1] not in data.CANDIDATE_OK:      # purpose gate
        return None
    if method != "auto" and method not in METHODS:
        return None
    bar = rec[0]
    gray = data._gray(con, sha, page_no)
    if gray is None:
        return None
    box = window_box(bar, gray.shape[1], gray.shape[0])
    x0, y0, x1, y1 = box
    cleared, blocked = [], []
    for r in data._bar_rows(con, sha, page_no):
        if r["x"] + r["w"] + GUARD <= x0 or r["x"] - GUARD >= x1 or r["y"] + r["h"] + GUARD <= y0 \
                or r["y"] - GUARD >= y1:
            continue
        ok = data.normalize_purpose(r["_purpose"]) in data.CANDIDATE_OK
        if ok:
            cleared.extend(_rects(r))
        else:
            blocked.append({"x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"]})
    mask = guard_mask(box, blocked)
    bg = float(bar["bg"]) if bar["bg"] is not None else 255.0
    g = gray[y0:y1, x0:x1].astype(np.float64)
    g[mask] = bg                                             # never read by any method
    bars = [(bx - x0, by - y0, bw, bh) for bx, by, bw, bh in cleared]
    _, _, share = expected(g, bars, bg, 0.0)
    chosen = "unmix" if method == "auto" else method
    k = auto_k(share) if k is None else float(k)
    rgb = enhance_array(g, bars, chosen, k, bg, 0.0, UNMIX_DEEP_SPAN if deep else UNMIX_MIN_SPAN)
    rgba = np.dstack([rgb, np.where(mask, 0, 255).astype(np.uint8)])
    rgba[mask] = 0
    im = Image.fromarray(rgba, "RGBA")
    scale = max(1, min(16, int(scale)))
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue(), {"box": box, "method": chosen, "k": k, "exact_share": round(share, 3),
                            "edges": "lossless" if share >= 0.5 else "noisy",
                            "masked_px": int(mask.sum()), "scale": scale, "deep": bool(deep)}
