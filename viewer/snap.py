"""Snap a drawn candidate to the edge ink around its bar (viewer aid, not evidence).

The overlay's pen and baseline are approximate when the line fit is not exact/good. This slides the
drawn candidate by (dx, dy) so the parts of its glyphs that would stick out past the bar edges best match
the ink that is really visible in the thin strips around the bar.

Only what is on the page is used: the observed ink is the strip pixels' darkness above the strip's own
level along the edge (so the bar's uniform antialiased edge is not mistaken for letters). Pixels within
enhance.GUARD px of a bar that is not cleared are never read. The shift is limited so the drawn ink stays
inside the bar apart from an edge sliver, and to SNAP_MAX_DY vertically.

Any candidate can be slid into a better alignment, so this says nothing about whether it is right: the
response states how far it moved and how much edge ink there was.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from . import data, enhance

SS = 4                  # supersampling: shifts in steps of 1/SS px
STRIP = 3               # px of edge strip read on each side of the bar
SNAP_MAX_DY = 2.0       # px the baseline may move
MIN_EDGE_INK = 0.25     # total observed edge ink (px of full ink) below which there is nothing to snap to


def _edge_obs(g: np.ndarray, bx0: int, by0: int, bx1: int, by1: int, bg: float, guard: np.ndarray):
    """(observed ink, visible share, strip mask) on the window. Observed ink is the darkness above the strip's
    own level along each edge; visible share = 1 - that level (a strip row the bar half-covers shows hidden
    ink at half strength)."""
    h, w = g.shape
    ink = np.clip((bg - g) / max(bg - 0.0, 1.0), 0.0, 1.0)
    obs = np.zeros_like(ink)
    vis = np.ones_like(ink)
    strip = np.zeros(g.shape, bool)
    for r in list(range(max(0, by0 - STRIP), by0)) + list(range(by1, min(h, by1 + STRIP))):
        seg = slice(max(0, bx0 - STRIP), min(w, bx1 + STRIP))
        v = ink[r, seg]
        m = float(np.median(v))
        obs[r, seg] = np.clip(v - m, 0, 1)
        vis[r, seg] = 1.0 - m
        strip[r, seg] = True
    for c in list(range(max(0, bx0 - STRIP), bx0)) + list(range(bx1, min(w, bx1 + STRIP))):
        v = ink[by0:by1, c]
        if v.size:
            m = float(np.median(v))
            obs[by0:by1, c] = np.clip(v - m, 0, 1)
            vis[by0:by1, c] = 1.0 - m
            strip[by0:by1, c] = True
    strip &= ~guard
    obs[~strip] = 0.0
    return obs, vis, strip


def snap(con, sha: str, page_no: int, bar, font, text: str, lp: float, base: float,
         slack: float) -> dict | None:
    """{dx, dy, edge_ink, sse_before, sse_after, note} for a candidate drawn with `font` (PIL, at page
    size) at pen `lp`, baseline `base`; None when the page or font is unavailable."""
    gray = data._gray(con, sha, page_no)
    if gray is None or font is None or not text.strip():
        return None
    bx, by, bw, bh = int(bar["x"]), int(bar["y"]), int(bar["w"]), int(bar["h"])
    pad = 8
    X0, Y0 = max(0, bx - pad), max(0, by - pad)
    X1, Y1 = min(gray.shape[1], bx + bw + pad), min(gray.shape[0], by + bh + pad)
    others = [{"x": r["x"], "y": r["y"], "w": r["w"], "h": r["h"]} for r in data._bar_rows(con, sha, page_no)
              if data.normalize_purpose(r["_purpose"]) not in data.CANDIDATE_OK]
    guard = enhance.guard_mask([X0, Y0, X1, Y1], others)
    bg = float(bar["bg"]) if "bg" in bar.keys() and bar["bg"] is not None else 255.0
    g = gray[Y0:Y1, X0:X1].astype(np.float64)
    g[guard] = bg
    obs, vis, strip = _edge_obs(g, bx - X0, by - Y0, bx + bw - X0, by + bh - Y0, bg, guard)
    edge_ink = float(obs.sum())

    # allowed shifts: drawn ink stays within the bar (+ slack); baseline within SNAP_MAX_DY
    l, t, r, b = font.getbbox(text.strip(), anchor="ls")
    lead = font.getlength(text[:len(text) - len(text.lstrip())])
    il, ir = lp + lead + l, lp + lead + r
    dx_lo, dx_hi = (bx - slack) - il, (bx + bw + slack) - ir
    dy_lo = max(-SNAP_MAX_DY, (by - slack) - (base + t))
    dy_hi = min(SNAP_MAX_DY, (by + bh + slack) - (base + b))
    if dx_lo > dx_hi:
        dx_lo = dx_hi = 0.0
    if dy_lo > dy_hi:
        dy_lo = dy_hi = 0.0
    dx_lo, dx_hi = max(dx_lo, -12.0), min(dx_hi, 12.0)   # never slide further than a few glyphs

    # render once at SS x on a canvas with room for every shift, then slice and box-downsample
    big = font.font_variant(size=font.size * SS)
    mx, my = int(np.ceil(max(abs(dx_lo), abs(dx_hi)))) + 1, int(np.ceil(SNAP_MAX_DY)) + 1
    W, H = (X1 - X0 + 2 * mx) * SS, (Y1 - Y0 + 2 * my) * SS
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text(((lp - X0 + mx) * SS, (base - Y0 + my) * SS), text, font=big, fill=255, anchor="ls")
    canvas = np.asarray(im, np.float64) / 255.0
    wh, ww = (Y1 - Y0), (X1 - X0)

    def pred(ix: int, iy: int) -> np.ndarray:
        # pred(page px p) = canvas at SS*(p + m) - shift; shift = (ix, iy) in 1/SS px
        y0, x0 = my * SS - iy, mx * SS - ix
        sub = canvas[y0:y0 + wh * SS, x0:x0 + ww * SS]
        return sub.reshape(wh, SS, ww, SS).mean(axis=(1, 3)) * vis

    def sse(p: np.ndarray) -> float:
        return float(((p - obs)[strip] ** 2).sum())

    before = sse(pred(0, 0))
    if edge_ink < MIN_EDGE_INK:
        return {"dx": 0.0, "dy": 0.0, "edge_ink": round(edge_ink, 2), "sse_before": round(before, 3),
                "sse_after": round(before, 3), "note": "Snap: no edge ink around this bar to snap to."}
    best = (before, 0, 0)
    for iy in range(int(np.ceil(dy_lo * SS)), int(np.floor(dy_hi * SS)) + 1):
        for ix in range(int(np.ceil(dx_lo * SS)), int(np.floor(dx_hi * SS)) + 1):
            s = sse(pred(ix, iy))
            if s < best[0] - 1e-9 or (abs(s - best[0]) <= 1e-9 and abs(ix) + abs(iy) < abs(best[1]) + abs(best[2])):
                best = (s, ix, iy)
    s, ix, iy = best
    dx, dy = ix / SS, iy / SS
    return {"dx": dx, "dy": dy, "edge_ink": round(edge_ink, 2), "sse_before": round(before, 3),
            "sse_after": round(s, 3),
            "note": (f"Snapped to edge ink: moved {dx:+.2f} px across, {dy:+.2f} px down "
                     f"(mismatch {before:.2f} -> {s:.2f}; edge ink {edge_ink:.1f}). "
                     f"Any candidate can be aligned this way: this is not evidence it is right.")}
