"""Pixel evidence (ROADMAP Phase 4, layer 2): does a candidate explain the pixels around a bar?

A redaction bar is a black vector rectangle drawn over text that is still underneath. MuPDF
rasterises the text first and then the rectangle with anti-aliased edges, so near the bar the page
shows (a) the partly covered edge columns/rows, whose gray is the hidden glyphs' ink times the
uncovered fraction (the "shadows" of covered letters), and (b) glyph parts that stick out of the
rectangle (ascenders, cap tops, descenders, overhangs). Phase 1 reproduces the glyph rendering
pixel-exactly and gap.bars measures the rectangle to sub-pixel precision, so both can be predicted
for any candidate.

Model
-----
For a candidate c the bar's line is re-rendered in a window around the bar: the visible runs left
and right of the bar at their fitted origins (candidate independent) and prefix + c + suffix at
start pen s (glyph pens quantised to the 1/4-px grid, MuPDF glyph bitmaps, 8-bit source-over).
The bar is composited on top with the fitted rectangle's separable coverage B (gap.bars):

    pred = text_gray * (1 - B) + black * B

and compared with the observed pixels on the window pixels that are not inside the bar core, not
explained by visible glyph ink (dilated 1 px) and not inside other bars / other lines' word boxes:

    log p(obs | c, s) = sum_px log[(1 - eps) N(obs - pred; 0, sigma) + eps / 256]

(sigma, eps learned from the benchmark: residuals of the true text at its best offset). The start
pen s is marginalised over a grid (1/16 px) under a prior around the estimator's anchors: the left
pen (+ prefix, with kerning) and, when the gap is closed, the right pen minus the candidate width.

The summed log-likelihood is multiplied by a temperature tau fitted on the benchmark (pixels are
not independent; tau = 2 fitted best together with a width term 5x wider than the estimator's
sigma: the pixels pin the hidden text's position better than the estimator's sigma claims).

The output is normalised against a baseline: the same score for random strings of the same width
(letters drawn from the candidates' own letter frequencies and capitalisation), giving

    llr = tau * (log p(obs | c) - log mean_r p(obs | r))

"evidence for this candidate vs a random same-width string" in nats. Bars whose edges are padded
or snapped hide everything: then every string predicts the same pixels and llr ~ 0.
"""
from __future__ import annotations

import math
import random
import string
from dataclasses import dataclass, field, replace

import numpy as np

from gap.bars import QX, QY, fit_bar
from render.engine import ENGINES, FontSpec

FT = ENGINES["freetype"]

STEP = 1.0 / 16          # start-pen grid (px)
WIN_X = 5                # window margin left/right of the bar (px)
CORE_B = 0.995           # bar coverage above which a pixel carries no information
START_SD_FLOOR = 0.15    # minimum sd of the start-pen prior (px)
START_MIN_RANGE = 0.45   # minimum half-width of the start-pen search around each anchor (px)


@dataclass
class NoiseModel:
    """Residual model for observed - predicted gray (8-bit levels)."""
    sigma: float = 0.5
    eps: float = 7e-4
    temperature: float = 2.0
    # sd for pixels the bar partly covers (EDGE_B_LO < B < CORE_B). None: same as sigma (pixels-v1). Real
    # bars are not rasterised exactly as modelled: their edge pixels stray by a few levels, which a 0.5
    # sd reads as decisive evidence about the hidden glyphs.
    sigma_edge: float | None = None

    def logpdf(self, r: np.ndarray, partial: np.ndarray | None = None) -> np.ndarray:
        sd = self.sigma
        if self.sigma_edge is not None and partial is not None:
            sd = np.where(partial, self.sigma_edge, self.sigma)
        g = (1.0 - self.eps) * np.exp(-0.5 * (r / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
        return np.log(g + self.eps / 256.0)


EDGE_B_LO = 0.02         # bar coverage above which a pixel counts as an edge pixel (noise.sigma_edge)


# Benchmark dev split (evidence/bench.py): residuals of the true text at its best start are 0 for
# 99.6% of compared pixels, |r| <= 2 for 99.85%, > 20 for 0.12% -> sigma at its 0.5 floor, eps ~ 1e-3.
# tau and the width scale were fitted together on half the dev docs (softmax log-loss of the truth
# among the reranked candidates) and checked on the other half.
# pixels-v2: partly covered bar pixels get sd 4 levels. Real bar edges miss the coverage model by 3-8
# levels on about a third of ink-free edge pixels (cleared bars, exact/good fits; fully visible pixels
# always match), and at sd 0.5 a few such pixels out-voted clear glyph tips. Chosen on the e2e tune half
# with real-like edges (candidates.pixtune: top-1 27% -> 31%, truth llr < -3 on exact/good 4.8% -> 1.6%).
DEFAULT_NOISE = NoiseModel(sigma_edge=4.0)
# width log-likelihood sd = WIDTH_SCALE * estimator sigma (floor WIDTH_FLOOR px); fitted with tau
WIDTH_SCALE = 5.0
WIDTH_FLOOR = 0.05


def combine(width_err, sigma_px: float, llr, wscale: float | None = None, floor: float = WIDTH_FLOOR) -> np.ndarray:
    """Log-score per candidate = width log-likelihood + pixel log-likelihood ratio.

    width_err: candidate gap width - measured gap (px); llr: loglik_ratio from score_candidates
    (None/NaN = not scored: treated as 0, i.e. no pixel evidence either way)."""
    err = np.asarray(width_err, np.float64)
    sw = max(float(sigma_px) * (WIDTH_SCALE if wscale is None else wscale), floor)
    v = np.asarray([0.0 if x is None else x for x in llr], np.float64)
    return -0.5 * (err / sw) ** 2 + np.nan_to_num(v, nan=0.0)


def posterior(scores) -> np.ndarray:
    """Softmax of combined log-scores over the scored set (probability each is right, given one is)."""
    s = np.asarray(scores, np.float64)
    return np.exp(s - np.logaddexp.reduce(s))


@dataclass
class LineContext:
    """What is known about the bar's text line (from the fitted visible text)."""
    spec: FontSpec
    baseline: int
    left_pen: float | None            # pen after the last visible glyph left of the gap (None: unknown)
    right_pen: float | None           # pen before the first visible glyph right of the gap
    left_char: str | None = None      # last visible character before the gap (kerning)
    right_char: str | None = None     # first visible character after the gap (kerning)
    runs: list = field(default_factory=list)   # [(text, origin_x[, spec])] visible runs (static layer)
    exclude_boxes: list = field(default_factory=list)  # [(x0, y0, x1, y1)] ink to ignore (other lines/bars)
    sigma: float = 0.5                # 1-sigma of the anchors (px), when no per-side value is known
    sigma_left: float | None = None   # 1-sigma of left_pen alone (from its run's fit), None = sigma
    sigma_right: float | None = None  # 1-sigma of right_pen alone
    baseline_source: str = "run"      # run (fitted visible text) | bar (guessed from the bar's bottom edge)
    quality: str | None = None        # worst autofit quality of the neighbour runs: exact | good | fair | poor
    edge_glyphs: list = field(default_factory=list)  # [(side, char, pen)] recovered by recover_edge_glyphs


# --------------------------------------------------------------------------- rendering
def _layout(text: str, spec: FontSpec):
    gids, adv, clusters = FT.layout(text, spec)
    return gids, np.asarray(adv, np.float64), clusters


def _qpens(pens: np.ndarray, q: int) -> np.ndarray:
    return np.floor(pens * q + 0.5) / q


def _place(spec: FontSpec, gids, qpens, base: int, canvas: np.ndarray, wx0: int, wy0: int) -> None:
    """Composite glyphs at quantised pens into an 8-bit ink canvas (source-over, like MuPDF)."""
    qy = spec.subpixel_y
    bq = math.floor(base * qy + 0.5) / qy
    ib = math.ceil(bq - 1e-9)
    yph = int(round((ib - bq) * 64))
    H, W = canvas.shape
    for g, pq in zip(gids, qpens):
        ip = math.floor(pq)
        ph = int(round((pq - ip) * 64))
        if ph == 64:
            ip, ph = ip + 1, 0
        arr, bl, bt, *_ = FT._glyph(spec, g, ph, yph)
        if arr.size == 0:
            continue
        gx, gy = ip + bl - wx0, ib - bt - wy0
        h, w = arr.shape
        ys, xs = max(0, gy), max(0, gx)
        ye, xe = min(H, gy + h), min(W, gx + w)
        if ye <= ys or xe <= xs:
            continue
        src = np.rint(arr[ys - gy:ye - gy, xs - gx:xe - gx] * 255.0)
        dst = canvas[ys:ye, xs:xe]
        canvas[ys:ye, xs:xe] = np.rint(255.0 - (255.0 - dst) * (255.0 - src) / 255.0)


def render_run(spec: FontSpec, text: str, origin: float, base: int, canvas, wx0, wy0) -> list[float]:
    """Render a visible run (layout from its origin) into the ink canvas; returns its pens."""
    gids, adv, clusters = _layout(text, spec)
    gp = origin + np.concatenate([[0.0], np.cumsum(adv)])
    _place(spec, gids, _qpens(gp[:-1], spec.subpixel), base, canvas, wx0, wy0)
    return gp.tolist()


@dataclass
class Hidden:
    """Layout of prefix + candidate + suffix relative to its start pen."""
    text: str
    gids: list
    rel: np.ndarray        # pen of each glyph relative to the start pen
    lead: float            # kerning between the visible left char and the hidden text
    width: float           # advance of the hidden text incl. kerning with the right char


def hidden_layout(spec: FontSpec, text: str, left_char: str | None, right_char: str | None) -> Hidden:
    full = (left_char or "") + text + (right_char or "")
    gids, adv, clusters = _layout(full, spec)
    k0 = len(left_char or "")
    k1 = k0 + len(text)
    pens = np.concatenate([[0.0], np.cumsum(adv)])
    # glyph pens; glyphs of the hidden part only
    sel = [i for i, c in enumerate(clusters) if k0 <= c < k1]
    start = pens[sel[0]] if sel else pens[k0] if k0 < len(pens) else 0.0
    lead = 0.0
    if left_char:
        # pen after left_char in context minus its isolated advance = kerning into the hidden text
        iso = float(np.sum(_layout(left_char, spec)[1]))
        lead = start - iso
    end = pens[max(sel) + 1] if sel else start
    return Hidden(text, [gids[i] for i in sel], np.array([pens[i] - start for i in sel]), lead, float(end - start))


# --------------------------------------------------------------------------- bar coverage
def bar_coverage(geom: dict, wx0: int, wy0: int, w: int, h: int) -> np.ndarray:
    """Separable coverage of the fitted rectangle over the window (gap.bars model)."""
    def ov(a0, a1, n, o):
        i = o + np.arange(n, dtype=np.float64)
        return np.clip(np.minimum(i + 1, a1) - np.maximum(i, a0), 0.0, 1.0)
    ox = ov(geom["x0"] - 0.5 / QX, geom["x1"] - 0.5 / QX, w, wx0)
    oy = ov(geom["y0"] - 0.5 / QY, geom["y1"] - 0.5 / QY, h, wy0)
    return np.outer(oy, ox)


# --------------------------------------------------------------------------- scorer
@dataclass
class Scene:
    """Everything candidate-independent for one bar."""
    obs: np.ndarray          # observed gray in the window (float)
    B: np.ndarray            # bar coverage
    static: np.ndarray       # visible-runs ink (8-bit levels)
    mask: np.ndarray         # pixels compared
    wx0: int
    wy0: int
    bg: float
    black: float
    ctx: LineContext
    geom: dict

    @property
    def n_px(self) -> int:
        return int(self.mask.sum())

    def regions(self) -> np.ndarray:
        """Per window pixel: 0 = top/bottom edge strips (rows past or partly past the bar's top/bottom,
        within its x-span), 1 = side strips (columns past or partly past its left/right edge), -1 = core."""
        if getattr(self, "_regions", None) is None:
            h, w = self.obs.shape
            yc = self.wy0 + np.arange(h)[:, None] + 0.5
            xc = self.wx0 + np.arange(w)[None, :] + 0.5
            g = self.geom
            out_y = (yc - 0.5 < g["y0"]) | (yc + 0.5 > g["y1"])
            out_x = (xc - 0.5 < g["x0"]) | (xc + 0.5 > g["x1"])
            reg = np.full((h, w), -1, np.int8)
            out_x, out_y = np.broadcast_to(out_x, (h, w)), np.broadcast_to(out_y, (h, w))
            reg[out_x] = 1
            reg[out_y & ~out_x] = 0
            object.__setattr__(self, "_regions", reg)
        return self._regions


# Diagnostics (e2e self-test only): per candidate at its best start, histograms of |observed - predicted|
# over compared pixels, by region (top/bottom strips, side strips) x (fully visible, partly covered: B >
# EDGE_B_LO), so noise models and region
# weights can be compared offline. Off in production.
DIAG = False
HIST_EDGES = np.array([0.5, 1.5, 2.5, 4.5, 8.5, 16.5, 32.5, 64.5])     # 9 bins: 0, 1, 2, 3-4, ..., >64


def residual_hist(scene: "Scene", hid, start: float) -> list[list[int]]:
    r = np.abs(scene.obs - predict(scene, hid, start))
    reg = scene.regions()
    part = scene.B > EDGE_B_LO
    out = []
    for p in (False, True):              # [rows visible, sides visible, rows partial, sides partial]
        for k in (0, 1):
            m = scene.mask & (reg == k) & (part == p)
            out.append(np.bincount(np.searchsorted(HIST_EDGES, r[m]), minlength=9).astype(int).tolist())
    return out


def make_scene(gray: np.ndarray, bar: dict, ctx: LineContext, geom: dict | None = None) -> Scene:
    if geom is None:
        geom = fit_bar(gray, int(bar["x"]), int(bar["y"]), int(bar["w"]), int(bar["h"]), int(bar.get("n_parts") or 1))
    H, W = gray.shape
    size = ctx.spec.size_px
    base = ctx.baseline
    wx0 = max(0, int(math.floor(geom["x0"])) - WIN_X)
    wx1 = min(W, int(math.ceil(geom["x1"])) + WIN_X)
    # rows that can hold this line's glyph ink, not the lines above/below (13/16 em up, 5/16 down)
    wy0 = max(0, base - int(math.ceil(0.8125 * size)))
    wy1 = min(H, base + int(math.ceil(0.3125 * size)) + 1)
    w, h = wx1 - wx0, wy1 - wy0
    obs = gray[wy0:wy1, wx0:wx1].astype(np.float64)
    B = bar_coverage(geom, wx0, wy0, w, h)
    static = np.zeros((h, w), np.float64)
    for run in ctx.runs:
        text, x = run[0], run[1]
        render_run(run[2] if len(run) > 2 else ctx.spec, text, x, base, static, wx0, wy0)
    mask = B < CORE_B
    if static.any():
        import cv2
        ink = cv2.dilate((static > 5).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        mask &= ~ink
    for (a0, b0, a1, b1) in ctx.exclude_boxes:
        ia0, ib0 = int(math.floor(a0)) - wx0, int(math.floor(b0)) - wy0
        ia1, ib1 = int(math.ceil(a1)) - wx0, int(math.ceil(b1)) - wy0
        mask[max(0, ib0):max(0, ib1), max(0, ia0):max(0, ia1)] = False
    return Scene(obs, B, static, mask, wx0, wy0, float(geom.get("bg") or 255.0), float(geom.get("black") or 0.0),
                 ctx, geom)


def anchors(ctx: LineContext, hid: Hidden, geom: dict) -> list[float]:
    """Start-pen hypotheses for the hidden text."""
    return [a for a, _ in anchors_sd(ctx, hid, geom, ctx.sigma)]


def anchors_sd(ctx: LineContext, hid: Hidden, geom: dict, sigma: float) -> list[tuple[float, float]]:
    """(start pen, sd) per anchor: each side's own uncertainty when known (a left pen fitted
    exactly pins the start even when the right end is only inferred from the bar edge), else sigma."""
    out = []
    if ctx.left_pen is not None:
        out.append((ctx.left_pen + hid.lead, ctx.sigma_left if ctx.sigma_left is not None else sigma))
    if ctx.right_pen is not None:
        out.append((ctx.right_pen - hid.width, ctx.sigma_right if ctx.sigma_right is not None else sigma))
    if not out:  # no anchor at all: the bar's left edge
        out.append((geom["x0"], sigma))
    return [(a, max(sd, START_SD_FLOOR)) for a, sd in out]


def predict(scene: Scene, hid: Hidden, start: float) -> np.ndarray:
    ink = scene.static.copy()
    q = scene.ctx.spec.subpixel
    _place(scene.ctx.spec, hid.gids, _qpens(start + hid.rel, q), scene.ctx.baseline, ink, scene.wx0, scene.wy0)
    text_gray = scene.bg * (1.0 - ink / 255.0)
    return np.rint(text_gray * (1.0 - scene.B) + scene.black * scene.B)


def loglik_curve(scene: Scene, hid: Hidden, noise: NoiseModel, sigma: float | None = None):
    """(starts, log p(obs | text, start), log prior(start)) on the start-pen grid.

    The prior is an equal mixture of Gaussians around the anchors (sd = max(sigma, START_SD_FLOOR)); renders
    are shared between starts whose quantised glyph pens coincide."""
    sd = max(sigma if sigma is not None else scene.ctx.sigma, START_SD_FLOOR)
    asd = anchors_sd(scene.ctx, hid, scene.geom, sd)
    rr = [min(max(3 * s, START_MIN_RANGE), 3.0) for _, s in asd]
    lo = math.floor(min(a - r for (a, _), r in zip(asd, rr)) / STEP) * STEP
    hi = math.ceil(max(a + r for (a, _), r in zip(asd, rr)) / STEP) * STEP
    starts = np.arange(lo, hi + STEP / 2, STEP)
    # equal-weight mixture of normalised Gaussians around the anchors
    lp = np.logaddexp.reduce([-0.5 * ((starts - a) / s) ** 2 - math.log(s) for a, s in asd], axis=0)
    lp -= np.logaddexp.reduce(lp)
    q = scene.ctx.spec.subpixel
    m = scene.mask
    obs = scene.obs[m]
    partial = scene.B[m] > EDGE_B_LO
    ll = np.empty(len(starts))
    seen: dict = {}
    for i, s in enumerate(starts):
        key = tuple(_qpens(s + hid.rel, q).tolist())
        v = seen.get(key)
        if v is None:
            pred = predict(scene, hid, s)
            v = seen[key] = float(noise.logpdf(obs - pred[m], partial).sum())
        ll[i] = v
    return starts, ll, lp


def score_text(scene: Scene, text: str, noise: NoiseModel = DEFAULT_NOISE, sigma: float | None = None) -> dict:
    hid = hidden_layout(scene.ctx.spec, text, scene.ctx.left_char, scene.ctx.right_char)
    starts, ll, lp = loglik_curve(scene, hid, noise, sigma)
    post = ll + lp
    j = int(np.argmax(post))
    an = anchors(scene.ctx, hid, scene.geom)
    out = {"loglik": float(np.logaddexp.reduce(post)), "best_start": float(starts[j]),
           "best_offset_px": float(starts[j] - an[0]), "max_loglik": float(ll[j]), "width": hid.width}
    if DIAG:
        out["hist"] = residual_hist(scene, hid, float(starts[j]))
    return out


# --------------------------------------------------------------------------- baseline
def random_strings(cands: list[str], target_w: float, spec: FontSpec, prefix: str, suffix: str,
                   n: int, seed: int = 0, tol: float = 0.35, right_char: str | None = None) -> list[str]:
    """Random strings whose prefix+s+suffix advance is within tol of target_w.

    Letters are drawn from the candidates' letter frequencies; each string copies the
    capitalisation/space/punctuation skeleton of a random candidate where possible."""
    rng = random.Random(int(seed))
    pool = "".join(c for c in "".join(cands) if c.isalpha()) or string.ascii_lowercase
    lowers = [c.lower() for c in pool]
    out, tries = [], 0
    from bench.widths import span_width
    while len(out) < n and tries < 60 * n:
        tries += 1
        tmpl = rng.choice(cands) if cands else "x" * 8
        s = []
        for ch in tmpl:
            if ch.isalpha():
                c = rng.choice(lowers)
                s.append(c.upper() if ch.isupper() else c)
            else:
                s.append(ch)
        s = "".join(s)
        # adjust length to the target width: drop or append letters at the end
        for _ in range(40):
            w = span_width(prefix + s + suffix, right_char, spec)
            if abs(w - target_w) <= tol:
                break
            if w > target_w and len(s) > 1:
                s = s[:-1]
            elif w < target_w:
                s += rng.choice(lowers)
            else:
                break
        if abs(span_width(prefix + s + suffix, right_char, spec) - target_w) <= tol:
            out.append(s)
    return out


def _logmeanexp(v) -> float:
    v = np.asarray(v, np.float64)
    return float(np.logaddexp.reduce(v) - math.log(len(v))) if len(v) else float("nan")


def score_scene(scene: Scene, candidates: list[str], prefix: str = "", suffix: str = "",
                noise: NoiseModel = DEFAULT_NOISE, n_baseline: int = 24, gap_px: float | None = None,
                seed: int = 0, sigma: float | None = None) -> dict:
    """Score candidates in a prepared scene. Returns {"candidates": [...], "baseline": {...}}."""
    tau = noise.temperature
    res = []
    for c in candidates:
        r = score_text(scene, prefix + c + suffix, noise, sigma)
        res.append({"text": c, **r})
    base = {"n": 0, "loglik": None}
    if n_baseline:
        if gap_px is None:
            ws = [r["width"] for r in res]
            gap_px = float(np.median(ws)) if ws else scene.geom["x1"] - scene.geom["x0"]
        rs = random_strings(candidates, gap_px, scene.ctx.spec, prefix, suffix, n_baseline, seed,
                            right_char=scene.ctx.right_char)
        if len(rs) < n_baseline // 2 and res:
            # fixed-pitch fonts (or a gap far from any reachable width): match the candidates' own
            # median width, a little looser, so there is a baseline at all
            wmed = float(np.median([r["width"] for r in res]))
            rs += random_strings(candidates, wmed, scene.ctx.spec, prefix, suffix, n_baseline - len(rs),
                                 seed + 1, tol=0.6, right_char=scene.ctx.right_char)
        bres = [score_text(scene, prefix + s + suffix, noise, sigma) for s in rs]
        bl = [b["loglik"] for b in bres]
        if bl:
            base = {"n": len(bl), "loglik": _logmeanexp(bl), "sd": float(np.std(bl)), "lls": bl, "strings": rs}
            if DIAG:
                base["hists"] = [b["hist"] for b in bres]
    for r in res:
        raw = r["loglik"] - base["loglik"] if base["loglik"] is not None else None
        r["loglik_ratio_raw"] = raw
        r["loglik_ratio"] = None if raw is None else tau * raw
    return {"candidates": res, "baseline": base, "n_px": scene.n_px}


def score_candidates(page_gray: np.ndarray, bar: dict, est: dict, candidates: list[str], ctx: LineContext,
                     prefix: str = "", suffix: str = "", geom: dict | None = None,
                     noise: NoiseModel = DEFAULT_NOISE, n_baseline: int = 24, seed: int = 0) -> list[dict]:
    """Pixel evidence for each candidate.

    page_gray: uint8 page image; bar: ingest bar row (x, y, w, h[, n_parts]); est: gap.measure.estimate
    output (width_px and sigma_px are used); ctx: the line (context_from_page builds it from a page);
    prefix/suffix: blanks inside the gap (as used for the width fit).

    Returns, per candidate (input order): {text, loglik_ratio (tempered nats vs random same-width
    strings; > 0 = pixels favour the candidate), loglik_ratio_raw, best_offset_px (start pen vs the
    left anchor), best_start, loglik, max_loglik, width, n_px (pixels compared)}.
    """
    scene = best_scene(page_gray, bar, ctx, candidates, prefix, suffix, geom, noise,
                       est.get("sigma_px") if est else None)
    out = score_scene(scene, candidates, prefix, suffix, noise, n_baseline,
                      gap_px=est.get("width_px") if est else None, seed=seed,
                      sigma=est.get("sigma_px") if est else None)
    for r in out["candidates"]:
        r["n_px"] = out["n_px"]
        r["baseline_n"] = out["baseline"]["n"]
        if DIAG:
            r["baseline_hists"] = out["baseline"].get("hists")
    return out["candidates"]


def best_scene(page_gray, bar, ctx: LineContext, candidates, prefix="", suffix="", geom=None,
               noise: NoiseModel = DEFAULT_NOISE, sigma=None, n_probe: int = 8) -> Scene:
    """make_scene; when the baseline is only guessed (ctx.baseline_source == "bar"), try the rows
    around it and keep the one under which the first n_probe candidates explain the pixels best
    (candidate-independent choice: their log mean likelihood)."""
    if ctx.baseline_source != "bar" or not candidates:
        return make_scene(page_gray, bar, ctx, geom)
    best = None
    for b in (ctx.baseline - 1, ctx.baseline, ctx.baseline + 1):
        sc = make_scene(page_gray, bar, replace(ctx, baseline=b), geom)
        geom = sc.geom
        v = _logmeanexp([score_text(sc, prefix + c + suffix, noise, sigma)["loglik"] for c in candidates[:n_probe]])
        if best is None or v > best[0]:
            best = (v, sc)
    return best[1]


# --------------------------------------------------------------------------- context from a page
def context_from_page(page, bar: dict, est: dict | None = None, font: str | None = None) -> LineContext | None:
    """LineContext for a bar on an ingest PageData / DBPage, from the gap estimator's line fits.

    Calls gap.measure.estimate (cached per page) if est is None, then reads the fitted runs of the
    bar's line from the estimator's page cache (no refit). font: the hidden text's face (default: the
    estimator's, with a bold header label's regular pair)."""
    from gap import measure as GM
    from gap.model import run_entries
    from render.autofit import spec_for

    if est is None:
        est = GM.estimate(page, bar)
    if not est:
        return None
    st = GM._cache.get(id(page))
    if st is None:
        return None
    x, y, w, h = int(bar["x"]), int(bar["y"]), int(bar["w"]), int(bar["h"])
    lids = GM._lines_for_bar(st, bar)
    runs = run_entries(st.runs_for(lids)) if lids else []
    fixed_font = font is not None
    font, size = (font or est.get("font")), est.get("size_px")
    if not font:
        # nothing fitted on the bar's line (whole hidden line): the page's dominant regular face
        specs = sorted(((n, k) for k, n in (st.ensure_fitter().page_specs or {}).items()
                        if not k[0].endswith("_bold")), reverse=True)
        if not specs:
            return None
        font, size = specs[0][1]
    size = float(size)
    geom_x0, geom_x1 = x, x + w
    on = [r for r in runs if abs(float(r["size_px"]) - size) < 1e-3 and y - 4 <= r["baseline"] <= y + h + 6]
    # neighbours as gap.model takes them: within 3 em of the bar
    left = [r for r in on if r["pen_end"] <= geom_x0 + 1.5 and geom_x0 - r["pen_end"] < 3 * size]
    right = [r for r in on if r["pen_start"] >= geom_x1 - 1.5 and r["pen_start"] - geom_x1 < 3 * size]
    lr = max(left, key=lambda r: r["pen_end"]) if left else None
    rr = min(right, key=lambda r: r["pen_start"]) if right else None
    ref = lr or rr or (on[0] if on else None)
    if lr is not None and rr is not None and int(lr["baseline"]) != int(rr["baseline"]):
        # disagreeing neighbours: trust the better fit, then the nearer one
        from gap.model import QUALITY_PENALTY as _QP
        ref = min((lr, rr), key=lambda r: (_QP.get(r.get("quality"), 9.0),
                                            geom_x0 - r["pen_end"] if r is lr else r["pen_start"] - geom_x1))
    if ref is not None:
        base, base_src = int(ref["baseline"]), "run"
    else:
        # nothing visible on the line (e.g. a whole hidden signature line): guess the baseline from the
        # bar's bottom edge; score_candidates then picks among nearby rows by the pixel evidence
        geom = fit_bar(page.gray, x, y, w, h, int(bar.get("n_parts") or 1))
        base, base_src = int(round(geom["y1"] - 0.2115 * size)), "bar"
    # header lines: the estimator may take its font from a bold label ("To:"); values are set in the
    # regular face of the same family
    if not fixed_font and lr is not None and lr["text"].rstrip().endswith(":") and is_bold(font):
        if rr is not None and not is_bold(rr["font"]):
            font = rr["font"]
        else:
            font = regular_of(font) or font
    spec = spec_for(font, size)
    vis = []
    for r in (lr, rr):
        if r is not None and int(r["baseline"]) == base:
            vis.append((r["text"], float(r["x"]), spec_for(r["font"], float(r["size_px"]))))
    # exclusions: words on other lines, other bars
    ex = []
    used = set(lids)
    for lid, ws in st.by_line.items():
        if lid in used:
            continue
        for wd in ws:
            ex.append((wd.x0, wd.y0, wd.x1, wd.y1))
    for b in (st.page.bars or []):
        if abs(b["x"] - x) <= 1 and abs(b["y"] - y) <= 1:
            continue
        ex.append((b["x"] - 2, b["y"] - 2, b["x"] + b["w"] + 2, b["y"] + b["h"] + 2))
    L = est.get("left_px")
    R = est.get("right_px")
    left_char = (lr["last_char"] if lr is not None and L is not None and abs(lr["pen_end"] - L) < 1e-6 else None)
    right_char = (rr["first_char"] if rr is not None and R is not None else None)
    order = ["exact", "good", "fair", "poor"]
    qs = [r.get("quality") for r in (lr, rr) if r is not None and r.get("quality") in order]
    quality = max(qs, key=order.index) if qs else None
    # per-side anchor sd, as gap.model/gap.measure derive it (half the run's feasible origin interval
    # plus a quality penalty, halved), when the pen really comes from that run
    from gap.model import QUALITY_PENALTY as QP
    absorbed = est.get("absorbed") or {}

    def side_sd(r, pen, key, side):
        if r is None or pen is None or r.get("quality") not in QP or r.get("iv") is None:
            return None
        if abs(r[key] - pen) > 1e-6 and side not in absorbed:
            return None
        return (float(r["iv"]) / 2 + QP[r["quality"]]) / 2
    ctx = LineContext(spec=spec, baseline=base, left_pen=L, right_pen=R, left_char=left_char,
                      right_char=right_char, runs=vis, exclude_boxes=ex,
                      sigma=float(est.get("sigma_px") or 0.5), baseline_source=base_src, quality=quality,
                      sigma_left=side_sd(lr, L, "pen_end", "left"), sigma_right=side_sd(rr, R, "pen_start", "right"))
    if EDGE_RECOVER:
        ctx = with_edge_glyphs(ctx, page.gray, fit_bar(page.gray, x, y, w, h, int(bar.get("n_parts") or 1)))
    return ctx


# --------------------------------------------------------------------------- edge glyph recovery
# Punctuation touching a bar is often lost by the text layer (the word box merges with the bar), so the
# scene has unexplained ink next to the bar: equal cost for every candidate, and the wrong neighbour
# character for kerning. Recover it: try each glyph below at each pen OUTSIDE the gap (pens of a visible
# character cannot lie inside [L, R]; ink inside the gap may be hidden text and stays evidence), keep the
# best one if it explains most of the ink. Set EDGE_RECOVER = False to switch it off.
EDGE_RECOVER = True
EDGE_GLYPHS = {"right": ">)].,;:'\"!?", "left": "<([\"'"}
EDGE_MIN_DARK = 3        # unexplained dark pixels next to the bar needed before trying
EDGE_FIT_MAX = 0.35      # accept when the residual SSE <= this fraction of the SSE with nothing there
EDGE_MIN_INSIDE = 0.6    # share of the glyph's ink that must fall in the bar-free region
EDGE_SLACK = 0.75        # px a glyph's pen may reach into the gap (anchor rounding)
EDGE_ADJ = 1.5           # px: a glyph this close to the gap pen becomes the kerning neighbour
EDGE_STEP = 0.25         # px pen scan grid


def recover_edge_glyphs(gray: np.ndarray, geom: dict, spec: FontSpec, base: int, left_pen: float | None,
                        right_pen: float | None, runs=(), exclude=()) -> list[tuple[str, str, float, float]]:
    """[(side, char, pen, residual ratio)] glyphs found in the bar-free strip (0.9 em) on each side of the
    bar, at most one per side. geom: fit_bar output; runs: the visible runs already modelled
    [(text, origin[, spec])]; exclude: page boxes to ignore (other lines, other bars)."""
    H, W = gray.shape
    size = float(spec.size_px)
    wy0 = max(0, base - int(math.ceil(0.8125 * size)))
    wy1 = min(H, base + int(math.ceil(0.3125 * size)) + 1)
    bg = float(geom.get("bg") or 255.0)
    black = float(geom.get("black") or 0.0)
    if bg - black < 40 or wy1 <= wy0:
        return []
    span = int(math.ceil(0.9 * size))
    pad = int(math.ceil(size))
    q = spec.subpixel or 4
    out = []
    for side in ("left", "right"):
        lim = left_pen if side == "left" else right_pen
        if lim is None:          # no fitted pen: visible text cannot lie under the bar either
            lim = float(geom["x0"]) if side == "left" else float(geom["x1"])
        if side == "right":
            a0 = int(math.ceil(geom["x1"]))
            a1 = min(W, a0 + span)
        else:
            a1 = int(math.floor(geom["x0"]))
            a0 = max(0, a1 - span)
        if a1 - a0 < 2:
            continue
        c0, c1 = max(0, a0 - pad), min(W, a1 + pad)        # canvas wider than the region (ink share)
        h, w = wy1 - wy0, c1 - c0
        rs = slice(a0 - c0, a1 - c0)
        static = np.zeros((h, w), np.float64)
        for run in runs:
            render_run(run[2] if len(run) > 2 else spec, run[0], run[1], base, static, c0, wy0)
        obs = gray[wy0:wy1, a0:a1].astype(np.float64)
        valid = np.ones_like(obs, bool)
        for (x0, y0, x1, y1) in exclude:
            ia0, ib0 = int(math.floor(x0)) - a0, int(math.floor(y0)) - wy0
            ia1, ib1 = int(math.ceil(x1)) - a0, int(math.ceil(y1)) - wy0
            valid[max(0, ib0):max(0, ib1), max(0, ia0):max(0, ia1)] = False

        def gray_of(ink):
            return bg - (bg - black) * ink[:, rs] / 255.0
        pred0 = gray_of(static)
        dark_t = bg - 0.5 * (bg - black)
        dark = valid & (obs < dark_t) & (pred0 > dark_t)
        if int(dark.sum()) < EDGE_MIN_DARK:
            continue
        e0 = float((((obs - pred0) ** 2) * valid).sum())
        best = None
        for ch in EDGE_GLYPHS[side]:
            gids, adv, _ = _layout(ch, spec)
            rel = np.concatenate([[0.0], np.cumsum(adv)])
            tot = float(rel[-1])
            if side == "right":
                p_lo, p_hi = lim - EDGE_SLACK, float(a1)
            else:
                p_lo, p_hi = float(a0) - tot, lim + EDGE_SLACK - tot
            for p in np.arange(p_lo, p_hi + 1e-9, max(1.0 / q, EDGE_STEP)):
                alone = np.zeros((h, w), np.float64)
                _place(spec, gids, _qpens(p + rel[:-1], q), base, alone, c0, wy0)
                tot_ink = float(alone.sum())
                if tot_ink <= 0 or float(alone[:, rs].sum()) < EDGE_MIN_INSIDE * tot_ink:
                    continue
                ink = 255.0 - (255.0 - static) * (255.0 - alone) / 255.0
                e = float((((obs - gray_of(ink)) ** 2) * valid).sum())
                if best is None or e < best[0]:
                    best = (e, ch, float(p), ink)
        if best is None or best[0] > EDGE_FIT_MAX * e0:
            continue
        left_over = valid & (obs < dark_t) & (gray_of(best[3]) > bg - 0.25 * (bg - black))
        if int(left_over.sum()) > 1:
            continue
        out.append((side, best[1], round(best[2], 4), round(best[0] / e0, 4)))
    return out


def with_edge_glyphs(ctx: LineContext, gray: np.ndarray, geom: dict) -> LineContext:
    """ctx with recovered edge glyphs added as visible runs (static layer, masked out of the score) and,
    when one sits right at the gap pen, as the kerning neighbour."""
    found = recover_edge_glyphs(gray, geom, ctx.spec, ctx.baseline, ctx.left_pen, ctx.right_pen,
                                ctx.runs, ctx.exclude_boxes)
    if not found:
        return ctx
    runs, lc, rc = list(ctx.runs), ctx.left_char, ctx.right_char
    for side, ch, pen, _ in found:
        runs.append((ch, pen, ctx.spec))
        if side == "right" and ctx.right_pen is not None and pen - ctx.right_pen <= EDGE_ADJ:
            rc = ch
        if side == "left" and ctx.left_pen is not None:
            end = pen + float(np.sum(_layout(ch, ctx.spec)[1]))
            if ctx.left_pen - end <= EDGE_ADJ:
                lc = ch
    return replace(ctx, runs=runs, left_char=lc, right_char=rc, edge_glyphs=[f[:3] for f in found])


METHOD = "pixels-v3"


def is_bold(font: str | None) -> bool:
    return bool(font) and "bold" in font


def regular_of(font: str | None) -> str | None:
    """Regular face paired with a bold one (render.autofit.BOLD_PAIR), None if there is none."""
    from render.autofit import BOLD_PAIR
    r = BOLD_PAIR.get(font or "")
    return r if (r and not is_bold(r)) else None


def rerank(page, bar: dict, est: dict, cands: list[str], width_err, prefix: str = "", suffix: str = "",
           n: int = 60, noise: NoiseModel = DEFAULT_NOISE, font: str | None = None) -> dict:
    """One call for a pipeline: pixel evidence for the n best width-fitting candidates of one bar.

    page: the ingest PageData / DBPage object that gap.measure.estimate(page, bar) was called with
    (its line fits are reused); cands/width_err: candidates and their gap width - measured gap (px),
    any order (they are scored in |width_err| order, the first n); font: the hidden text's face
    (default: see context_from_page). Returns {"status", "n_px", "quality", "baseline_source",
    "method", "font", "candidates": [{text, width_err, loglik_ratio, loglik, best_offset_px, score,
    posterior}] best first}. status "no_context" = nothing scored.
    """
    err = np.asarray(width_err, np.float64)
    order = np.argsort(np.abs(err), kind="stable")[:n]
    ctx = context_from_page(page, bar, est, font)
    if ctx is None or not len(order):
        return {"status": "no_context", "method": METHOD, "candidates": []}
    top = [cands[i] for i in order]
    res = score_candidates(page.gray, bar, est, top, ctx, prefix, suffix, noise=noise)
    llr = [r["loglik_ratio"] for r in res]
    comb = combine(err[order], float(est.get("sigma_px") or 0.5), llr)
    post = posterior(comb)
    out = [{"text": t, "width_err": round(float(e), 4), "loglik_ratio": None if v is None else round(float(v), 3),
            "loglik": round(float(r["loglik"]), 3),
            "best_offset_px": round(float(r["best_offset_px"]), 4), "score": round(float(s), 3),
            "posterior": round(float(p), 5)}
           for t, e, v, r, s, p in zip(top, err[order], llr, res, comb, post)]
    if DIAG:
        for o, r in zip(out, res):
            o["hist"] = r.get("hist")
    out.sort(key=lambda d: -d["score"])
    from render.autofit import FONT_NAME
    return {"status": "ok", "method": METHOD, "n_px": res[0]["n_px"] if res else 0, "quality": ctx.quality,
            **({"baseline_hists": res[0].get("baseline_hists")} if DIAG and res else {}),
            "font": FONT_NAME.get(ctx.spec.path),
            "baseline_source": ctx.baseline_source, "candidates": out}
