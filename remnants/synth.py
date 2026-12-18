"""Synthetic validation: render text, paint a bar over a target word, measure the detector.

Each case is a 3-line paragraph of random pseudo-words in one of the bundled fonts at
13-20 px. A target token on the middle line is covered by an anti-aliased black bar
(fractional edges) built in one of three ways:

* slack  : the target's ink bbox grown by 0-2 px per edge (+ a fractional offset).
           Ideally nothing leaks; any leak is real partial-pixel ink.
* short  : a bar of the line's x-height body only, +-1 px (ascenders/descenders leak).
* tight  : the ink bbox shrunk by 1-3 px on random edges (overhang on those edges).

Ground truth comes from rendering the target alone: a pixel is remnant ink when the
target under the bar darkens it by >= GT_T gray levels relative to the bar alone, it
is outside the bar core, and its component touches the bar (same edge-assignment rule
as the detector). Visible neighbour words get OCR-like boxes (pen box x font height).
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ingest.bars import detect_bars
from .detect import EDGES, GLYPH_KINDS, THR, analyse_bar, line_metrics

FONT_DIR = Path(__file__).resolve().parents[1] / "fonts" / "fonts"
FONTS = ["arial.ttf", "times.ttf", "calibri.ttf", "verdana.ttf", "GARA.TTF"]
GT_T = 20.0
ASC = set("bdfhklt")
DESC = set("gjpqy")
LOWER = "abcdefghijklmnopqrstuvwxyz"
UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS = "0123456789"


def _token(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.45:  # Capitalised pseudo-word
        return rng.choice(UPPER) + "".join(rng.choice(LOWER) for _ in range(rng.randint(2, 8)))
    if r < 0.75:
        return "".join(rng.choice(LOWER) for _ in range(rng.randint(2, 9)))
    if r < 0.9:  # digit group
        return "".join(rng.choice(DIGITS) for _ in range(rng.randint(3, 4)))
    return "".join(rng.choice(LOWER) for _ in range(rng.randint(2, 5))) + "." + \
        "".join(rng.choice(LOWER) for _ in range(rng.randint(2, 5)))


def _rect_cov(shape, x0, y0, x1, y1) -> np.ndarray:
    """Exact area coverage of the rectangle [x0,x1)x[y0,y1) on the pixel grid."""
    H, W = shape
    xs = np.arange(W)
    ys = np.arange(H)
    cx = np.clip(np.minimum(xs + 1, x1) - np.maximum(xs, x0), 0, 1)
    cy = np.clip(np.minimum(ys + 1, y1) - np.maximum(ys, y0), 0, 1)
    return np.outer(cy, cx).astype(np.float32)


class Case:
    def __init__(self, rng: random.Random, mode: str):
        self.mode = mode
        self.font_name = rng.choice(FONTS)
        self.size = rng.choice([13, 14, 15, 16, 17, 20])
        font = ImageFont.truetype(str(FONT_DIR / self.font_name), self.size)
        asc, desc = font.getmetrics()
        lh = int(round(1.25 * (asc + desc)))
        W, H = 560, 40 + 3 * lh
        self.shape = (H, W)
        text_cov = np.zeros((H, W), np.float32)
        tgt_cov = np.zeros((H, W), np.float32)
        self.char_lab = np.full((H, W), -1, np.int16)  # target char index (for kind GT)
        best = np.zeros((H, W), np.float32)
        self.word_boxes = []
        self.line_box = None
        n_tgt = rng.choice([1, 1, 2])
        self.tchars = []
        pad = self.size * 2

        def glyph(ch, px, base):
            """Coverage of one glyph at fractional pen px, pasted into a page-size array."""
            ix = int(np.floor(px))
            im = Image.new("L", (pad * 2, H), 0)
            ImageDraw.Draw(im).text((pad // 2 + px - ix, base), ch, fill=255, font=font, anchor="ls")
            c = np.zeros((H, W), np.float32)
            a0 = ix - pad // 2
            src = np.asarray(im, np.float32) / 255.0
            s0, s1 = max(0, -a0), min(pad * 2, W - a0)
            c[:, a0 + s0:a0 + s1] = src[:, s0:s1]
            return c

        for li in range(3):
            base = 20 + asc + li * lh
            x = 10.0 + rng.random() * 3
            toks = [_token(rng) for _ in range(9)]
            ti = rng.randint(1, 2) if li == 1 else -1
            lx0 = None
            for k, tok in enumerate(toks):
                wlen = font.getlength(tok)
                if x + wlen > W - 10:
                    break
                is_t = li == 1 and ti <= k < ti + n_tgt
                for ci, ch in enumerate(tok):
                    c = glyph(ch, x + font.getlength(tok[:ci]), base)
                    text_cov = np.clip(text_cov + c, 0, 1)
                    if is_t:
                        tgt_cov = np.clip(tgt_cov + c, 0, 1)
                        upd = (c > best) & (c > 0)
                        self.char_lab[upd] = len(self.tchars)
                        best = np.maximum(best, c)
                        self.tchars.append(ch)
                if not is_t:
                    self.word_boxes.append((x - 0.5, base - asc, x + wlen + 0.5, base + desc))
                if li == 1:
                    lx0 = x if lx0 is None else lx0
                    self.line_box = (lx0, base - asc, x + wlen, base + desc)
                x += wlen + font.getlength(" ")
        # target ink bbox
        ys, xs = np.nonzero(tgt_cov > 0.02)
        tx0, tx1, ty0, ty1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        fr = lambda: rng.random()  # noqa: E731
        if mode in ("slack", "stepped"):
            s = [rng.randint(0, 2) for _ in range(4)]
            bx0, by0 = tx0 - s[0] - fr(), ty0 - s[1] - fr()
            bx1, by1 = tx1 + s[2] + fr(), ty1 + s[3] + fr()
        elif mode == "short":
            # x-height body of the line from a reference glyph
            xb = font.getbbox("x", anchor="ls")
            base = 20 + asc + lh
            by0 = base + xb[1] + rng.uniform(-1.5, 1.0)
            by1 = base + rng.uniform(-0.5, 1.5)
            bx0, bx1 = tx0 - rng.uniform(0, 2), tx1 + rng.uniform(0, 2)
        else:  # tight
            sh = [rng.choice([0, 0, 1, 2, 3]) for _ in range(4)]
            while ty1 - ty0 - sh[1] - sh[3] < 10 and (sh[1] or sh[3]):  # keep a bar >= 9 px
                sh[1], sh[3] = max(0, sh[1] - 1), max(0, sh[3] - 1)
            bx0, by0 = tx0 + sh[0] + fr() * 0.8, ty0 + sh[1] + fr() * 0.8
            bx1, by1 = tx1 - sh[2] - fr() * 0.8, ty1 - sh[3] - fr() * 0.8
        self.bar_f = (bx0, by0, bx1, by1)
        bar = _rect_cov(self.shape, bx0, by0, bx1, by1)
        if mode == "stepped":
            # union of two rectangles (as when a bar is drawn in pieces): the second covers
            # the right part with its own sub-pixel top/bottom/right edges
            sx = bx0 + (bx1 - bx0) * rng.uniform(0.25, 0.75)
            b2 = _rect_cov(self.shape, sx, by0 - rng.uniform(0, 1.8), bx1 + rng.uniform(0, 1.2),
                           by1 + rng.uniform(0, 1.8))
            bar = 1 - (1 - bar) * (1 - b2)
        paper = 255.0 * (1 - text_cov)
        self.gray = np.clip(np.round(paper * (1 - bar)), 0, 255).astype(np.uint8)
        self.bar_only = np.clip(np.round(255.0 * (1 - bar)), 0, 255).astype(np.uint8)
        self.tgt_only = np.clip(np.round(255.0 * (1 - tgt_cov) * (1 - bar)), 0, 255).astype(np.uint8)
        self.bar_cov = bar


def ground_truth(case: Case) -> dict:
    """{edge: set of (y, x)} remnant pixels of the target that touch the core."""
    # the true bar core: pixels the bar alone makes darker than the dark threshold
    core = case.bar_only < 40
    ys_, xs_ = np.nonzero(core)
    x0, y0, x1, y1 = xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1
    vis = (case.bar_only.astype(np.float32) - case.tgt_only) >= GT_T
    vis &= ~core
    weak = ((case.bar_only.astype(np.float32) - case.tgt_only) >= GT_T / 2) & ~core
    ring = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~core
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    out = {e: set() for e in EDGES}
    kinds = {e: Counter() for e in EDGES}
    detached = 0
    for j in range(1, n):
        comp = lab == j
        if not (comp & vis).any():
            continue
        if not (comp & ring).any():
            detached += int((comp & vis).sum())
            continue
        ry, rx = np.nonzero(comp & ring)
        hor = (rx >= x0) & (rx < x1)
        ver = (ry >= y0) & (ry < y1)
        c = {"top": int((hor & (ry < y0)).sum()), "bottom": int((hor & (ry >= y1)).sum()),
             "left": int((ver & (rx < x0)).sum()), "right": int((ver & (rx >= x1)).sum())}
        if max(c.values()) == 0:
            cy, cx = np.nonzero(comp)
            ov = max(y0 - cy.min(), cy.max() - (y1 - 1))
            oh = max(x0 - cx.min(), cx.max() - (x1 - 1))
            e = ("top" if cy.min() < y0 else "bottom") if ov >= oh else ("left" if cx.min() < x0 else "right")
        else:
            e = max(c, key=c.get)
        ys, xs = np.nonzero(comp & vis)
        out[e] |= set(zip(ys.tolist(), xs.tolist()))
        labs = case.char_lab[comp & vis]
        labs = labs[labs >= 0]
        if labs.size:
            ch = case.tchars[int(np.bincount(labs).argmax())]
            kinds[e][_char_class(ch)] += 1
    return {"px": out, "kinds": kinds, "detached_px": detached}


def _char_class(ch: str) -> str:
    if ch.isdigit():
        return "digit"
    if ch.isupper():
        return "cap"
    if ch in ASC:
        return "asc"
    if ch in DESC:
        return "desc"
    if ch.islower():
        return "xh"
    return "punct"


def run_case(case: Case, thr: float):
    bars = detect_bars(case.gray)
    bx0, by0, bx1, by1 = case.bar_f
    cxm, cym = (bx0 + bx1) / 2, (by0 + by1) / 2
    hit = [b for b in bars if b.x <= cxm <= b.x + b.w and b.y <= cym <= b.y + b.h]
    if hit:
        b = hit[0]
        hint, missed = (b.x, b.y, b.w, b.h), False
    else:  # ingest rejected the bar (attached glyph ink lowers its fill): use the true bbox
        ix0, iy0 = int(np.floor(bx0)) - 1, int(np.floor(by0)) - 1
        hint, missed = (ix0, iy0, int(np.ceil(bx1)) + 1 - ix0, int(np.ceil(by1)) + 1 - iy0), True
    x, y, w, h = hint
    m = line_metrics(case.gray, case.line_box, [(x, y, x + w, y + h)])
    res = analyse_bar(case.gray, hint, bg=255.0, explain_boxes=case.word_boxes,
                      metrics=m, thr=thr)
    return res, missed


def _det_px(res, case: Case) -> dict:
    """Re-derive detected pixel sets per edge (for pixel-level scoring)."""
    out = {e: set() for e in EDGES}
    if res.status != "ok":
        return out
    x0, y0, x1, y1 = res.rect
    for r in res.remnants:
        if r.kind not in GLYPH_KINDS:
            continue
        a0, a1, _, d = r.extent
        if r.edge == "top":
            box = (y0 - d, y0, x0 + a0, x0 + a1)
        elif r.edge == "bottom":
            box = (y1, y1 + d, x0 + a0, x0 + a1)
        elif r.edge == "left":
            box = (y0 + a0, y0 + a1, x0 - d, x0)
        else:
            box = (y0 + a0, y0 + a1, x1, x1 + d)
        exc = (case.bar_only[box[0]:box[1], box[2]:box[3]].astype(np.float32)
               - case.gray[box[0]:box[1], box[2]:box[3]]) >= res.thr / 2
        ys, xs = np.nonzero(exc)
        out[r.edge] |= set(zip((ys + box[0]).tolist(), (xs + box[2]).tolist()))
    return out


def debug_png(case: Case, res, gt, path: Path, scale: int = 5) -> None:
    """Native-pixel crop, nearest-neighbour enlarged for viewing only (synthetic data)."""
    x0, y0, x1, y1 = res.rect
    X0, Y0 = max(0, x0 - 12), max(0, y0 - 12)
    X1, Y1 = min(case.shape[1], x1 + 12), min(case.shape[0], y1 + 12)
    g = cv2.cvtColor(case.gray[Y0:Y1, X0:X1], cv2.COLOR_GRAY2BGR)
    det = _det_px(res, case)
    over = g.copy()
    for e in EDGES:
        for (y, x) in gt["px"][e]:
            if Y0 <= y < Y1 and X0 <= x < X1:
                over[y - Y0, x - X0] = (0, 200, 0) if (y, x) in det[e] else (0, 0, 255)  # TP green, FN red
        for (y, x) in det[e] - gt["px"][e]:
            if Y0 <= y < Y1 and X0 <= x < X1:
                over[y - Y0, x - X0] = (255, 0, 255)  # FP magenta
    big = np.concatenate([g, over], axis=0)
    big = cv2.resize(big, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), big)


def validate(n: int = 600, seed: int = 0, n_debug: int = 12, out_dir="data/remnants",
             thr: float | None = None) -> dict:
    rng = random.Random(seed)
    if thr is None:
        thr = THR
    modes = ["slack", "stepped", "short", "tight"]
    st = {m: defaultdict(int) for m in modes}
    kind_conf = Counter()
    n_dbg = 0
    for i in range(n):
        mode = modes[i % len(modes)]
        case = Case(rng, mode)
        res, missed = run_case(case, thr)
        s = st[mode]
        s["cases"] += 1
        s["ingest_missed_bar"] += missed
        if res.status != "ok":
            s["not_analysed"] += 1
            continue
        gt = ground_truth(case)
        det = _det_px(res, case)
        summ = res.edge_summary(glyph_only=True)
        s["gt_detached_px"] += gt["detached_px"]
        for e in EDGES:
            g_on = len(gt["px"][e]) > 0
            d_on = summ[e]["n"] > 0
            s["tp" if g_on and d_on else "fn" if g_on else "fp" if d_on else "tn"] += 1
            s["gt_px"] += len(gt["px"][e])
            s["det_px"] += len(det[e])
            s["hit_px"] += len(det[e] & gt["px"][e])
            if g_on and d_on:
                gk = gt["kinds"][e].most_common(1)[0][0] if gt["kinds"][e] else "?"
                dk = max(summ[e]["kinds"], key=summ[e]["kinds"].get)
                kind_conf[f"{e}:{gk}->{dk}"] += 1
            # along-edge position accuracy: detected contact runs vs GT contact columns
        if n_debug and n_dbg < n_debug and (i % 7 == 0 or any(len(v) for v in gt["px"].values())):
            debug_png(case, res, gt, Path(out_dir) / "debug" / f"synth_{i:04d}_{mode}.png")
            n_dbg += 1
    out = {"thr": thr, "gt_t": GT_T}
    for mode, s in st.items():
        tp, fp, fn, tn = s["tp"], s["fp"], s["fn"], s["tn"]
        out[mode] = {
            "cases": s["cases"], "not_analysed": s["not_analysed"],
            "ingest_missed_bar": s["ingest_missed_bar"],
            "edges_gt_pos": tp + fn, "edges_gt_neg": fp + tn,
            "edge_recall": round(tp / max(tp + fn, 1), 3),
            "edge_precision": round(tp / max(tp + fp, 1), 3),
            "edge_fp_rate": round(fp / max(fp + tn, 1), 4),
            "px_recall": round(s["hit_px"] / max(s["gt_px"], 1), 3),
            "px_precision": round(s["hit_px"] / max(s["det_px"], 1), 3),
            "gt_detached_px": s["gt_detached_px"],
        }
    out["kind_confusion"] = dict(sorted(kind_conf.items(), key=lambda kv: -kv[1]))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "synth_validation.json").write_text(json.dumps(out, indent=2))
    return out
