"""Fit font / size / engine / origin to visible text lines on the native page image.

Usage (from repo root):
    uv run python -m render.fit EFTA00037366            # page 0, sweep + fit + report
    uv run python -m render.fit EFTA00513855 --page 1
    uv run python -m render.fit EFTA00037366 --no-sweep # use the default (best known) spec

Writes data/render/fit_<doc>_p<page>.json and comparison PNGs
data/render/cmp_<doc>_p<page>[_<segment>].png (rows: page / render / diff, 4x).
Scores on gray levels (lossless source): sum of squared differences over a window
around the segment, with redaction bars masked out.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render.engine import FontSpec, Rendered, render_line
from render.page import REPO, Page, load_page
from render.segments import FONT_FILES, SEGMENTS

OUT = REPO / "data" / "render"

# Best known model (sweep on EFTA00037366, confirmed on EFTA00513855): Times New Roman 16 px
# (12 pt @ 96 dpi), unhinted, linear advances with widths/kerning rounded to 1/1000 em (PDF
# /Widths + TJ), HarfBuzz GPOS kerning (also across spaces), pens quantised to 1/4 px, integer
# baselines, glyph bitmaps from MuPDF composited source-over: i.e. a PDF rasterised by MuPDF.
FT_SPEC = FontSpec(str(REPO / "fonts/fonts/times.ttf"), 16.0, hinting="none",
                   advance="linear", subpixel=4, kerning="hb", gamma=1.0, em_quantum=1000)
DEFAULT_SPEC = replace(FT_SPEC, raster="mupdf", composite="over")

ASCENT, DESCENT = 14, 5  # window rows above / below baseline


# --------------------------------------------------------------------------- masks
def bar_mask(gray: np.ndarray, pad: int = 1) -> np.ndarray:
    """Boolean mask of redaction bars (large solid dark rectangles), dilated by `pad`."""
    import cv2

    dark = (gray < 128).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=4)
    mask = np.zeros(gray.shape, bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w >= 8 and h >= 10 and area / (w * h) > 0.85:
            mask[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad] = True
    # thin anti-aliased horizontal strokes (bar edges, sub-pixel-high boxes, rules): runs of
    # non-white >= 40 px in a single row are never glyph ink at this size
    nonwhite = gray < 250
    for y in range(gray.shape[0]):
        row = np.concatenate([[False], nonwhite[y], [False]])
        d = np.diff(row.astype(np.int8))
        for s0, s1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if s1 - s0 >= 40 and (y == 0 or not nonwhite[y - 1, s0:s1].all() or not nonwhite[min(y + 1, gray.shape[0] - 1), s0:s1].all()):
                mask[y, s0:s1] = True
    return mask


# --------------------------------------------------------------------------- scoring
def paint(canvas: np.ndarray, r: Rendered, y0: int, x0: int) -> None:
    """Composite rendered coverage into a window canvas whose origin is (y0, x0)."""
    h, w = r.coverage.shape
    ty, tx = r.top - y0, r.left - x0
    ys, xs = max(0, ty), max(0, tx)
    ye, xe = min(canvas.shape[0], ty + h), min(canvas.shape[1], tx + w)
    if ye <= ys or xe <= xs:
        return
    src = r.coverage[ys - ty:ye - ty, xs - tx:xe - tx]
    dst = canvas[ys:ye, xs:xe]
    np.minimum(dst + src, 1.0, out=dst)


class Window:
    def __init__(self, page_gray: np.ndarray, mask: np.ndarray, y0: int, y1: int, x0: int, x1: int):
        self.y0, self.y1, self.x0, self.x1 = y0, y1, x0, x1
        self.page = page_gray[y0:y1, x0:x1].astype(np.float32)
        self.valid = ~mask[y0:y1, x0:x1]

    def predict(self, *renders: Rendered) -> np.ndarray:
        cov = np.zeros(self.page.shape, np.float32)
        for r in renders:
            paint(cov, r, self.y0, self.x0)
        return 255.0 * (1.0 - cov)

    def sse(self, *renders: Rendered) -> float:
        d = (self.predict(*renders) - self.page)[self.valid]
        return float(np.dot(d, d))

    def stats(self, *renders: Rendered) -> dict:
        pred = self.predict(*renders)
        d = np.rint(pred)[self.valid] - self.page[self.valid]
        ink = (self.page < 255) | (pred < 254.5)
        di = (np.rint(pred) - self.page)[ink & self.valid]
        return {
            "mae": float(np.abs(d).mean()),
            "mae_ink": float(np.abs(di).mean()) if di.size else 0.0,
            "rmse": float(np.sqrt((d ** 2).mean())),
            "max_abs": float(np.abs(d).max()),
            "exact_frac_ink": float((di == 0).mean()) if di.size else 1.0,
            "within1_frac_ink": float((np.abs(di) <= 1).mean()) if di.size else 1.0,
            "n_px": int(d.size),
            "n_ink_px": int(di.size),
        }


def segment_window(page: Page, mask: np.ndarray, seg: dict, base: int, spec: FontSpec) -> Window:
    est = render_line(seg["text"], spec, (seg["x"], base))
    x0 = max(0, int(seg["x"]) - 3)
    x1 = min(page.gray.shape[1], int(math.ceil(est.pens[-1])) + 4)
    return Window(page.gray, mask, base - ASCENT, base + DESCENT, x0, x1)


# --------------------------------------------------------------------------- search
def search_origin(win: Window, text: str, spec: FontSpec, xs, bases) -> tuple[float, float, int]:
    best = (math.inf, 0.0, 0)
    for b in bases:
        for x in xs:
            e = win.sse(render_line(text, spec, (x, b)))
            if e < best[0]:
                best = (e, float(x), int(b))
    return best


def fit_one(page: Page, mask: np.ndarray, seg: dict, spec: FontSpec, base_guess: int | None = None,
            x_range: float = 3.0, base_range: int = 3) -> dict:
    text = seg["text"]
    bg = base_guess if base_guess is not None else int(seg["y0"]) + 17
    win = segment_window(page, mask, seg, bg, spec)
    xs = np.arange(seg["x"] - x_range, seg["x"] + x_range + 1e-9, 0.25)
    e, x, b = search_origin(win, text, spec, xs, range(bg - base_range, bg + base_range + 1))
    # re-centre the window on the found baseline, refine x at 1/64 px
    win = segment_window(page, mask, {**seg, "x": x}, b, spec)
    e, x, b = search_origin(win, text, spec, np.arange(x - 0.25, x + 0.25 + 1e-9, 1 / 64), [b])
    # quarter-pixel pen quantisation makes the score piecewise constant in x: the feasible interval
    # can be narrower than 1/64 px, so finish at 1/1024 px
    e, x, b = search_origin(win, text, spec, np.arange(x - 1 / 32, x + 1 / 32 + 1e-9, 1 / 1024), [b])
    return {"sse": e, "x": x, "base": b, "win": win}


def sweep_specs(style: str) -> list[FontSpec]:
    specs = []
    for f in FONT_FILES[style]:
        path = str(REPO / f) if not f.startswith("/") else f
        for hint, adv, sub, kern in itertools.product(
                ["none", "light", "normal", "mono", "autohint"], ["linear", "hinted", "rounded"],
                [1, 4, 64], ["none", "hb"]):
            if adv != "linear" and sub != 1:
                continue  # whole-pixel advances make the pen quantum irrelevant
            specs.append(FontSpec(path, 16.0, hinting=hint, advance=adv, subpixel=sub, kerning=kern))
        for layout in ["basic", "raqm"]:
            specs.append(FontSpec(path, 16.0, engine="pillow", layout=layout))
        # refinements of the winning family
        for kw in [{}, {"em_quantum": 1000}, {"em_quantum": 1000, "raster": "mupdf"},
                   {"em_quantum": 1000, "raster": "mupdf", "composite": "over"}]:
            specs.append(replace(FT_SPEC, path=path, **kw))
    return specs


# --------------------------------------------------------------------------- per-word / per-glyph analysis
def words_of(text: str) -> list[tuple[int, int]]:
    spans, i = [], 0
    for w in text.split(" "):
        if w:
            spans.append((i, i + len(w)))
        i += len(w) + 1
    return spans


def word_offsets(page: Page, mask: np.ndarray, text: str, spec: FontSpec, x: float, base: int) -> list[dict]:
    """For each word, hold the rest of the line fixed at the model and search the word's own x shift."""
    full = render_line(text, spec, (x, base))
    out = []
    for a, b in words_of(text):
        pen = full.pens[a]
        rest = [(text[:a], x), (text[b:], full.pens[b])]
        rest_r = [render_line(t, spec, (px, base)) for t, px in rest if t.strip()]
        word = text[a:b]
        win = Window(page.gray, mask, base - ASCENT, base + DESCENT,
                     max(0, int(pen) - 4), int(math.ceil(full.pens[b])) + 4)
        if win.valid.sum() == 0:
            continue
        cands = []
        for dx in np.arange(-3, 3 + 1e-9, 0.125):
            cands.append((win.sse(render_line(word, spec, (pen + dx, base)), *rest_r), float(dx)))
        emin = min(c[0] for c in cands)
        tied = [dx for e, dx in cands if e <= emin + 1e-6]  # dx values rendering identically best
        best_dx = min(tied, key=abs)
        e0 = win.sse(render_line(word, spec, (pen, base)), *rest_r)
        out.append({"word": word, "pen": round(pen, 3), "best_dx": best_dx,
                    "best_dx_range": [min(tied), max(tied)], "sse_model": e0, "sse_best": emin})
    return out


def glyph_errors(win: Window, r: Rendered, text: str) -> list[dict]:
    pred = np.rint(win.predict(r))
    out = []
    for c, gx, gy, w, h in r.boxes:
        ys, ye = max(0, gy - win.y0), min(win.page.shape[0], gy - win.y0 + h)
        xs, xe = max(0, gx - win.x0), min(win.page.shape[1], gx - win.x0 + w)
        if ye <= ys or xe <= xs:
            continue
        v = win.valid[ys:ye, xs:xe]
        if v.sum() == 0:
            continue
        d = (pred[ys:ye, xs:xe] - win.page[ys:ye, xs:xe])[v]
        out.append({"char": text[c], "mae": float(np.abs(d).mean()), "max": float(np.abs(d).max())})
    return out


# --------------------------------------------------------------------------- pictures
def comparison_png(win: Window, r: Rendered, path: Path, scale: int = 4) -> np.ndarray:
    pg = win.page
    pr = np.rint(win.predict(r))
    diff = np.clip(128 + 4 * (pr - pg), 0, 255)
    diff[~win.valid] = 64
    pr = pr.copy()
    pr[~win.valid] = 200
    sep = np.full((1, pg.shape[1]), 180, np.float32)
    big = np.vstack([pg, sep, pr, sep, diff]).astype(np.uint8)
    im = Image.fromarray(big).resize((big.shape[1] * scale, big.shape[0] * scale), Image.NEAREST)
    im.save(path)
    return big


# --------------------------------------------------------------------------- driver
def resolve_spec(spec: FontSpec, style: str) -> FontSpec:
    if style == "bold":
        return replace(spec, path=FONT_FILES["bold"][0])
    return spec


def run(doc: str, pno: int, sweep: bool, sweep_ids: list[str] | None = None) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    page = load_page(doc, pno)
    mask = bar_mask(page.gray)
    segs = SEGMENTS[(doc, pno)]
    result: dict = {"doc": doc, "page": pno, "image_shape": list(page.gray.shape)}

    # ---- 1. engine sweep on regular-style segments
    best_spec = DEFAULT_SPEC
    if sweep:
        t0 = time.time()
        regs = [s for s in segs if s.get("style", "regular") == "regular"]
        if sweep_ids:
            regs = [s for s in regs if s["id"] in sweep_ids]
        rows = []
        for spec in sweep_specs("regular"):
            tot, per = 0.0, {}
            for s in regs:
                f = fit_one(page, mask, s, spec)
                st = f["win"].stats(render_line(s["text"], spec, (f["x"], f["base"])))
                tot += f["sse"]
                per[s["id"]] = round(st["mae_ink"], 3)
            rows.append({"spec": spec.short(), "sse": tot, "mae_ink": per, "_spec": spec})
            print(f"  sweep {spec.short():70s} sse={tot:12.0f}", flush=True)
        rows.sort(key=lambda r: r["sse"])
        best_spec = rows[0]["_spec"]
        result["sweep"] = [{k: v for k, v in r.items() if k != "_spec"} for r in rows]
        result["sweep_segments"] = [s["id"] for s in regs]
        print(f"sweep done in {time.time() - t0:.0f}s; best: {best_spec.short()}")

        # size and gamma refinement around the winner
        extra = []
        for size in [15.0, 15.5, 16.0, 16.5, 17.0]:
            for gamma in [0.9, 1.0, 1.1]:
                sp = replace(best_spec, size_px=size, gamma=gamma)
                tot = sum(fit_one(page, mask, s, sp)["sse"] for s in regs)
                extra.append((tot, size, gamma))
        extra.sort()
        result["size_gamma"] = [{"sse": e, "size_px": s, "gamma": g} for e, s, g in extra]
        best_spec = replace(best_spec, size_px=extra[0][1], gamma=extra[0][2])

    result["best_spec"] = {**asdict(best_spec), "short": best_spec.short()}

    # ---- 2. detailed per-segment fit with the chosen spec
    seg_out = []
    strips = []
    for s in segs:
        style = s.get("style", "regular")
        spec = resolve_spec(best_spec, style)
        cands = [s["text"]] + s.get("alts", [])
        fits = []
        for t in cands:
            f = fit_one(page, mask, {**s, "text": t}, spec)
            fits.append((f["sse"], t, f))
        fits.sort(key=lambda z: z[0])
        _, text, f = fits[0]
        r = render_line(text, spec, (f["x"], f["base"]))
        st = f["win"].stats(r)
        ge = glyph_errors(f["win"], r, text)
        wo = word_offsets(page, mask, text, spec, f["x"], f["base"])
        n_exact = sum(1 for w in wo if abs(w["best_dx"]) < 1e-9)
        n_half = sum(1 for w in wo if abs(w["best_dx"]) <= 0.5)
        entry = {
            "id": s["id"], "text": text, "style": style, "font": Path(spec.path).name,
            "size_px": spec.size_px, "engine": spec.short(),
            "x": f["x"], "baseline": f["base"], "x_end": round(r.pens[-1], 3),
            **st,
            "glyph_mae_mean": float(np.mean([g["mae"] for g in ge])) if ge else None,
            "glyph_mae_max": float(np.max([g["mae"] for g in ge])) if ge else None,
            "words": wo, "words_dx0": n_exact, "words_dx_le_half": n_half, "n_words": len(wo),
            "alt_scores": {t: e for e, t, _ in fits} if len(fits) > 1 else None,
        }
        seg_out.append(entry)
        big = comparison_png(f["win"], r, OUT / f"cmp_{doc}_p{pno}_{s['id']}.png")
        strips.append(big)
        print(f"{s['id']:12s} x={f['x']:8.4f} base={f['base']} mae_ink={st['mae_ink']:.2f} "
              f"exact={st['exact_frac_ink']:.2f} max={st['max_abs']:.0f} words dx0={n_exact}/{len(wo)}")
    result["segments"] = seg_out

    # combined picture
    wmax = max(b.shape[1] for b in strips)
    rows = [np.pad(b, ((0, 3), (0, wmax - b.shape[1])), constant_values=255) for b in strips]
    allp = np.vstack(rows)
    Image.fromarray(allp).resize((allp.shape[1] * 2, allp.shape[0] * 2), Image.NEAREST).save(
        OUT / f"cmp_{doc}_p{pno}.png")

    reg = [e for e in seg_out if e["style"] == "regular"]
    result["summary"] = {
        "segments": len(seg_out),
        "regular_mae_ink_mean": float(np.mean([e["mae_ink"] for e in reg])),
        "regular_glyph_mae_mean": float(np.mean([e["glyph_mae_mean"] for e in reg])),
        "regular_exact_frac_ink_mean": float(np.mean([e["exact_frac_ink"] for e in reg])),
        "regular_words": sum(e["n_words"] for e in reg),
        "regular_words_dx0": sum(e["words_dx0"] for e in reg),
        "regular_words_dx_le_half": sum(e["words_dx_le_half"] for e in reg),
    }
    path = OUT / f"fit_{doc}_p{pno}.json"
    path.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps(result["summary"], indent=1))
    print("wrote", path)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--sweep-ids", nargs="*", help="segment ids used for the engine sweep")
    a = ap.parse_args()
    run(a.doc, a.page, sweep=not a.no_sweep, sweep_ids=a.sweep_ids)


if __name__ == "__main__":
    main()
