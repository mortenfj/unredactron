"""Synthetic redactions with known ground truth: how bars relate to the text they hide.

    uv run python -m gap.synth            # -> data/gap/synth_relation.json

Builds PDF pages the way the corpus pages were made (Times New Roman 12 pt = 16 px, glyphs placed at
the Phase 1 layout pens: HarfBuzz kerning, 1/1000 em widths), hides one random letter-string word per
line with a black rectangle drawn the way a redaction tool would, rasterises with MuPDF at 96 dpi,
then runs the real pipeline on the raster (bar detection, sub-pixel bar fit, autofit of the visible
words from a perfect "OCR" word list, gap model) and compares with the truth.

Redaction styles:
  mupdf_redact   PyMuPDF redaction annotation on the word's text-extraction box, applied (fills black)
  advance_box    rectangle [pen0, pen1] x [base - ascent, base + descent] (font hhea metrics)
  ink_box        tight ink bounding box of the hidden glyphs, 1 px margin
  pad2           advance box widened by 2 px each side
  with_spaces    advance box widened over both neighbouring spaces

The hidden words are random letter strings (no real text is involved).
"""
from __future__ import annotations

import json
import math
import random
import string
from dataclasses import replace
from pathlib import Path

import numpy as np

from gap.bars import fit_bar
from gap.model import font_vmetrics, gap_for_bar, run_entries, block_margins
from render.autofit import DBPage, OWord, PageFitter
from render.engine import ENGINES
from render.fit import DEFAULT_SPEC, bar_mask

OUT = Path("data/gap")
K = 0.75  # pt per px at 96 dpi

FILLER = ("the meeting was moved to the next week and the notes were sent to all of the parties "
          "before noon on that day while the office stayed open for anyone who had questions about "
          "the schedule or the documents that were filed in the matter last month").split()
STYLES = ["mupdf_redact", "advance_box", "ink_box", "pad2", "with_spaces"]


def rand_word(rng: random.Random) -> str:
    n = rng.randint(3, 11)
    w = "".join(rng.choice(string.ascii_lowercase) for _ in range(n))
    return w.capitalize() if rng.random() < 0.7 else w


def make_lines(rng: random.Random, n: int):
    lines = []
    for _ in range(n):
        left = rng.sample(FILLER, rng.randint(2, 6))
        right = rng.sample(FILLER, rng.randint(2, 6))
        hidden = rand_word(rng)
        if rng.random() < 0.25:
            hidden += rng.choice([",", "."]) if rng.random() < 0.0 else ""
            right[0] = "," if rng.random() < 0.5 else right[0]
        lines.append((left, hidden, right))
    return lines


def layout(text: str, spec, x: float) -> list[float]:
    return ENGINES["freetype"].render_line(text, replace(spec, raster="ft", subpixel=64), (x, 50)).pens


def build_page(style: str, seed: int = 0, n_lines: int = 18, spec=DEFAULT_SPEC):
    import pymupdf

    rng = random.Random(seed)
    font = pymupdf.Font(fontfile=spec.path)
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    tw = pymupdf.TextWriter(page.rect)
    asc, desc = font_vmetrics(spec.path, spec.size_px)
    truth, words = [], []
    for li, (left, hidden, right) in enumerate(make_lines(rng, n_lines)):
        base = 60 + 36 * li
        x0 = 45 + rng.choice([0, 0, 0, 13, 0.5, 0.25])
        lt = " ".join(left)
        joiner = "" if right[0] == "," else " "
        rt = " ".join(right)
        text = lt + " " + hidden + joiner + rt
        pens = layout(text, spec, x0)
        for i, ch in enumerate(text):
            if ch.strip():
                tw.append((pens[i] * K, base * K), ch, font=font, fontsize=spec.size_px * K)
        h0 = len(lt) + 1
        h1 = h0 + len(hidden)
        # visible words for the "OCR": exact pens
        pos = 0
        for wi, wt in enumerate(text.split(" ")):
            a, b = pos, pos + len(wt)
            pos = b + 1
            if a <= h0 < b or (a >= h0 and b <= h1):
                if wt == hidden:
                    continue
                if a <= h0 < b or h0 <= a < h1:  # hidden word glued to punctuation: split it off
                    vis = [(c, i) for i, c in enumerate(text[a:b], a) if not (h0 <= i < h1)]
                    if not vis:
                        continue
                    a = vis[0][1]
                    wt = text[a:b]
            words.append((wt, pens[a], pens[b], base, li))
        truth.append({"line": li, "base": base, "L": pens[h0 - 1], "H0": pens[h0], "H1": pens[h1],
                      "R": pens[h1 + (1 if joiner else 0)], "joiner_space": bool(joiner),
                      "hidden_len": len(hidden), "hidden_text": hidden, "asc": asc, "desc": desc,
                      "ink": None})
    tw.write_text(page)
    # redaction rectangles (px)
    for t in truth:
        b = t["base"]
        if style == "mupdf_redact":
            continue
        if style == "ink_box":
            pix = None
        if style == "advance_box":
            r = (t["H0"], b - asc, t["H1"], b + desc)
        elif style == "pad2":
            r = (t["H0"] - 2, b - asc, t["H1"] + 2, b + desc)
        elif style == "with_spaces":
            r = (t["L"], b - asc, t["R"], b + desc)
        elif style == "ink_box":
            ink = ENGINES["freetype"].render_line(t["hidden_text"], spec, (t["H0"], b))
            ys, xs = np.nonzero(ink.coverage > 0.02)
            r = (ink.left + xs.min() - 1, ink.top + ys.min() - 1, ink.left + xs.max() + 2, ink.top + ys.max() + 2)
        t["rect"] = r
    if style == "mupdf_redact":
        # rectangles from text extraction, as a redaction tool selecting the word would get them
        extracted = page.get_text("words")
        for t in truth:
            best = None
            for (a, b_, c, d, wt, *_r) in extracted:
                cx, cy = (a + c) / 2 / K, (b_ + d) / 2 / K
                if t["H0"] - 1 <= cx <= t["H1"] + 1 and abs(cy - (t["base"] - 5)) < 12:
                    if wt.strip(",.") == t["hidden_text"] or t["hidden_text"] in wt:
                        best = (a, b_, c, d)
            if best is None:
                continue
            page.add_redact_annot(pymupdf.Rect(*best), fill=(0, 0, 0))
            t["rect"] = (best[0] / K, best[1] / K, best[2] / K, best[3] / K)
        page.apply_redactions()
    else:
        for t in truth:
            x0, y0, x1, y1 = t["rect"]
            page.draw_rect(pymupdf.Rect(x0 * K, y0 * K, x1 * K, y1 * K), color=None, fill=(0, 0, 0), width=0)
    pix = page.get_pixmap(dpi=96, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
    ow = [OWord(i, wt, p0, base - 17, p1, base + 4, li) for i, (wt, p0, p1, base, li) in enumerate(words)]
    for t in truth:
        t.pop("hidden_text")  # keep only geometry in outputs
    return gray, ow, truth


def analyse(style: str, seed: int = 0, n_lines: int = 18) -> dict:
    from ingest.bars import detect_bars

    gray, words, truth = build_page(style, seed, n_lines)
    page = DBPage("synthetic", f"synth_{style}_{seed}", 0, gray, words, [], "DeviceGray")
    bars = detect_bars(gray)
    page.bars = [dict(idx=i, x=b.x, y=b.y, w=b.w, h=b.h, line_id=None) for i, b in enumerate(bars)]
    pf = PageFitter(page)
    rows = pf.fit_page()
    runs = run_entries(rows)
    margins = block_margins(runs)
    mask = bar_mask(gray)
    res = []
    for i, b in enumerate(bars):
        geom = fit_bar(gray, b.x, b.y, b.w, b.h)
        g = gap_for_bar(dict(idx=i, x=b.x, y=b.y, w=b.w, h=b.h), geom, runs, gray, mask, margins)
        t = min(truth, key=lambda t: abs(t["base"] - (geom["y0"] + geom["y1"]) / 2 - 5))
        rect = t.get("rect")
        rec = {"style": style, "status": g["status"], "likely_spaces": g["likely_spaces"],
               "gap_true": t["R"] - t["L"], "gap_meas": g["gap_px"], "gap_unc": g["gap_unc"],
               "x0_minus_H0": geom["x0"] - t["H0"], "x1_minus_H1": geom["x1"] - t["H1"],
               "lead": g["lead_px"], "trail": g["trail_px"], "pad_left": g["pad_left_px"], "pad_right": g["pad_right_px"],
               "top_minus_asc": (t["base"] - geom["y0"]) - t["asc"], "bottom_minus_desc": (geom["y1"] - t["base"]) - t["desc"],
               "space": g["space_px"], "joiner_space": t["joiner_space"],
               "rect_err": None if rect is None else max(abs(geom["x0"] - rect[0]), abs(geom["x1"] - rect[2]),
                                                          abs(geom["y0"] - rect[1]), abs(geom["y1"] - rect[3])),
               "hidden_w_both_true": t["H1"] - t["H0"],
               "hidden_w_both_meas": g["hidden_w_both_spaces"] if t["joiner_space"] else g["hidden_w_left_space"]}
        res.append(rec)
    return {"style": style, "bars": res, "runs_exact": sum(r["quality"] == "exact" for r in rows), "runs": len(rows)}


def stats(v):
    v = np.array([x for x in v if x is not None], float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "mean": round(float(v.mean()), 4), "min": round(float(v.min()), 4),
            "max": round(float(v.max()), 4), "max_abs": round(float(np.abs(v).max()), 4)}


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m gap.synth")
    ap.add_argument("--lines", type=int, default=18)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for style in STYLES:
        bars = []
        rx = []
        for seed in range(a.seeds):
            r = analyse(style, seed, a.lines)
            bars += r["bars"]
            rx.append((r["runs_exact"], r["runs"]))
        ok = [b for b in bars if b["gap_meas"] is not None]
        err = [b["gap_meas"] - b["gap_true"] for b in ok]
        within = [abs(b["gap_meas"] - b["gap_true"]) <= b["gap_unc"] + 1e-6 for b in ok]
        summary[style] = {
            "bars": len(bars), "with_gap": len(ok), "runs_exact": rx,
            "gap_err": stats(err), "gap_err_within_unc": round(float(np.mean(within)), 3) if ok else None,
            "gap_unc": stats([b["gap_unc"] for b in ok]),
            "hidden_w_err": stats([b["hidden_w_both_meas"] - b["hidden_w_both_true"] for b in ok
                                   if b["hidden_w_both_meas"] is not None]),
            "rect_err": stats([b["rect_err"] for b in bars]),
            "x0_minus_hidden_pen0": stats([b["x0_minus_H0"] for b in bars]),
            "x1_minus_hidden_pen1": stats([b["x1_minus_H1"] for b in bars]),
            "lead_minus_space": stats([b["lead"] - b["space"] for b in ok if b["lead"] is not None]),
            "trail_minus_space": stats([b["trail"] - b["space"] for b in ok if b["trail"] is not None and b["joiner_space"]]),
            "top_minus_ascent": stats([b["top_minus_asc"] for b in bars]),
            "bottom_minus_descent": stats([b["bottom_minus_desc"] for b in bars]),
            "likely_spaces": {k: sum(1 for b in ok if b["likely_spaces"] == k) for k in
                              ("both", "left", "right", "none", "unknown")},
        }
        print(style, json.dumps(summary[style]), flush=True)
    (OUT / "synth_relation.json").write_text(json.dumps(summary, indent=1))
    print("wrote", OUT / "synth_relation.json")


if __name__ == "__main__":
    main()
