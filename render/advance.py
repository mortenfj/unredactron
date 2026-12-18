"""Advance-width model analysis over all visible regular-text segments.

    uv run python -m render.advance

Compares positioning models (whole-pixel vs fractional advances, pen quantum,
kerning, PDF-style 1/1000 em width rounding) by total gray SSE after fitting each
segment's origin, and records the quarter-pixel phase of every glyph pen under the
best model (if positions were whole pixels, every phase would be 0).
Writes data/render/advance_model.json.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import numpy as np

from render.engine import render_line
from render.fit import DEFAULT_SPEC, FT_SPEC, OUT, bar_mask, fit_one
from render.page import load_page
from render.segments import SEGMENTS

# Variants are applied to FT_SPEC (FreeType glyphs) so that positioning is isolated from the
# glyph rasteriser; the last row is the full best model (MuPDF glyph bitmaps).
VARIANTS = {
    "best positioning (linear, 1/4px pen, hb kern, 1/1000em widths)": {},
    "no 1/1000em width rounding": {"em_quantum": 0},
    "no kerning": {"kerning": "none"},
    "kerning only within words": {"kerning": "hbword"},
    "legacy kern table (FreeType)": {"kerning": "ft"},
    "pen quantum 1/64 px": {"subpixel": 64},
    "pen quantum 1/2 px": {"subpixel": 2},
    "whole-pixel pens": {"subpixel": 1},
    "whole-pixel advances (rounded linear)": {"advance": "rounded", "subpixel": 1},
    "GDI-like: full hinting + hinted advances": {"hinting": "normal", "advance": "hinted", "subpixel": 1},
    "best positioning + MuPDF glyph bitmaps, source-over (DEFAULT_SPEC)": {"raster": "mupdf", "composite": "over"},
}


def main() -> None:
    pages = {}
    for (doc, pno), segs in SEGMENTS.items():
        page = load_page(doc, pno)
        pages[(doc, pno)] = (page, bar_mask(page.gray),
                             [s for s in segs if s.get("style", "regular") == "regular"])
    res = {}
    for name, kw in VARIANTS.items():
        spec = replace(FT_SPEC, **kw)
        tot, n_px, per_doc = 0.0, 0, {}
        for (doc, pno), (page, mask, segs) in pages.items():
            d = 0.0
            for s in segs:
                f = fit_one(page, mask, s, spec)
                d += f["sse"]
                n_px += int(f["win"].valid.sum())
            per_doc[f"{doc}_p{pno}"] = d
            tot += d
        res[name] = {"sse": tot, "rmse": float(np.sqrt(tot / n_px)), "per_doc": per_doc}
        print(f"{name:50s} rmse={res[name]['rmse']:.3f}")

    # pen phases under the best model
    phases: Counter = Counter()
    for (doc, pno), (page, mask, segs) in pages.items():
        for s in segs:
            f = fit_one(page, mask, s, DEFAULT_SPEC)
            r = render_line(s["text"], DEFAULT_SPEC, (f["x"], f["base"]))
            for i, ch in enumerate(s["text"]):
                if ch != " ":
                    q = np.floor(r.pens[i] * 4 + 0.5) / 4
                    phases[f"{q % 1:.2f}"] += 1
    out = {"variants": res, "pen_quarter_phase_counts": dict(sorted(phases.items())),
           "space_advance_px": 4.0, "notes": (
               "Advances are fractional (unhinted linear advances, widths rounded to 1/1000 em like PDF "
               "/Widths, GPOS kerning incl. across spaces); glyph pens are quantised to 1/4 px.")}
    (OUT / "advance_model.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["pen_quarter_phase_counts"]))


if __name__ == "__main__":
    main()
