"""Candidate overlay: one candidate drawn over its bar in a magnified page crop.

The pipeline renders with MuPDF + HarfBuzz (render/); the viewer image has Pillow only, so the
overlay is drawn with Pillow's FreeType path at the fitted font and size. That is close but not
the pipeline's pixel-exact rendering: the caption reports the Pillow width next to the measured gap.

Placement:
* "measured": the gap table (bar_gap) has the same font, size and gap width as the candidate row,
  so its left pen and baseline are the ones the candidates were fitted against;
* "centred": otherwise the text is centred on the bar (sub-pixel edges) and the baseline comes from
  bar_gap when its font and size agree, else from the bar's bottom edge. Approximate.

Only bars that data.bar_candidates returns (purpose non_victim_likely) are ever drawn.
"""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import data

ROOT = Path(__file__).resolve().parents[1]
_REPO_FONTS = ROOT / "fonts" / "fonts"
_LIB = Path("/usr/share/fonts/truetype/liberation")
# Same font keys as render.autofit.FONTS (tests check they stay in step).
FONT_FILES = {
    "times": _REPO_FONTS / "times.ttf",
    "times_bold": _LIB / "LiberationSerif-Bold.ttf",
    "arial": _REPO_FONTS / "arial.ttf",
    "arial_bold": _LIB / "LiberationSans-Bold.ttf",
    "calibri": _REPO_FONTS / "calibri.ttf",
    "courier": _REPO_FONTS / "cour.ttf",
    "verdana": _REPO_FONTS / "verdana.ttf",
    "garamond": _REPO_FONTS / "GARA.TTF",
    "century": _REPO_FONTS / "CENTURY.TTF",
    "cambria_bold": _REPO_FONTS / "cambriab.ttf",
}
# Microsoft fonts from fonts/ms (gitignored), registered only when present, as in render.autofit.
_MS = ROOT / "fonts" / "ms"
for _k, _f in {"tnr_bold": "timesbd.ttf", "arial_bold_ms": "arialbd.ttf", "calibri_bold": "calibrib.ttf",
               "segoe": "segoeui.ttf", "segoe_bold": "segoeuib.ttf", "tahoma": "tahoma.ttf",
               "tahoma_bold": "tahomabd.ttf"}.items():
    if (_MS / _f).exists():
        FONT_FILES[_k] = _MS / _f
GAP_MATCH_PX = 0.05
WIDTH_SCALE = 8
TEXT_RGBA = (214, 40, 90, 200)     # candidate glyphs
PEN_RGBA = (240, 163, 56, 255)     # gap start / end (accent amber)


@lru_cache(maxsize=64)
def _font(name: str, size: float) -> ImageFont.FreeTypeFont | None:
    p = FONT_FILES.get(name)
    if p is None or not p.is_file():
        return None
    # basic layout: same result with or without libraqm, and it never fails on odd strings
    return ImageFont.truetype(str(p), size=size, layout_engine=ImageFont.Layout.BASIC)


def _length(font, text: str) -> float | None:
    try:
        return font.getlength(text)
    except (RuntimeError, ValueError, OSError):
        return None


def _gap_row(con, sha: str, page_no: int, idx: int):
    if "bar_gap" not in data._tables(con):
        return None
    return con.execute("SELECT status, font, size_px, baseline, left_pen, right_pen, gap_px FROM bar_gap "
                       "WHERE doc_sha256=? AND page_no=? AND idx=?", (sha, page_no, idx)).fetchone()


def placement(con, sha: str, page_no: int, idx: int, cand: dict, bar) -> dict:
    """{left_pen, baseline, method, note} for the gap of a cleared bar's candidate row."""
    g = _gap_row(con, sha, page_no, idx)
    same_spec = (g is not None and g["font"] == cand["font"] and g["size_px"] is not None
                 and cand["size_px"] is not None and abs(g["size_px"] - cand["size_px"]) < 1e-3)
    size = float(cand["size_px"] or 16.0)
    if (same_spec and g["status"] == "ok" and cand.get("gap_status") == "ok"
            and g["left_pen"] is not None and g["gap_px"] is not None and cand["gap_px"] is not None
            and abs(g["gap_px"] - cand["gap_px"]) <= GAP_MATCH_PX and g["baseline"] is not None):
        return {"left_pen": float(g["left_pen"]), "baseline": float(g["baseline"]), "method": "measured",
                "note": "Placed at the measured pens (gap table agrees with the candidate fit)."}
    left = bar["left_px"] if bar["left_px"] is not None else bar["x"]
    right = bar["right_px"] if bar["right_px"] is not None else bar["x"] + bar["w"]
    lp = (left + right) / 2 - float(cand["gap_px"] or 0) / 2
    if same_spec and g["baseline"] is not None:
        base, bnote = float(g["baseline"]), "baseline from the gap table"
    else:
        bottom = bar["bottom_px"] if bar["bottom_px"] is not None else bar["y"] + bar["h"]
        base, bnote = float(bottom) - 0.21 * size, "baseline estimated from the bar's bottom edge"
    return {"left_pen": lp, "baseline": base, "method": "centred",
            "note": f"Approximate: exact pens not available, gap centred on the bar; {bnote}."}


PAGE_FILL_RGBA = (255, 247, 214, 240)   # on-page mode: the bar painted light, text drawn in dark ink
PAGE_TEXT_RGBA = (150, 18, 60, 255)


def overlay_png(con, sha: str, page_no: int, idx: int, rank: int, scale: int,
                on_page: bool = False) -> tuple[bytes, dict] | None:
    """(PNG, info) for candidate `rank` (1-based) of a cleared bar; None if not allowed / missing.
    on_page: a transparent PNG of the crop box for laying over the page image (the bar painted light,
    the candidate in dark ink, no page pixels or pen marks)."""
    cand = data.bar_candidates(con, sha, page_no, idx)   # enforces the purpose gate
    if cand is None or cand["status"] != "ok":
        return None
    rec = data.bar_record(con, sha, page_no, idx)
    if rec is None or rec[1] not in data.CANDIDATE_OK:
        return None
    bar = rec[0]
    items = cand["candidates"]
    if not 1 <= rank <= len(items):
        return None
    c = items[rank - 1]
    font = _font(cand["font"] or "", float(cand["size_px"] or 16.0) * scale)
    if font is None:
        return None
    gray = data._gray(con, sha, page_no)
    if gray is None:
        return None
    x0, y0, x1, y1 = data.crop_box(bar, gray.shape[1], gray.shape[0])
    pl = placement(con, sha, page_no, idx, cand, bar)
    im = Image.fromarray(gray[y0:y1, x0:x1]).convert("RGBA")
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    if on_page:
        bx0, by0 = (bar["x"] - x0) * scale, (bar["y"] - y0) * scale
        dr.rectangle([bx0, by0, bx0 + bar["w"] * scale - 1, by0 + bar["h"] * scale - 1], fill=PAGE_FILL_RGBA)
    # prefix/suffix: the spaces (or nothing) between the visible words and the hidden text
    full = f"{cand['prefix']}{c.get('text') or ''}{cand['suffix']}"
    lx = (pl["left_pen"] - x0) * scale
    by = (pl["baseline"] - y0) * scale
    try:
        dr.text((lx, by), full, font=font, fill=PAGE_TEXT_RGBA if on_page else TEXT_RGBA, anchor="ls")
    except (RuntimeError, ValueError, OSError):
        return None
    if on_page:
        buf = io.BytesIO()
        layer.save(buf, "PNG")
        return buf.getvalue(), {"rank": rank, "crop_box": [x0, y0, x1, y1], "scale": scale}
    gap = float(cand["gap_px"] or 0)
    for px in (pl["left_pen"], pl["left_pen"] + gap):
        sx = round((px - x0) * scale)
        for yy in range(0, im.height, 6):
            dr.line([(sx, yy), (sx, min(yy + 3, im.height - 1))], fill=PEN_RGBA, width=1)
    out = Image.alpha_composite(im, layer).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, "PNG")
    info = {"rank": rank, "method": pl["method"], "note": pl["note"],
            "pillow_width_px": round((_length(font, full) or 0) / scale, 2), "gap_px": cand["gap_px"],
            "crop_box": [x0, y0, x1, y1], "scale": scale}
    return buf.getvalue(), info



def overlay_info(con, sha: str, page_no: int, idx: int, cand: dict) -> dict | None:
    """What the panel needs to flip through overlays of a cleared bar's candidates."""
    if cand is None or cand["status"] != "ok" or not cand["candidates"]:
        return None
    rec = data.bar_record(con, sha, page_no, idx)
    if rec is None or rec[1] not in data.CANDIDATE_OK:
        return None
    font = _font(cand["font"] or "", float(cand["size_px"] or 16.0) * WIDTH_SCALE)  # large: hinting ~ off
    if font is None:
        return {"available": False, "note": f"Font '{cand['font']}' is not installed in the viewer."}
    meta = data.page_meta(con, sha, page_no)
    pl = placement(con, sha, page_no, idx, cand, rec[0])
    widths = []
    for c in cand["candidates"]:
        w = _length(font, f"{cand['prefix']}{c.get('text') or ''}{cand['suffix']}")
        widths.append(None if w is None else round(w / WIDTH_SCALE, 2))
    return {"available": True, "method": pl["method"], "note": pl["note"],
            "crop_box": data.crop_box(rec[0], meta["img_w"], meta["img_h"]), "pillow_widths": widths}
