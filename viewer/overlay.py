"""Candidate overlay: one candidate drawn over its bar in a magnified page crop.

The pipeline renders with MuPDF + HarfBuzz (render/); the viewer image has Pillow only, so the
overlay is drawn with Pillow's FreeType path at the fitted font and size. That is close but not
the pipeline's pixel-exact rendering: the caption reports the Pillow width next to the measured gap.

Placement:
* "measured": the gap table (bar_gap) has the same font, size and gap width as the candidate row,
  so its left pen and baseline are the ones the candidates were fitted against;
* "centred": otherwise the text is centred on the bar (sub-pixel edges) and the baseline comes from
  bar_gap when its font and size agree, else from the bar's bottom edge. Approximate.

Approximations on untrusted line fits (kept on purpose: the stored size/pen drew visibly wrong overlays
on poor fits). When the line fit is not exact/good, draw_size() may draw at a size measured from the visible
words instead of the stored size_px, and placement() may move the pen so the drawn ink stays inside the
bar. Snap (viewer/snap.py) is a further opt-in shift. Every response reports the stored font, size_px,
left_px and gap_px next to what was drawn, so the panel can say when the drawing is not the pipeline fit.
overlay_info() and overlay_png() place each candidate through the same _place().

Only bars that data.bar_candidates returns (purpose non_victim_likely) are ever drawn.
"""
from __future__ import annotations

import io
import statistics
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
GAP_MATCH_PX = data.GAP_MATCH_PX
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


TRUSTED_FITS = ("exact", "good")
EDGE_SLACK_PX = 0.75    # how far real glyph ink may peek out past a bar edge (sub-pixel sliver)


def draw_size(con, sha: str, page_no: int, bar, cand: dict) -> tuple[float, str]:
    """(size_px, note) to draw candidates at. On an exact/good line fit: the fitted size. Otherwise the
    fitted size is unreliable (often a fallback), so measure the page: the visible words on the bar's
    line (else nearby lines), rendered in the candidate font, give size = median(box width / text width)."""
    size = float(cand["size_px"] or 16.0)
    if cand.get("fit_quality") in TRUSTED_FITS or "words" not in data._tables(con):
        return size, ""
    f = _font(cand["font"] or "", 100.0)
    if f is None:
        return size, ""
    y0, h = float(bar["y"]), float(bar["h"])
    for lo, hi in ((y0 - 0.25 * h, y0 + 1.25 * h), (y0 - 3 * h, y0 + 4 * h)):
        rows = con.execute("SELECT text, x0, x1 FROM words WHERE doc_sha256=? AND page_no=? "
                           "AND (y0+y1)/2 BETWEEN ? AND ? AND (x1 <= ? OR x0 >= ?)",
                           (sha, page_no, lo, hi, bar["x"], bar["x"] + bar["w"])).fetchall()
        ratios = []
        for t, a, b in rows:
            t = (t or "").strip()
            if len(t) >= 3 and b > a:
                L = _length(f, t)
                if L:
                    ratios.append(100.0 * (b - a) / L)
        if len(ratios) >= 2 or (ratios and lo > y0 - h):
            est = statistics.median(ratios)
            if 6.0 <= est <= 60.0:
                return est, (f"size {est:.1f} px measured from {len(ratios)} visible word(s) "
                             f"(line fit is {cand.get('fit_quality') or 'unknown'}; fitted size {size:g} px not trusted)")
    return size, ""


def _gap_row(con, sha: str, page_no: int, idx: int):
    if "bar_gap" not in data._tables(con):
        return None
    return con.execute("SELECT status, font, size_px, baseline, left_pen, right_pen, gap_px FROM bar_gap "
                       "WHERE doc_sha256=? AND page_no=? AND idx=?", (sha, page_no, idx)).fetchone()


def placement(con, sha: str, page_no: int, idx: int, cand: dict, bar, size: float | None = None) -> dict:
    """{left_pen, baseline, method, note} for the gap of a cleared bar's candidate row."""
    g = _gap_row(con, sha, page_no, idx)
    same_spec = (g is not None and g["font"] == cand["font"] and g["size_px"] is not None
                 and cand["size_px"] is not None and abs(g["size_px"] - cand["size_px"]) < 1e-3)
    size = float(size or cand["size_px"] or 16.0)
    if (same_spec and g["status"] == "ok" and cand.get("gap_status") == "ok"
            and g["left_pen"] is not None and g["gap_px"] is not None and cand["gap_px"] is not None
            and abs(g["gap_px"] - cand["gap_px"]) <= GAP_MATCH_PX and g["baseline"] is not None):
        return {"left_pen": float(g["left_pen"]), "baseline": float(g["baseline"]), "method": "measured",
                "note": "Placed at the measured pens (gap table agrees with the candidate fit)."}
    left = bar["left_px"] if bar["left_px"] is not None else bar["x"]
    right = bar["right_px"] if bar["right_px"] is not None else bar["x"] + bar["w"]
    if cand.get("left_px") is not None:       # the generator's left pen, measured from the visible ink
        lp, how = float(cand["left_px"]), "text starts at the measured left pen"
    else:
        lp, how = (left + right) / 2 - float(cand["gap_px"] or 0) / 2, "gap centred on the bar"
    if same_spec and g["baseline"] is not None:
        base, bnote = float(g["baseline"]), "baseline from the gap table"
    else:
        bottom = bar["bottom_px"] if bar["bottom_px"] is not None else bar["y"] + bar["h"]
        base, bnote = float(bottom) - 0.21 * size, "baseline estimated from the bar's bottom edge"
    # The hidden text's ink lies under the bar, apart from an edge sliver (EDGE_SLACK_PX). If the drawn ink
    # would stick out further where the page shows nothing, the pen is wrong there: move it inside.
    f = _font(cand["font"] or "", size)
    if f is not None and cand.get("text_for_bounds"):
        t = cand["text_for_bounds"]
        core = t.strip()
        try:   # ink extent of the glyphs only (getbbox counts leading spaces as box, not ink)
            lead = f.getlength(t[:len(t) - len(t.lstrip())])
            cl, _, cr, _ = f.getbbox(core, anchor="ls") if core else (0, 0, 0, 0)
            l, r = lead + cl, lead + cr
        except (RuntimeError, ValueError, OSError):
            l = r = None
        if l is not None:
            bx0, bx1 = float(bar["x"]), float(bar["x"] + bar["w"])
            if lp + l < bx0 - EDGE_SLACK_PX:
                lp, how = bx0 - l, how + ", moved right so the ink starts at the bar's left edge"
            elif lp + r > bx1 + EDGE_SLACK_PX and (bx1 - r) >= bx0 - l - EDGE_SLACK_PX:
                lp, how = bx1 - r, how + ", moved left so the ink ends at the bar's right edge"
    return {"left_pen": lp, "baseline": base, "method": "centred",
            "note": f"Approximate: {how}; {bnote}."}


def _full_text(cand: dict, c: dict) -> str:
    """prefix/suffix: the spaces (or nothing) between the visible words and the hidden text."""
    return f"{cand['prefix']}{c.get('text') or ''}{cand['suffix']}"


def _place(con, sha: str, page_no: int, idx: int, cand: dict, bar, size: float, c: dict) -> dict:
    """Placement of one candidate: the same call for the panel info and the drawn PNG."""
    return placement(con, sha, page_no, idx, {**cand, "text_for_bounds": _full_text(cand, c)}, bar, size)


def _stored(cand: dict) -> dict:
    """The pipeline's own numbers for this bar (stored in bar_candidates), for the caption."""
    return {"font": cand.get("font"), "size_px": cand.get("size_px"), "left_px": cand.get("left_px"),
            "gap_px": cand.get("gap_px")}


PAGE_FILL_RGBA = (255, 247, 214, 240)   # on-page mode: the bar painted light, text drawn in dark ink
PAGE_TEXT_RGBA = (150, 18, 60, 255)


def overlay_png(con, sha: str, page_no: int, idx: int, rank: int, scale: int,
                on_page: bool = False, snap: bool = False) -> tuple[bytes, dict] | None:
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
    size, snote = draw_size(con, sha, page_no, bar, cand)
    font = _font(cand["font"] or "", size * scale)
    if font is None:
        return None
    gray = data._gray(con, sha, page_no)
    if gray is None:
        return None
    x0, y0, x1, y1 = data.crop_box(bar, gray.shape[1], gray.shape[0])
    full = _full_text(cand, c)
    pl = _place(con, sha, page_no, idx, cand, bar, size, c)
    pen0 = pl["left_pen"]
    sn = None
    if snap:
        from . import snap as snapmod
        sn = snapmod.snap(con, sha, page_no, bar, _font(cand["font"] or "", size), full,
                          pl["left_pen"], pl["baseline"], EDGE_SLACK_PX)
        if sn:
            pl = {**pl, "left_pen": pl["left_pen"] + sn["dx"], "baseline": pl["baseline"] + sn["dy"],
                  "note": pl["note"] + " " + sn["note"]}
    im = Image.fromarray(gray[y0:y1, x0:x1]).convert("RGBA")
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    if on_page:
        bx0, by0 = (bar["x"] - x0) * scale, (bar["y"] - y0) * scale
        dr.rectangle([bx0, by0, bx0 + bar["w"] * scale - 1, by0 + bar["h"] * scale - 1], fill=PAGE_FILL_RGBA)
    lx = (pl["left_pen"] - x0) * scale
    by = (pl["baseline"] - y0) * scale
    try:
        dr.text((lx, by), full, font=font, fill=PAGE_TEXT_RGBA if on_page else TEXT_RGBA, anchor="ls")
    except (RuntimeError, ValueError, OSError):
        return None
    if on_page:
        buf = io.BytesIO()
        layer.save(buf, "PNG")
        return buf.getvalue(), {"rank": rank, "crop_box": [x0, y0, x1, y1], "scale": scale,
                                "note": pl["note"], "snap": sn, "draw_size_px": round(size, 3),
                                "left_pen": round(pl["left_pen"], 3), "stored": _stored(cand)}
    gap = float(cand["gap_px"] or 0)
    for px in (pl["left_pen"], pl["left_pen"] + gap):
        sx = round((px - x0) * scale)
        for yy in range(0, im.height, 6):
            dr.line([(sx, yy), (sx, min(yy + 3, im.height - 1))], fill=PEN_RGBA, width=1)
    out = Image.alpha_composite(im, layer).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, "PNG")
    info = {"rank": rank, "method": pl["method"], "note": pl["note"] + (f" Drawn at {snote}." if snote else ""),
            "pillow_width_px": round((_length(font, full) or 0) / scale, 2), "gap_px": cand["gap_px"],
            "crop_box": [x0, y0, x1, y1], "scale": scale, "snap": sn,
            "draw_size_px": round(size, 3), "size_note": snote, "left_pen_placed": round(pen0, 3),
            "left_pen": round(pl["left_pen"], 3), "stored": _stored(cand)}
    return buf.getvalue(), info



def overlay_info(con, sha: str, page_no: int, idx: int, cand: dict) -> dict | None:
    """What the panel needs to flip through overlays of a cleared bar's candidates."""
    if cand is None or cand["status"] != "ok" or not cand["candidates"]:
        return None
    rec = data.bar_record(con, sha, page_no, idx)
    if rec is None or rec[1] not in data.CANDIDATE_OK:
        return None
    size, snote = draw_size(con, sha, page_no, rec[0], cand)
    font = _font(cand["font"] or "", size * WIDTH_SCALE)  # large: hinting ~ off
    if font is None:
        return {"available": False, "note": f"Font '{cand['font']}' is not installed in the viewer."}
    meta = data.page_meta(con, sha, page_no)
    widths, pens, notes, method = [], [], [], None
    for c in cand["candidates"]:
        w = _length(font, _full_text(cand, c))
        widths.append(None if w is None else round(w / WIDTH_SCALE, 2))
        pl = _place(con, sha, page_no, idx, cand, rec[0], size, c)   # same placement as overlay_png
        pens.append(round(pl["left_pen"], 3))
        notes.append(pl["note"])
        method = method or pl["method"]
    return {"available": True, "method": method, "note": notes[0] + (f" Drawn at {snote}." if snote else ""),
            "crop_box": data.crop_box(rec[0], meta["img_w"], meta["img_h"]), "pillow_widths": widths,
            "left_pens": pens, "notes": notes, "draw_size_px": round(size, 3), "size_note": snote,
            "stored": _stored(cand)}
