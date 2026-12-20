"""Gap estimator for bench.run (and any caller holding an ingest PageData).

    uv run python -m bench.run --gap gap.measure:estimate

estimate(page, bar) fits the visible text on the bar's line with render.autofit (OCR words as
the text hypothesis), fits the bar's exact rectangle (gap.bars), and returns the pens around it:

    left_px   pen after the last visible glyph left of the bar (line start: the block margin, or the
              bar edge corrected by the typical padding)
    right_px  pen before the first visible glyph right of the bar (line end: bar edge corrected)
    width_px  right_px - left_px
    sigma_px  1-sigma: from the fits' feasible origin intervals for closed gaps, larger when an end
              is inferred from the bar edge

Pages and lines are cached per PageData object, so many bars on one page cost one fit per line.
Geometry only.
"""
from __future__ import annotations

import json
import math

import numpy as np

from gap.bars import fit_bar
from gap.model import gap_for_bar, run_entries
from render.autofit import DBPage, OWord, PageFitter, text_width, spec_for

# Open-ended gaps: bar edge -> hidden pen. Bars extend past the hidden text's pens by this much on
# average (positive = bar wider than the text). Learned from the bench dev split (gap.measure
# --learn) and the corpus closed gaps (gap/model.py summary); see data/gap/padding.json.
PAD_OPEN = {"left": 0.0, "right": 0.0, "sigma": 1.0}
# 1-sigma of a right pen inferred by mirroring the measured left padding (no visible text on the right).
# Padding is not always symmetric; tuned on the bench DEV split so 2 sigma covers ~92% of those residuals.
SIG_MIRROR = 1.0
_LEARNED = None

_cache: dict = {}


def _learned() -> dict:
    global _LEARNED
    if _LEARNED is None:
        from pathlib import Path
        p = Path("data/gap/padding.json")
        _LEARNED = dict(PAD_OPEN)
        if p.exists():
            try:
                _LEARNED.update(json.loads(p.read_text()).get("open_pad", {}))
            except Exception:  # noqa: BLE001
                pass
    return _LEARNED


class PageState:
    def __init__(self, page):
        words = [OWord(w.idx, w.text, w.x0, w.y0, w.x1, w.y1, w.line_id) for w in page.words]
        self.page = DBPage("", "", page.page_no, page.gray, words, [], getattr(page, "colorspace", ""))
        self._bars = None
        self.fitter = None
        self.lines: dict[int, list[dict]] = {}
        self.by_line: dict[int, list[OWord]] = {}
        for w in words:
            self.by_line.setdefault(w.line_id, []).append(w)

    def ensure_fitter(self):
        if self.fitter is None:
            from ingest.bars import detect_bars
            bars = detect_bars(self.page.gray)
            self.page.bars = [dict(idx=i, x=b.x, y=b.y, w=b.w, h=b.h, line_id=None) for i, b in enumerate(bars)]
            self.fitter = PageFitter(self.page)
        return self.fitter

    def runs_for(self, lids) -> list[dict]:
        pf = self.ensure_fitter()
        out = []
        for lid in lids:
            if lid not in self.lines:
                try:
                    self.lines[lid] = pf.fit_line(self.by_line.get(lid, []))
                except Exception:  # noqa: BLE001
                    self.lines[lid] = []
            out += self.lines[lid]
        return out

    def word_gap(self, lid) -> float:
        """Median ink gap between neighbouring words on a line (justified lines stretch it); 0 if unknown."""
        ws = sorted(self.by_line.get(lid, []), key=lambda w: w.x0)
        g = [b.x0 - a.x1 for a, b in zip(ws, ws[1:]) if 0 < b.x0 - a.x1 < 30]
        return float(np.median(g)) if len(g) >= 2 else 0.0

    def margin_near(self, x: float, exclude: set) -> float | None:
        """Fitted pen of line-initial words that start near x on other lines (block left margin)."""
        pf = self.ensure_fitter()
        firsts = []
        for lid, ws in self.by_line.items():
            if lid in exclude or not ws:
                continue
            ws = sorted(ws, key=lambda w: w.x0)
            tab = max(6.0, 2.0 * self.word_gap(lid))     # tab-like: well beyond this line's own spaces
            for j, w in enumerate(ws):
                # a column start: line start, or a word after a wide (tab-like) gap
                if abs(w.x0 - x) <= 4 and len(w.text) >= 2 and (j == 0 or w.x0 - ws[j - 1].x1 > tab
                                                                   or ws[j - 1].text.endswith(":")):
                    firsts.append((lid, w))
        pens = []
        for lid, w in firsts[:4]:
            ws = sorted(pf.visible_words(self.by_line[lid]), key=lambda v: v.x0)
            j = next((k for k, v in enumerate(ws) if v.idx == w.idx), None)
            if j is None:
                continue
            spec, _ = pf.line_spec(ws[j:j + 3])
            f = pf.fit_word(ws, j, spec)
            if f.mae_ink <= 6:
                pens.append(f.x)
        if not pens:
            return None
        pens = np.array(pens)
        med = float(np.median(pens))
        return med if np.all(np.abs(pens - med) <= 1.0) else None


def _lines_for_bar(st: PageState, bar: dict) -> list[int]:
    y0, y1 = bar["y"], bar["y"] + bar["h"]
    lids = []
    if bar.get("line_id") is not None and not (isinstance(bar["line_id"], float) and math.isnan(bar["line_id"])):
        lids.append(int(bar["line_id"]))
    for lid, ws in st.by_line.items():
        cy = np.median([(w.y0 + w.y1) / 2 for w in ws])
        if y0 - 4 <= cy <= y1 + 4 and lid not in lids:
            lids.append(lid)
    return lids


def left_padding(bar_x0: float, left_pen: float, space_px: float, no_space: bool,
                 kern_space: float = 0.0) -> float | None:
    """How far the bar extends left of the hidden text's first pen (positive = wider than the text).

    left_pen is the pen after the visible text (or the margin/column start when no_space). Whether
    a space separates visible and hidden text is decided by the TEXT (no_space: column start, or
    the visible text ends with an opening bracket/quote/@), not by the bar edge: a bar padded by
    more than half a space would otherwise be read as covering the space. Only when the space
    reading gives an impossible padding is the no-space reading tried. None when neither fits.
    """
    lead = bar_x0 - left_pen
    if no_space:
        pad = -lead
    else:
        pad = space_px + kern_space - lead
        if not (-0.75 <= pad <= 3.5) and -0.75 <= -lead <= 3.5:
            pad = -lead          # the bar covers the space (or there is none)
    return pad if -0.75 <= pad <= 3.5 else None


OPEN_PUNCT = "<([{\"'\u201c\u2018"
CLOSE_PUNCT = ">)]}\"'\u201d\u2019,.;:"


def _glyph_render(ch: str, spec, x: float, base: int):
    from render.engine import ENGINES
    return ENGINES["freetype"].render_line(ch, spec, (x, base))


def absorb_punct(gray: np.ndarray, pen: float, edge: float, side: str, spec, base: int, size: float,
                 sp: float, tol: float = 0.8, max_mae: float = 28.0) -> tuple[float, str] | None:
    """Ink between a visible pen and the bar edge that OCR did not read (typically '<' in
    'Name <[bar]>'): if one punctuation glyph, with or without a space, explains it (column extent
    within tol px AND the rendered glyph matches the pixels: mean abs gray error over the window's
    ink <= max_mae), return (new pen, glyph); the new pen is past the glyph (left side) or before it
    (right side)."""
    y0, y1 = max(0, int(base - 0.85 * size)), min(gray.shape[0], int(base + 0.3 * size) + 1)
    a, b = (pen + 0.5, edge - 1.0) if side == "left" else (edge + 1.0, pen - 0.5)
    ca, cb = int(math.ceil(a)), int(math.floor(b))
    if cb - ca < 2:
        return None
    obs = gray[y0:y1, ca:cb].astype(np.float64)
    ink = np.flatnonzero((obs < 128).any(axis=0))
    if not len(ink):
        return None
    xl, xr = ca + float(ink[0]), ca + float(ink[-1]) + 1
    touch = (xr >= cb - 0.5) if side == "left" else (xl <= ca + 0.5)
    best = None
    for ch in (OPEN_PUNCT if side == "left" else CLOSE_PUNCT):
        adv = text_width(spec, ch)
        for gap_sp in (sp, 0.0):
            p0 = pen + gap_sp if side == "left" else pen - gap_sp - adv
            r = _glyph_render(ch, spec, p0, base)
            cols = np.flatnonzero(r.coverage.max(axis=0) >= 0.5)
            if not len(cols):
                continue
            e0, e1 = r.left + float(cols[0]), r.left + float(cols[-1]) + 1
            if side == "left":      # ink cut at the window's bar side: the glyph touches the bar
                far, near = abs(e0 - xl), (abs(e1 - xr) if not touch else (0.0 if xr - tol <= e1 <= edge + 1.5 else 99.0))
            else:
                far, near = abs(e1 - xr), (abs(e0 - xl) if not touch else (0.0 if edge - 1.5 <= e0 <= xl + tol else 99.0))
            if max(far, near) > tol:
                continue
            pred = np.zeros_like(obs)                       # coverage of the glyph in the window
            h, w = r.coverage.shape
            ys0, xs0 = max(r.top, y0), max(r.left, ca)
            ys1, xs1 = min(r.top + h, y1), min(r.left + w, cb)
            if ys1 > ys0 and xs1 > xs0:
                pred[ys0 - y0:ys1 - y0, xs0 - ca:xs1 - ca] = r.coverage[ys0 - r.top:ys1 - r.top, xs0 - r.left:xs1 - r.left]
            pg = 255.0 * (1.0 - pred)
            m = (pg < 200) | (obs < 200)
            mae = float(np.abs(pg - obs)[m].mean()) if m.any() else 255.0
            if mae <= max_mae and (best is None or mae < best[0]):
                best = (mae, p0 + adv if side == "left" else p0, ch)
    return (best[1], best[2]) if best else None


JUST_MIN_PX = 0.75     # line space this much above the font's own space: a stretched (justified) line
JUST_MAX_SD = 0.6      # ... with spaces this consistent (justification stretches every space equally)


def line_space(runs: list[dict], sp: float) -> tuple[float, float] | None:
    """(median, sd) of the pen-to-pen spaces between neighbouring well-fitted runs on one line, from at
    least 3 spaces; None when unknown. Justified lines stretch every space beyond the font's own."""
    rs = sorted(runs, key=lambda r: r["pen_start"])
    gaps = [b["pen_start"] - a["pen_end"] for a, b in zip(rs, rs[1:])
            if a.get("quality") in ("exact", "good") and b.get("quality") in ("exact", "good")
            and a.get("baseline") == b.get("baseline") and 0 < b["pen_start"] - a["pen_end"] < 3 * sp]
    if len(gaps) < 3:
        return None
    return float(np.median(gaps)), float(np.std(gaps))


def estimate(page, bar: dict) -> dict | None:
    key = id(page)
    st = _cache.get(key)
    if st is None or st.page.gray is not page.gray:
        if len(_cache) > 400:
            _cache.clear()
        st = _cache[key] = PageState(page)
    x, y, w, h = int(bar["x"]), int(bar["y"]), int(bar["w"]), int(bar["h"])
    geom = fit_bar(st.page.gray, x, y, w, h, int(bar.get("n_parts") or 1))
    lids = _lines_for_bar(st, bar)
    runs = run_entries(st.runs_for(lids)) if lids else []
    st.ensure_fitter()
    g = gap_for_bar(dict(idx=bar.get("idx", 0), x=x, y=y, w=w, h=h), geom, runs, st.page.gray, st.fitter.mask, None)
    pad = _learned()
    L = g["left_pen"]
    R = g["right_pen"]
    absorbed = {}
    if (g.get("unexplained_ink") or 0) > 3 and g.get("font") and g.get("baseline") is not None:
        # punctuation the OCR dropped between the visible text and the bar ('Name <[bar]>')
        spec_g, size_g, base_g = spec_for(g["font"], float(g["size_px"])), float(g["size_px"]), int(g["baseline"])
        sp_g = g["space_px"] or text_width(spec_g, " ")
        if L is not None and g["lead_px"] is not None and g["lead_px"] > 1.5:
            hit = absorb_punct(st.page.gray, L, geom["x0"], "left", spec_g, base_g, size_g, sp_g)
            if hit:
                L, absorbed["left"] = hit
                g = {**g, "left_char": hit[1], "lead_px": geom["x0"] - L}
        if R is not None and g.get("trail_px") is not None and g["trail_px"] > 1.5:
            hit = absorb_punct(st.page.gray, R, geom["x1"], "right", spec_g, base_g, size_g, sp_g)
            if hit:
                R, absorbed["right"] = hit
    sig_l = (g["left_pen_unc"] or 0) / 2 if L is not None else None
    sig_r = (g["right_pen_unc"] or 0) / 2 if R is not None else None
    size = g["size_px"] or 16.0
    sp = g["space_px"] or text_width(spec_for("times", size), " ")
    prefix = "" if "left" in absorbed else None   # hidden text follows the absorbed glyph directly
    line_sp = max([st.word_gap(l) for l in lids] or [0.0])   # ink gap: space plus side bearings
    if L is not None and g["lead_px"] is not None and (g.get("left_char") == ":" or g["lead_px"] > max(sp, line_sp) + 2):
        # the bar may start a column (e.g. a header value after its label): other lines have a
        # column start at the bar, then the gap starts at that column, not after a space
        m = st.margin_near(geom["x0"], set(lids))
        if m is not None and L + 2 <= m <= geom["x0"] + 3:
            L, sig_l, prefix = m, 0.1, ""
    # justified line: the blank between the visible text and the bar is the line's stretched space,
    # not the font's own; take it out of the gap at its measured width
    suffix = "suffix_from_default"
    justified_right = False
    js = line_space(runs, sp)
    if js is not None and js[0] > sp + JUST_MIN_PX and js[1] <= JUST_MAX_SD:
        ls, lsd = js
        lc = g.get("left_char") or ""
        if L is not None and prefix is None and lc and lc not in "<\"'(\u201c\u2018[":
            L, sig_l, prefix = L + ls, math.sqrt((sig_l or 0) ** 2 + lsd ** 2 + 0.1 ** 2), ""
        rrun = next((r for r in runs if R is not None and abs(r["pen_start"] - R) < 1e-3), None)   # gap.model rounds pens to 4 dp
        rc = (rrun or {}).get("text", "")[:1]
        if R is not None and "right" not in absorbed and rc and rc not in ">\"')\u201d\u2019],.;:?!":
            R, sig_r, suffix = R - ls, math.sqrt((sig_r or 0) ** 2 + lsd ** 2 + 0.1 ** 2), ""
            justified_right = True
    left_known = L is not None
    if L is None:
        m = st.margin_near(geom["x0"], set(lids))
        if m is not None and abs(m - geom["x0"]) <= 3:
            L, sig_l, prefix, left_known = m, 0.1, "", True
        else:
            L, sig_l = geom["x0"] + pad["left"], pad["sigma"]
    if R is None:
        lc = g.get("left_char") or ""
        no_space = prefix == "" or (lc != "" and lc in "<\"'([\u201c\u2018@/")
        pad_l = left_padding(geom["x0"], L, sp, no_space,
                             0.0 if prefix == "" else (g.get("kern_left_space") or 0.0)) if left_known else None
        if pad_l is not None:
            # bars are drawn with the same padding on both sides (corpus: none on either side)
            R, sig_r = geom["x1"] - pad_l, SIG_MIRROR
        else:
            R, sig_r = geom["x1"] - pad["right"], pad["sigma"]
    sigma = math.sqrt(sig_l ** 2 + sig_r ** 2) + 0.05
    out = {"left_px": L, "right_px": R if g["right_pen"] is not None else None,
            "width_px": R - L, "sigma_px": sigma, "status": g["status"], "likely_spaces": g["likely_spaces"],
            "space_px": sp, "font": g.get("font"), "size_px": g.get("size_px"),
            # autofit quality (exact | good | fair | poor | None) of the visible runs that gave the pens
            "left_quality": g.get("left_quality"), "right_quality": g.get("right_quality")}
    if absorbed:
        out["absorbed"] = absorbed
        if "right" in absorbed:
            out["suffix"] = ""
    if prefix is not None:
        out["prefix"] = prefix
    if suffix == "":
        out["suffix"] = ""
        out["justified_right"] = justified_right
    return out
