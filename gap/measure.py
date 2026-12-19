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

    def margin_near(self, x: float, exclude: set) -> float | None:
        """Fitted pen of line-initial words that start near x on other lines (block left margin)."""
        pf = self.ensure_fitter()
        firsts = []
        for lid, ws in self.by_line.items():
            if lid in exclude or not ws:
                continue
            ws = sorted(ws, key=lambda w: w.x0)
            for j, w in enumerate(ws):
                # a column start: line start, or a word after a wide (tab-like) gap
                if abs(w.x0 - x) <= 4 and len(w.text) >= 2 and (j == 0 or w.x0 - ws[j - 1].x1 > 6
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
    sig_l = (g["left_pen_unc"] or 0) / 2 if L is not None else None
    sig_r = (g["right_pen_unc"] or 0) / 2 if R is not None else None
    size = g["size_px"] or 16.0
    sp = g["space_px"] or text_width(spec_for("times", size), " ")
    prefix = None
    if L is not None and g["lead_px"] is not None and (g.get("left_char") == ":" or g["lead_px"] > sp + 2):
        # the bar may start a column (e.g. a header value after its label): other lines have a
        # column start at the bar, then the gap starts at that column, not after a space
        m = st.margin_near(geom["x0"], set(lids))
        if m is not None and L + 2 <= m <= geom["x0"] + 3:
            L, sig_l, prefix = m, 0.1, ""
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
            "space_px": sp, "font": g.get("font"), "size_px": g.get("size_px")}
    if prefix is not None:
        out["prefix"] = prefix
    return out
