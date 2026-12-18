"""Gap model: pen positions of the visible text around each bar.

    uv run python -m gap.model        # needs data/render/corpus_fit.parquet and table bar_geometry

For a bar on a fitted text line:

    L  = pen after the advance of the last visible glyph left of the bar (no trailing space)
    R  = pen before the first visible glyph right of the bar
    gap_px = R - L = advance width of everything hidden between them (text + spaces + kerning)

Both pens are continuous layout positions (before the renderer's 1/4 px quantisation), known to
within the feasible origin interval of their run fits, so gap_unc = half of the two interval widths
(plus a penalty when a run is not an exact fit). Hidden-text width under the space hypotheses
(spaces on both sides / left only / none) subtracts the known space advances and known kerning;
the unknown kerning between a space and the hidden first/last glyph is given as a range.

Bar <-> text relation (lead = bar.x0 - L, trail = R - bar.x1) tells whether the spaces next to the
bar are visible or covered, and the bar's padding beyond the hidden pens. Bars at a line end get
bounds from the paragraph's wrap width; bars at a line start use the block's left margin.

Geometry only: nothing here proposes or scores text for the hidden span.
"""
from __future__ import annotations

import argparse
import json
import math
import string
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from render.autofit import DB, FONTS, connect, spec_for, text_width

METHOD = "gap-v1"
OUT = Path("data/gap")

SCHEMA = """
CREATE TABLE IF NOT EXISTS bar_gap (
    doc_sha256 TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,                -- bars.idx
    status TEXT,                         -- ok | line_start | line_end | no_line | multi_line | unfit
    font TEXT, size_px REAL, baseline INTEGER,
    left_source TEXT, right_source TEXT, -- run | margin | wrap | none
    left_pen REAL, right_pen REAL,       -- continuous pens (px)
    left_pen_unc REAL, right_pen_unc REAL,
    gap_px REAL, gap_unc REAL,           -- R - L and its half-width uncertainty
    space_px REAL,
    kern_left_space REAL,                -- known kerning last-visible-glyph -> space
    kern_space_right REAL,               -- known kerning space -> first-visible-glyph
    kern_unknown_lo REAL, kern_unknown_hi REAL,  -- range of kerning space<->hidden glyphs (both sides)
    hidden_w_both_spaces REAL,           -- gap - known spaces/kerning, if a space on each side
    hidden_w_left_space REAL,            -- if only the left space (e.g. bar followed by punctuation)
    hidden_w_no_spaces REAL,
    likely_spaces TEXT,                  -- both | left | right | none | unknown (from bar edges)
    lead_px REAL, trail_px REAL,         -- bar.x0 - L, R - bar.x1
    pad_left_px REAL, pad_right_px REAL, -- bar beyond the hidden pens under likely_spaces
    top_above_base REAL, bottom_below_base REAL, asc_px REAL, desc_px REAL,
    wrap_end_lo REAL, wrap_end_hi REAL,  -- line-end bars: bounds on the hidden text's end pen
    hidden_w_wrap_lo REAL, hidden_w_wrap_hi REAL,  -- same as widths from L + space
    unexplained_ink INTEGER,             -- dark pixels between the pens and the bar not explained by the fit
    left_quality TEXT, right_quality TEXT,
    flags TEXT,
    method TEXT, updated_at REAL,
    PRIMARY KEY (doc_sha256, page_no, idx)
);
"""
COLS = ["doc_sha256", "page_no", "idx", "status", "font", "size_px", "baseline", "left_source", "right_source",
        "left_pen", "right_pen", "left_pen_unc", "right_pen_unc", "gap_px", "gap_unc", "space_px",
        "kern_left_space", "kern_space_right", "kern_unknown_lo", "kern_unknown_hi", "hidden_w_both_spaces",
        "hidden_w_left_space", "hidden_w_no_spaces", "likely_spaces", "lead_px", "trail_px", "pad_left_px",
        "pad_right_px", "top_above_base", "bottom_below_base", "asc_px", "desc_px", "wrap_end_lo", "wrap_end_hi",
        "hidden_w_wrap_lo", "hidden_w_wrap_hi", "unexplained_ink", "left_quality", "right_quality", "flags",
        "method", "updated_at"]

QUALITY_PENALTY = {"exact": 0.0, "good": 0.25, "fair": 1.0, "poor": 3.0}
HIDDEN_CHARS = string.ascii_letters + string.digits + ".,;:'\"-()@&/"


@lru_cache(maxsize=256)
def kern(spec, a: str, b: str) -> float:
    return text_width(spec, a + b) - text_width(spec, a) - text_width(spec, b)


@lru_cache(maxsize=64)
def space_kern_range(spec) -> tuple[float, float, float, float]:
    """Range of kerning ' '->c and c->' ' over plausible hidden glyphs c."""
    after = [kern(spec, " ", c) for c in HIDDEN_CHARS]
    before = [kern(spec, c, " ") for c in HIDDEN_CHARS]
    return min(after), max(after), min(before), max(before)


@lru_cache(maxsize=64)
def font_vmetrics(path: str, size: float) -> tuple[float, float]:
    """(ascent, descent) in px from hhea, as PDF text extraction / redaction quads use."""
    import freetype
    f = freetype.Face(path)
    return f.ascender / f.units_per_EM * size, -f.descender / f.units_per_EM * size


# --------------------------------------------------------------------------- core
def run_entries(runs) -> list[dict]:
    """Normalise autofit rows (DataFrame rows or dicts) for one page."""
    out = []
    for r in runs:
        r = dict(r)
        ws = json.loads(r["words_json"]) if isinstance(r["words_json"], str) else r["words_json"]
        r["words"] = ws
        r["pen_start"] = ws[0]["pen0"]
        r["pen_end"] = ws[-1]["pen1"]
        r["first_char"] = ws[0]["text"][:1]
        r["last_char"] = ws[-1]["text"][-1:]
        r["iv"] = float(r["x_hi"]) - float(r["x_lo"])
        out.append(r)
    return out


def block_margins(runs: list[dict]) -> dict:
    """Left margins (x of runs starting lines) and wrap-width bounds per (font, size)."""
    by_spec: dict = {}
    for r in runs:
        by_spec.setdefault((r["font"], r["size_px"]), []).append(r)
    res = {}
    for k, rs in by_spec.items():
        starts = sorted(r["pen_start"] for r in rs)
        # most common left margin (+-1.5 px)
        best, bestn = None, 0
        for s in starts:
            n = sum(1 for t in starts if abs(t - s) <= 1.5)
            if n > bestn:
                best, bestn = s, n
        res[k] = {"left_margin": best, "n_margin": bestn}
    return res


def wrap_bounds(runs: list[dict], spec_key, margin: float, size: float) -> tuple[float | None, float | None]:
    """Wrap width W of a paragraph block: W >= every line end; W < line end + space + next line's
    first word (that word did not fit). Lines are consecutive baselines starting at the margin."""
    rs = [r for r in runs if (r["font"], r["size_px"]) == spec_key]
    lines: dict[int, list[dict]] = {}
    for r in rs:
        lines.setdefault(int(r["baseline"]), []).append(r)
    bases = sorted(lines)
    if len(bases) < 3:
        return None, None
    pitch = float(np.median(np.diff(bases)))
    if not (1.0 * size <= pitch <= 1.6 * size):
        return None, None
    spec = spec_for(spec_key[0], spec_key[1])
    sp = text_width(spec, " ")
    lo, hi = -math.inf, math.inf
    for b0, b1 in zip(bases, bases[1:]):
        if abs((b1 - b0) - pitch) > 1:
            continue
        cur = max(lines[b0], key=lambda r: r["pen_end"])
        nxt = min(lines[b1], key=lambda r: r["pen_start"])
        if abs(nxt["pen_start"] - margin) > 1.5:
            continue
        lo = max(lo, cur["pen_end"])
        w_next = nxt["words"][0]["pen1"] - nxt["words"][0]["pen0"]
        hi = min(hi, cur["pen_end"] + sp + w_next)
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return None, None
    return lo, hi


def gap_for_bar(bar: dict, geom: dict, runs: list[dict], gray: np.ndarray | None = None,
                mask: np.ndarray | None = None, margins: dict | None = None,
                relation: dict | None = None) -> dict:
    """bar: ingest bar row (idx, x, y, w, h); geom: bar_geometry row (x0, x1, y0, y1)."""
    x0, x1, y0, y1 = geom["x0"], geom["x1"], geom["y0"], geom["y1"]
    out = {c: None for c in COLS}
    out.update(idx=bar["idx"], flags=[], unexplained_ink=0)
    bh = y1 - y0
    # runs on the bar's line: the bar overlaps the x-height..baseline band of the run
    cands = []
    for r in runs:
        b, s = int(r["baseline"]), float(r["size_px"])
        band0, band1 = b - 0.65 * s, b + 0.1 * s
        ov = min(y1, band1) - max(y0, band0)
        if ov >= 0.5 * (band1 - band0) and bh < 2.2 * s:
            cands.append(r)
    if not cands:
        out["status"] = "multi_line" if bh >= 2.2 * 16 else "no_line"
        return out
    left = [r for r in cands if r["pen_end"] <= x0 + 1.5 and x0 - r["pen_end"] < 3 * r["size_px"]]
    right = [r for r in cands if r["pen_start"] >= x1 - 1.5 and r["pen_start"] - x1 < 3 * r["size_px"]]
    lr = max(left, key=lambda r: r["pen_end"]) if left else None
    rr = min(right, key=lambda r: r["pen_start"]) if right else None
    ref = lr or rr or min(cands, key=lambda r: min(abs(r["pen_end"] - x0), abs(r["pen_start"] - x1)))
    if lr and rr and ((lr["font"], lr["size_px"]) != (rr["font"], rr["size_px"]) or lr["baseline"] != rr["baseline"]):
        out["flags"].append("spec_or_baseline_mismatch")
        # keep the side that is closer to an exact fit as the reference
        ref = lr if QUALITY_PENALTY[lr["quality"]] <= QUALITY_PENALTY[rr["quality"]] else rr
    font, size, base = ref["font"], float(ref["size_px"]), int(ref["baseline"])
    spec = spec_for(font, size)
    sp = text_width(spec, " ")
    asc, desc = font_vmetrics(FONTS[font], size)
    out.update(font=font, size_px=size, baseline=base, space_px=round(sp, 4), asc_px=round(asc, 3),
               desc_px=round(desc, 3), top_above_base=round(base - y0, 3), bottom_below_base=round(y1 - base, 3))
    kr = space_kern_range(spec)
    out["kern_unknown_lo"], out["kern_unknown_hi"] = round(kr[0] + kr[2], 4), round(kr[1] + kr[3], 4)

    L = R = None
    if lr:
        L = lr["pen_end"]
        out["left_char"] = lr["last_char"]
        out.update(left_source="run", left_pen=round(L, 4), left_quality=lr["quality"],
                   left_pen_unc=round(lr["iv"] / 2 + QUALITY_PENALTY[lr["quality"]], 4),
                   kern_left_space=round(kern(spec, lr["last_char"], " "), 4))
    elif margins and (font, size) in margins and margins[(font, size)]["left_margin"] is not None \
            and abs(x0 - margins[(font, size)]["left_margin"]) <= 3.0:
        L = margins[(font, size)]["left_margin"]
        out.update(left_source="margin", left_pen=round(L, 4), left_pen_unc=0.5, kern_left_space=0.0)
        out["flags"].append("line_start")
    else:
        out["left_source"] = "none"
    if rr:
        R = rr["pen_start"]
        out.update(right_source="run", right_pen=round(R, 4), right_quality=rr["quality"],
                   right_pen_unc=round(rr["iv"] / 2 + QUALITY_PENALTY[rr["quality"]], 4),
                   kern_space_right=round(kern(spec, " ", rr["first_char"]), 4))
    else:
        out["right_source"] = "none"

    if L is not None:
        out["lead_px"] = round(x0 - L, 4)
    if R is not None:
        out["trail_px"] = round(R - x1, 4)

    # unexplained dark ink between the pens and the bar (e.g. OCR dropped a visible word)
    if gray is not None:
        yb0, yb1 = max(0, int(base - 0.75 * size)), min(gray.shape[0], int(base + 0.25 * size) + 1)
        n_ink = 0
        for a, b in ((L, x0), (x1, R)):
            if a is None or b is None:
                continue
            ca, cb = int(math.ceil(a + 0.5)), int(math.floor(b - 1))
            if cb > ca:
                sub = gray[yb0:yb1, ca:cb] < 128
                if mask is not None:
                    sub &= ~mask[yb0:yb1, ca:cb]
                n_ink += int(sub.sum())
        out["unexplained_ink"] = n_ink
        if n_ink > 3:
            out["flags"].append("unexplained_ink")

    if L is not None and R is not None:
        gap = R - L
        unc = (out["left_pen_unc"] or 0) + (out["right_pen_unc"] or 0)
        kls, ksr = out["kern_left_space"] or 0.0, out["kern_space_right"] or 0.0
        out.update(status="ok" if out["left_source"] == "run" else "line_start",
                   gap_px=round(gap, 4), gap_unc=round(unc, 4),
                   hidden_w_both_spaces=round(gap - 2 * sp - kls - ksr, 4),
                   hidden_w_left_space=round(gap - sp - kls, 4),
                   hidden_w_no_spaces=round(gap, 4))
    elif L is not None:
        out["status"] = "line_end"
    elif R is not None:
        out["status"] = "line_start"
    else:
        out["status"] = "unfit"

    # which spaces the bar leaves visible (relation learned in synthetic + corpus analysis)
    rel = relation or {"space_visible_lead": sp, "tol": 1.25}
    tol = rel.get("tol", 1.25)

    def side(v):
        if v is None:
            return None
        if abs(v - sp) <= tol:
            return "visible"
        if abs(v) <= tol:
            return "covered_or_absent"
        return "other"

    ls, rs_ = side(out["lead_px"]), side(out["trail_px"])
    if ls == "visible" and rs_ == "visible":
        out["likely_spaces"] = "both"
    elif ls == "visible" and rs_ == "covered_or_absent":
        out["likely_spaces"] = "left"
    elif ls == "covered_or_absent" and rs_ == "visible":
        out["likely_spaces"] = "right"
    elif ls == "covered_or_absent" and rs_ == "covered_or_absent":
        out["likely_spaces"] = "none"
    else:
        out["likely_spaces"] = "unknown"
    # padding of the bar beyond the hidden text's pens, assuming spaces next to the bar are visible
    # when the lead/trail says so (a positive pad = bar extends past the hidden pen)
    if L is not None:
        hs = L + (sp + (out["kern_left_space"] or 0) if ls == "visible" else 0.0)
        out["pad_left_px"] = round(hs - x0, 4)
    if R is not None:
        he = R - (sp + (out["kern_space_right"] or 0) if rs_ == "visible" else 0.0)
        out["pad_right_px"] = round(x1 - he, 4)

    # line-end bars: wrap-width bounds on where the hidden text ends
    if out["status"] == "line_end" and margins and (font, size) in margins:
        m = margins[(font, size)]["left_margin"]
        if m is not None:
            lo, hi = wrap_bounds(runs, (font, size), m, size)
            if lo is not None:
                # hidden end <= W (it fit); W in [lo, hi): the hidden end is < hi. Lower bound on the
                # hidden end only if the next line starts at the margin (the next word did not fit).
                out["wrap_end_lo"] = round(max(x1 - 2.0, L), 3)  # the bar itself is a lower bound
                out["wrap_end_hi"] = round(hi, 3)
                start = L + sp + (out["kern_left_space"] or 0)
                out["hidden_w_wrap_lo"] = round(out["wrap_end_lo"] - start, 3)
                out["hidden_w_wrap_hi"] = round(hi - start, 3)
                out["flags"].append("wrap_bound")
    return out


# --------------------------------------------------------------------------- corpus driver
def run(db=DB, fit_path=Path("data/render/corpus_fit.parquet")) -> dict:
    import pandas as pd

    from render.autofit import load_db_page
    from render.fit import bar_mask

    df = pd.read_parquet(fit_path)
    con = connect(db, readonly=False)
    con.executescript(SCHEMA)
    geoms = {(s, p, i): dict(x0=a, x1=b, y0=c, y1=d) for s, p, i, a, b, c, d in con.execute(
        "SELECT doc_sha256, page_no, idx, x0, x1, y0, y1 FROM bar_geometry")}
    t0 = time.time()
    allrows = []
    for (sha, pno), g in df.groupby(["sha", "page"]):
        bars = con.execute("SELECT idx, x, y, w, h, line_id FROM bars WHERE doc_sha256=? AND page_no=?",
                           (sha, int(pno))).fetchall()
        if not bars:
            continue
        page = load_db_page(con, sha, int(pno))
        mask = bar_mask(page.gray)
        runs = run_entries(g.to_dict("records"))
        margins = block_margins(runs)
        rows = []
        for idx, x, y, w, h, lid in bars:
            geom = geoms.get((sha, int(pno), idx))
            if geom is None:
                continue
            r = gap_for_bar(dict(idx=idx, x=x, y=y, w=w, h=h), geom, runs, page.gray, mask, margins)
            r.update(doc_sha256=sha, page_no=int(pno), method=METHOD, updated_at=time.time())
            r["flags"] = json.dumps(r["flags"])
            rows.append(tuple(r[c] for c in COLS))
            allrows.append(r)
        with con:
            con.executemany(f"INSERT OR REPLACE INTO bar_gap VALUES ({','.join('?' * len(COLS))})", rows)
    con.close()
    return summarize(allrows, time.time() - t0)


def summarize(rows: list[dict], secs: float = 0.0) -> dict:
    import collections
    st = collections.Counter(r["status"] for r in rows)
    ok = [r for r in rows if r["status"] == "ok" and r["gap_unc"] is not None]
    clean = [r for r in ok if r["unexplained_ink"] == 0 and r["left_quality"] in ("exact", "good")
             and r["right_quality"] in ("exact", "good")]
    s = {"bars": len(rows), "status": dict(st), "secs": round(secs, 1), "ok_clean": len(clean)}
    if clean:
        u = np.array([r["gap_unc"] for r in clean])
        s["gap_unc_clean"] = {"median": float(np.median(u)), "p90": float(np.percentile(u, 90)),
                              "share_le_0.25": float((u <= 0.25).mean()), "share_le_0.5": float((u <= 0.5).mean()),
                              "share_le_1": float((u <= 1).mean())}
        s["likely_spaces"] = dict(collections.Counter(r["likely_spaces"] for r in clean))
        lead = np.array([r["lead_px"] - r["space_px"] for r in clean])
        trail = np.array([r["trail_px"] - r["space_px"] for r in clean])
        s["lead_minus_space"] = _hist(lead)
        s["trail_minus_space"] = _hist(trail)
        s["top_minus_asc"] = _hist(np.array([r["top_above_base"] - r["asc_px"] for r in clean]))
        s["bottom_minus_desc"] = _hist(np.array([r["bottom_below_base"] - r["desc_px"] for r in clean]))
    if ok:
        u = np.array([r["gap_unc"] for r in ok])
        s["gap_unc_all_ok"] = {"median": float(np.median(u)), "p90": float(np.percentile(u, 90))}
    s["flags"] = dict(collections.Counter(f for r in rows for f in (json.loads(r["flags"]) if isinstance(r["flags"], str) else r["flags"])))
    return s


def _hist(v: np.ndarray) -> dict:
    if v.size == 0:
        return {}
    return {"n": int(v.size), "median": round(float(np.median(v)), 3), "p10": round(float(np.percentile(v, 10)), 3),
            "p90": round(float(np.percentile(v, 90)), 3),
            "share_abs_le_0.5": round(float((np.abs(v) <= 0.5).mean()), 3),
            "hist_1px": {str(int(k)): int(c) for k, c in zip(*np.unique(np.floor(v), return_counts=True))}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m gap.model")
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--fit", default="data/render/corpus_fit.parquet")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    s = run(a.db, Path(a.fit))
    (OUT / "bar_gap_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
