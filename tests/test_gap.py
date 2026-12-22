"""Phase 2 gap / bar geometry checks (run: uv run pytest tests/test_gap.py).

Synthetic pages only: random letter strings are hidden, no real text is involved.
"""
import json

import numpy as np
import pytest

from gap.bars import fit_bar, synthetic_linearity
from gap.model import gap_for_bar, kern, run_entries, space_kern_range, wrap_bounds
from render.autofit import Target, fit_text, quality, variants
from render.engine import render_line
from render.fit import DEFAULT_SPEC


def test_bar_edges_subpixel_and_linear():
    s = synthetic_linearity(n=15, seed=3)
    for k in ("x0", "x1"):
        assert s[k]["max_abs"] <= 0.5 / 17 + 0.006  # quantisation half-step
    for k in ("y0", "y1"):
        assert s[k]["max_abs"] <= 0.5 / 15 + 0.006
    assert s["resid_rms_linear_mean"] < 1.0 < s["resid_rms_gamma_mean"]


def test_fit_bar_on_drawn_rectangle():
    g = np.full((40, 80), 255, np.uint8)
    g[10:30, 20:60] = 0
    g[10:30, 19] = round(255 * (1 - 7 / 17))  # left edge at 19 + 10/17
    f = fit_bar(g, 20, 10, 40, 20)
    assert abs(f["x0"] - (19 + 10 / 17 + 0.5 / 17)) < 0.01
    assert abs(f["x1"] - (60 + 0.5 / 17)) < 0.01
    assert f["clean"] == 1


def _page_with(text, x, base, shape=(60, 400)):
    r = render_line(text, DEFAULT_SPEC, (x, base))
    cov = np.zeros(shape, np.float32)
    cov[r.top:r.top + r.coverage.shape[0], r.left:r.left + r.coverage.shape[1]] = r.coverage
    gray = np.rint(255 * (1 - cov)).astype(np.uint8)
    return Target(gray, np.ones(shape, bool))


def test_fit_text_feasible_interval_contains_truth():
    x_true = 31.3721
    tg = _page_with("Attempts were made to", x_true, 40)
    f = fit_text(tg, "Attempts were made to", DEFAULT_SPEC, 30.0, 39)
    assert f.base == 40
    assert f.x_lo - 1e-6 <= x_true <= f.x_hi + 1e-6
    assert f.x_hi - f.x_lo < 0.25
    assert quality(f.mae_ink) == "exact"


def test_ocr_variant_beats_wrong_reading():
    tg = _page_with("NYC024329", 20.0, 40)
    assert "NYCO24329" not in ["NYC024329"] and "NYC024329" in variants("NYCO24329")
    good = fit_text(tg, "NYC024329", DEFAULT_SPEC, 20, 40)
    bad = fit_text(tg, "NYCO24329", DEFAULT_SPEC, 20, 40)
    assert bad.sse > 50 * max(good.sse, 1.0)


def test_kerning_terms():
    lo_a, hi_a, lo_b, hi_b = space_kern_range(DEFAULT_SPEC)
    assert lo_a < 0  # Times New Roman kerns space + A / T / Y
    assert kern(DEFAULT_SPEC, "a", "b") == pytest.approx(0.0, abs=1e-9)


def _run(text, x, base=100, quality_="exact"):
    words, pos = [], 0
    spc = 4.0
    pen = x
    for w in text.split(" "):
        w_adv = 7.0 * len(w)
        words.append({"idx": len(words), "ocr": w, "text": w, "pen0": pen, "pen1": pen + w_adv})
        pen += w_adv + spc
    return {"font": "times", "size_px": 16.0, "baseline": base, "x": x, "x_lo": x - 0.05, "x_hi": x + 0.05,
            "quality": quality_, "words_json": json.dumps(words)}


def test_gap_for_bar_closed_gap():
    runs = run_entries([_run("left words", 45.0), _run("right side", 200.0)])
    L = runs[0]["pen_end"]
    geom = {"x0": L + 4.0, "x1": 196.0, "y0": 100 - 14.27, "y1": 100 + 3.4}
    g = gap_for_bar({"idx": 0, "x": 0, "y": 86, "w": 10, "h": 17}, geom, runs)
    assert g["status"] == "ok"
    assert g["gap_px"] == pytest.approx(200.0 - L)
    assert g["gap_unc"] == pytest.approx(0.1)
    assert g["likely_spaces"] == "both"
    assert abs(g["top_above_base"] - g["asc_px"]) < 0.05


def test_wrap_bounds():
    runs = run_entries([_run("aaaa bbbb cccc", 45.0, 100 + 18 * i) for i in range(4)])
    for r in runs:
        r["pen_start"] = 45.0
    lo, hi = wrap_bounds(runs, ("times", 16.0), 45.0, 16.0)
    assert lo == pytest.approx(runs[0]["pen_end"])
    assert hi == pytest.approx(runs[0]["pen_end"] + 4.0 + 28.0)


def test_synthetic_redaction_gap_accuracy():
    from gap.synth import analyse
    r = analyse("advance_box", seed=1, n_lines=5)
    errs = [b["gap_meas"] - b["gap_true"] for b in r["bars"] if b["gap_meas"] is not None]
    assert len(errs) >= 4
    assert np.median(np.abs(errs)) < 0.25
    x0 = [b["x0_minus_H0"] for b in r["bars"]]
    assert np.max(np.abs(x0)) < 0.05  # the fitted bar edge is the hidden text's pen


def test_left_padding_readings():
    from gap.measure import left_padding
    sp = 4.0
    assert left_padding(104.0, 100.0, sp, False) == 0.0     # bar starts after the space, no padding
    assert left_padding(102.5, 100.0, sp, False) == 1.5     # after the space, 1.5 px padding
    assert left_padding(100.0, 100.0, sp, False) == 0.0     # bar covers the space
    assert left_padding(99.0, 100.0, sp, True) == 1.0       # line start: padding past the margin
    assert left_padding(110.0, 100.0, sp, False) is None    # fits neither reading
    assert left_padding(101.5, 100.0, sp, False) == 2.5     # padded by more than half a space: still after the space
    assert left_padding(101.5, 100.0, sp, False, kern_space=-0.5) == 2.0   # kerning before the space


def test_straddling_punctuation_kept_as_visible_word():
    """'[bar],' read by OCR as one token: the comma outside the bar becomes a visible word."""
    import numpy as np
    from render.autofit import DBPage, OWord, PageFitter
    from render.engine import ENGINES
    from render.autofit import spec_for
    from dataclasses import replace
    spec = spec_for("times", 16.0)
    r = ENGINES["freetype"].render_line("Dear Harold Quimby, thanks", replace(spec), (10.0, 30))
    gray = np.full((50, 300), 255.0)
    h, w = r.coverage.shape
    gray[r.top:r.top + h, r.left:r.left + w] *= 1.0 - r.coverage
    gray = np.round(gray).astype(np.uint8)
    pens = r.pens
    text = "Dear Harold Quimby, thanks"
    i0, i1 = text.index("Harold"), text.index(",")
    x0, x1 = int(np.floor(pens[i0])), int(np.ceil(pens[i1]))
    gray[18:36, x0:x1] = 0                                   # bar over "Harold Quimby", comma visible
    words = [OWord(0, "Dear", pens[0], 18, pens[4], 36, 0),
             OWord(1, "XXXXXXXX,", pens[i0], 18, pens[i1 + 1] + 1, 36, 0),   # OCR token straddling the bar
             OWord(2, "thanks", pens[i1 + 2], 18, pens[-1], 36, 0)]
    pf = PageFitter(DBPage("", "", 0, gray, words, [], "DeviceGray"))
    vis = pf.visible_words(words)
    texts = [w.text for w in vis]
    assert texts == ["Dear", ",", "thanks"]
    comma = vis[1]
    assert comma.idx < 0 and comma.x0 >= x1 - 1


def test_straddling_angle_brackets_both_sides():
    """'<[bar]>' read by OCR as one token: both brackets stay visible anchors."""
    import numpy as np
    from render.autofit import DBPage, OWord, PageFitter, spec_for
    from render.engine import ENGINES
    text = "To: Harold <hq@example.com> today"
    r = ENGINES["freetype"].render_line(text, spec_for("times", 16.0), (10.0, 30))
    gray = np.full((50, 400), 255.0)
    h, w = r.coverage.shape
    gray[r.top:r.top + h, r.left:r.left + w] *= 1.0 - r.coverage
    gray = np.round(gray).astype(np.uint8)
    pens = r.pens
    a, b = text.index("<"), text.index(">")
    x0, x1 = int(np.ceil(pens[a + 1])) + 1, int(np.floor(pens[b])) - 1
    gray[18:36, x0:x1] = 0
    words = [OWord(0, "To:", pens[0], 18, pens[3], 36, 0), OWord(1, "Harold", pens[4], 18, pens[10], 36, 0),
             OWord(2, "<XXXXXXXXXXXX>", pens[a], 18, pens[b + 1] + 1, 36, 0),
             OWord(3, "today", pens[b + 2], 18, pens[-1], 36, 0)]
    vis = PageFitter(DBPage("", "", 0, gray, words, [], "DeviceGray")).visible_words(words)
    assert [v.text for v in vis] == ["To:", "Harold", "<", ">", "today"]


def test_absorb_dropped_angle_brackets():
    """'Harold <[bar]>' where OCR dropped '<' and '>': the glyph ink moves the pens past the brackets."""
    import numpy as np
    from gap.measure import absorb_punct
    from render.autofit import spec_for, text_width
    from render.engine import ENGINES
    spec = spec_for("times", 16.0)
    text = "To: Harold <hq@example.com> today"
    r = ENGINES["freetype"].render_line(text, spec, (10.0, 30))
    gray = np.full((50, 420), 255.0)
    h, w = r.coverage.shape
    gray[r.top:r.top + h, r.left:r.left + w] *= 1.0 - r.coverage
    gray = np.round(gray).astype(np.uint8)
    pens = r.pens
    a, b = text.index("<"), text.index(">")
    x0, x1 = float(np.ceil(pens[a + 1])), float(np.floor(pens[b]))
    gray[16:36, int(x0):int(x1)] = 0
    sp = text_width(spec, " ")
    left = absorb_punct(gray, pens[a - 1], x0, "left", spec, 30, 16.0, sp)      # pen after "Harold"
    right = absorb_punct(gray, pens[b + 2], x1, "right", spec, 30, 16.0, sp)    # pen before "today"
    assert left and left[1] == "<" and abs(left[0] - pens[a + 1]) < 0.5
    assert right and right[1] == ">" and abs(right[0] - pens[b]) < 0.5
    assert absorb_punct(np.full((50, 420), 255, np.uint8), pens[a - 1], x0, "left", spec, 30, 16.0, sp) is None
    # the bar overlaps the glyph tips: the ink reaches the window edge and is cut there
    g2 = gray.copy()
    xa, xb = float(np.floor(pens[a + 1])) - 1.0, float(np.ceil(pens[b])) + 1.0
    g2[16:36, int(xa):int(xb)] = 0
    left = absorb_punct(g2, pens[a - 1], xa, "left", spec, 30, 16.0, sp)
    right = absorb_punct(g2, pens[b + 2], xb, "right", spec, 30, 16.0, sp)
    assert left and left[1] == "<" and abs(left[0] - pens[a + 1]) < 0.5
    assert right and right[1] == ">" and abs(right[0] - pens[b]) < 0.5


def test_word_gap_uses_the_lines_own_spacing():
    # justified line: ink gaps ~6 px; a bar after "at" with a 7 px lead is a stretched space, not a column
    from types import SimpleNamespace
    import numpy as np
    from gap.measure import PageState
    from render.autofit import OWord
    xs = [(10, 40), (46, 70), (76, 110), (116, 130)]
    words = [OWord(i, "word", a, 10, b, 20, 3) for i, (a, b) in enumerate(xs)]
    st = PageState(SimpleNamespace(words=words, page_no=0, gray=np.full((40, 200), 255, np.uint8)))
    assert st.word_gap(3) == 6.0
    assert st.word_gap(9) == 0.0


def test_page_fit_does_not_depend_on_pages_fitted_before():
    """A page's fonts, sizes and pens are the same in a fresh process and after other pages were fitted."""
    import numpy as np
    from render.autofit import DBPage, OWord, PageFitter, spec_for
    from render.engine import ENGINES

    def page(text, font, size, noise=0):
        r = ENGINES["freetype"].render_line(text, spec_for(font, size), (10.0, 30))
        gray = np.full((50, 420), 255.0)
        h, w = r.coverage.shape
        gray[r.top:r.top + h, r.left:r.left + w] *= 1.0 - r.coverage
        if noise:   # a scan-like page that no font fits well
            gray += np.random.default_rng(1).normal(0, noise, gray.shape)
        gray = np.clip(np.round(gray), 0, 255).astype(np.uint8)
        words, i = [], 0
        for k, t in enumerate(text.split(" ")):
            words.append(OWord(k, t, r.pens[i], 18, r.pens[i + len(t)], 36, 0))
            i += len(t) + 1
        return DBPage("", "", 0, gray, words, [], "DeviceGray")

    def fit(p):
        pf = PageFitter(p)
        return pf.known_specs(), pf.fit_line(p.words)

    targets = [page("Meeting with Harold tomorrow", "courier", 14.667),
               page("Meeting with Harold tomorrow", "courier", 14.667, noise=40)]
    before = [fit(p) for p in targets]
    _, other = fit(page("Schedule for Quimby enclosed", "courier", 14.667))
    assert other and other[0]["quality"] in ("exact", "good")   # the other page did teach a spec
    assert [fit(p) for p in targets] == before
