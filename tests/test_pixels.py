"""Tests for the pixel-evidence scorer (evidence.pixels). Synthetic lines and invented names only."""
from __future__ import annotations

import numpy as np
import pytest

from evidence import pixels as P
from render.autofit import spec_for

SPEC = spec_for("times", 16.0)
BASE = 40


def page_with(text_runs, bar, shape=(70, 400)):
    """White page with text runs [(text, pen_x)] rendered by the Phase 1 model and a black bar
    (x0, y0, x1, y1, sub-pixel) composited on top like MuPDF (text first, then the rectangle)."""
    ink = np.zeros(shape, np.float64)
    for text, x in text_runs:
        P.render_run(SPEC, text, x, BASE, ink, 0, 0)
    geom = {"x0": bar[0], "y0": bar[1], "x1": bar[2], "y1": bar[3], "bg": 255.0, "black": 0.0}
    B = P.bar_coverage(geom, 0, 0, shape[1], shape[0])
    gray = np.rint(255.0 * (1 - ink / 255.0) * (1 - B)).astype(np.uint8)
    return gray, geom


def ink_box(text, x):
    ink = np.zeros((70, 400))
    P.render_run(SPEC, text, x, BASE, ink, 0, 0)
    ys, xs = np.nonzero(ink > 0)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def width(text):
    return P.hidden_layout(SPEC, text, None, None).width


def scene_for(left, hidden, right, bar_fn, alternatives=None):
    """Line 'left hidden right' with a bar over `hidden` (bar_fn(pen0, pen1) -> rect)."""
    x0 = 20.0
    lw = width(left + " ")
    p0 = x0 + lw
    p1 = p0 + width(hidden)
    line = left + " " + hidden + " " + right
    gray, geom = page_with([(line, x0)], bar_fn(p0, p1))
    pens = P.render_run(SPEC, line, x0, BASE, np.zeros((70, 400)), 0, 0)
    L = pens[len(left)]                      # pen after the left word
    R = pens[len(left) + 2 + len(hidden)]   # pen before the right word
    ctx = P.LineContext(spec=SPEC, baseline=BASE, left_pen=L, right_pen=R, left_char=left[-1],
                        right_char=right[0], runs=[(left, x0), (right, R)], sigma=0.1)
    return P.make_scene(gray, {}, ctx, geom), R - L


def llrs(scene, cands, gap):
    out = P.score_scene(scene, cands, " ", " ", n_baseline=16, gap_px=gap, seed=1)
    return {r["text"]: r["loglik_ratio"] for r in out["candidates"]}, out


def same_width(word, n=12, tol=0.35, letters=()):
    pool = [word, *letters]
    return [s for s in P.random_strings(pool, width(" " + word + " "), SPEC, " ", " ", n, seed=3, tol=tol)
            if s != word]


def test_render_run_matches_engine_pixels():
    from render.engine import render_line
    r = render_line("Harold Quimby", SPEC, (20.25, BASE))
    ink = np.zeros((70, 400))
    P.render_run(SPEC, "Harold Quimby", 20.25, BASE, ink, 0, 0)
    ref = np.zeros((70, 400))
    h, w = r.coverage.shape
    ref[r.top:r.top + h, r.left:r.left + w] = np.rint(r.coverage * 255)
    assert np.abs(ink - ref).max() <= 1


def test_flush_bar_truth_beats_same_width_strings():
    # flush to the ink box: covered glyph edges leave shadows in the AA columns
    def bar(p0, p1):
        x0, y0, x1, y1 = ink_box("Quimby", p0)
        return (x0 + 0.3, BASE - 14.27, x1 - 0.4, BASE + 3.38)
    sc, gap = scene_for("from", "Quimby", "today", bar)
    alts = same_width("Quimby")
    assert len(alts) >= 5
    s, out = llrs(sc, ["Quimby"] + alts, gap)
    assert s["Quimby"] > 0
    assert s["Quimby"] > max(s[a] for a in alts)


def test_descender_where_page_shows_paper_is_penalised():
    # bar tight to cap height and the baseline: a descender would poke out below it
    def bar(p0, p1):
        return (p0 - 0.2, BASE - 11.6, p1 + 0.2, BASE + 0.4)
    sc, gap = scene_for("Dear", "Harold", "and", bar)
    alts = [a for a in same_width("Harold", 40, letters=["Gypsy", "Pequod"]) if any(c in a for c in "gjpqy")]
    assert alts
    s, _ = llrs(sc, ["Harold"] + alts, gap)
    for a in alts:
        assert s[a] < s["Harold"] - 3, (a, s[a], s["Harold"])


def test_observed_descender_rewards_matching_candidate():
    def bar(p0, p1):
        return (p0 - 0.2, BASE - 11.6, p1 + 0.2, BASE + 0.4)
    sc, gap = scene_for("Dear", "Quimby", "and", bar)
    alts = [a for a in same_width("Quimby", 30) if not any(c in a for c in "gjpqy,;")]
    assert alts
    s, _ = llrs(sc, ["Quimby"] + alts, gap)
    assert s["Quimby"] > 3
    assert all(s[a] < s["Quimby"] - 3 for a in alts)


def test_padded_bar_gives_no_evidence():
    def bar(p0, p1):
        return (p0 - 3.0, BASE - 15.0, p1 + 3.0, BASE + 5.0)
    sc, gap = scene_for("from", "Quimby", "today", bar)
    alts = same_width("Quimby")
    s, _ = llrs(sc, ["Quimby"] + alts, gap)
    assert all(abs(v) < 0.5 for v in s.values()), s


def test_best_offset_recovers_shift():
    # anchors deliberately off by +0.75 px: the evidence pins the true start
    def bar(p0, p1):
        x0, y0, x1, y1 = ink_box("Quimby", p0)
        return (x0 + 0.3, BASE - 11.6, x1 - 0.4, BASE + 0.4)
    sc, gap = scene_for("from", "Quimby", "today", bar)
    sc.ctx.left_pen += 0.75
    sc.ctx.right_pen += 0.75
    sc.ctx.sigma = 0.5
    r = P.score_text(sc, " Quimby ")
    assert r["best_offset_px"] == pytest.approx(-0.75, abs=0.13)


def test_random_strings_match_width():
    rs = P.random_strings(["Harold Quimby", "Ida Wren"], 80.0, SPEC, "", "", 10, seed=2)
    assert len(rs) == 10
    for s in rs:
        assert abs(width(s) - 80.0) <= 0.35


def test_combine_and_posterior():
    s = P.combine([0.0, 0.1, 0.0], 0.1, [0.0, 0.0, 5.0], wscale=1.0)
    assert s[2] > s[0] > s[1]
    p = P.posterior(s)
    assert p.sum() == pytest.approx(1.0) and p.argmax() == 2
    # unscored candidates (None) carry no pixel evidence
    assert P.combine([0.0], 0.1, [None])[0] == 0.0


def test_rerank_without_context_is_empty():
    class Page:  # no estimator cache for this object -> no context
        gray = np.full((50, 50), 255, np.uint8)
    out = P.rerank(Page(), {"x": 5, "y": 5, "w": 10, "h": 10}, {"width_px": 10.0, "sigma_px": 0.2},
                   ["Ida"], [0.1])
    assert out["status"] == "no_context" and out["candidates"] == []


def test_fixed_pitch_font_still_gets_a_baseline():
    """Courier: every string of n letters has the same width, so a gap between two reachable widths
    yields no same-width random strings; the scorer falls back to the candidates' median width."""
    import os
    spec = spec_for("courier", 16.0)
    if not os.path.exists(spec.path):
        pytest.skip("courier not installed (fonts/fonts is local only)")
    gray = np.full((70, 300), 255, np.uint8)
    gray[26:44, 60:140] = 0
    geom = {"x0": 60.0, "y0": 26.0, "x1": 140.0, "y1": 44.0, "bg": 255.0, "black": 0.0}
    ctx = P.LineContext(spec=spec, baseline=BASE, left_pen=60.0, right_pen=None, sigma=0.3)
    sc = P.make_scene(gray, {}, ctx, geom)
    cw = P.hidden_layout(spec, "x", None, None).width
    out = P.score_scene(sc, ["Pellow", "Quorne"], n_baseline=8, gap_px=6.5 * cw, seed=2)
    assert out["baseline"]["n"] > 0
    assert all(r["loglik_ratio"] is not None for r in out["candidates"])


def _edge_line(right_tail: str):
    """'<kpqzv' + right_tail + ' wrote' with a bar exactly over 'kpqzv'; returns gray, geom, pens, runs."""
    x0 = 20.0
    line = "<kpqzv" + right_tail + " wrote"
    pens = P.render_run(SPEC, line, x0, BASE, np.zeros((70, 400)), 0, 0)
    L, R = pens[1], pens[6]
    gray, geom = page_with([(line, x0)], (L, BASE - 13, R, BASE + 4))
    w0 = pens[len(line) - 5]
    return gray, geom, L, R, [("<", x0), ("wrote", w0)]


def test_edge_glyph_touching_the_bar_is_recovered():
    gray, geom, L, R, runs = _edge_line(">")
    found = P.recover_edge_glyphs(gray, geom, SPEC, BASE, L, R, runs)
    assert [(s, c) for s, c, _, _ in found] == [("right", ">")]
    assert abs(found[0][2] - R) <= 0.5
    ctx = P.LineContext(spec=SPEC, baseline=BASE, left_pen=L, right_pen=R, left_char="<", right_char="w", runs=runs)
    ctx2 = P.with_edge_glyphs(ctx, gray, geom)
    assert ctx2.right_char == ">" and ctx2.edge_glyphs[0][:2] == ("right", ">") and len(ctx2.runs) == 3


def test_nothing_recovered_when_the_neighbours_are_known():
    gray, geom, L, R, runs = _edge_line(">")
    runs = runs + [(">", R)]
    assert P.recover_edge_glyphs(gray, geom, SPEC, BASE, L, R, runs) == []


def test_ink_inside_the_gap_is_not_taken_for_a_visible_glyph():
    # the hidden text is longer than the bar: its last letters stick out right of the bar, inside the gap
    x0 = 20.0
    line = "<kpqzvmm wrote"
    pens = P.render_run(SPEC, line, x0, BASE, np.zeros((70, 400)), 0, 0)
    L, R = pens[1], pens[8]
    gray, geom = page_with([(line, x0)], (L, BASE - 13, pens[6] + 3, BASE + 4))
    runs = [("<", x0), ("wrote", pens[9])]
    assert P.recover_edge_glyphs(gray, geom, SPEC, BASE, L, R, runs) == []
