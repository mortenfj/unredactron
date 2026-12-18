"""Tests for the bar-edge remnant detector (roadmap 0.3). Synthetic images only."""
from __future__ import annotations

import io
import json
import random
import sqlite3

import numpy as np
import pytest
from PIL import Image

from ingest import db as dbm
from remnants import corpus
from remnants.detect import THR, analyse_bar, bar_core, line_metrics, piecewise_expected
from remnants.synth import FONT_DIR, Case, _rect_cov, ground_truth, run_case


def page_with_bar(x0, y0, x1, y1, shape=(80, 200)):
    """White page with an anti-aliased black bar at fractional edges."""
    cov = _rect_cov(shape, x0, y0, x1, y1)
    return np.clip(np.round(255.0 * (1 - cov)), 0, 255).astype(np.uint8), cov


def hint_of(gray):
    ys, xs = np.nonzero(gray < 40)
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def test_clean_bar_aa_is_not_a_remnant():
    for fx, fy in [(0.0, 0.0), (0.3, 0.6), (0.73, 0.38), (0.5, 0.9)]:
        g, _ = page_with_bar(40 + fx, 30 + fy, 120 + fx * 0.5, 47 + fy, )
        res = analyse_bar(g, hint_of(g))
        assert res.status == "ok"
        assert res.remnants == [], (fx, fy, res.remnants)


def test_stepped_bar_two_rectangles_not_a_remnant():
    shape = (80, 200)
    a = _rect_cov(shape, 40.3, 30.4, 90.6, 47.5)
    b = _rect_cov(shape, 80.2, 29.1, 140.7, 48.8)  # taller, own sub-pixel edges
    cov = 1 - (1 - a) * (1 - b)
    g = np.clip(np.round(255.0 * (1 - cov)), 0, 255).astype(np.uint8)
    res = analyse_bar(g, hint_of(g))
    assert res.status == "ok" and res.steps > 0
    assert res.remnants == []


def test_ascender_stub_above_bar_detected():
    g, _ = page_with_bar(40.4, 30.4, 120.6, 47.6)
    g = g.astype(np.float32)
    g[26:31, 70:72] = 0      # a 2-px stem crossing the top edge, 4 px above it
    g[47:51, 90:91] = 60     # a 1-px descender tail below the bottom edge
    g = g.astype(np.uint8)
    res = analyse_bar(g, hint_of(g))
    edges = {r.edge: r for r in res.remnants}
    assert set(edges) == {"top", "bottom"}
    top = edges["top"]
    assert top.depth >= 4 and top.kind == "ascender"
    assert top.runs == [[70 - res.rect[0], 72 - res.rect[0]]]
    assert edges["bottom"].depth >= 3


def test_digit_fragment_past_right_edge():
    g, _ = page_with_bar(40.4, 30.4, 120.6, 47.6)
    g[33:45, 120] = 60       # glyph ink darkens the bar's AA column (102 -> 60)
    g[33:45, 121:123] = 20   # and continues as a stroke past the right edge
    g[33:35, 121:126] = 20   # with a horizontal arm
    res = analyse_bar(g, hint_of(g))
    assert [r.edge for r in res.remnants] == ["right"]
    assert res.remnants[0].n_px >= 20


def test_neighbour_word_box_explains_ink():
    g, _ = page_with_bar(40.4, 30.4, 120.6, 47.6)
    g[33:45, 120] = 60
    g[33:45, 121:123] = 20
    res = analyse_bar(g, hint_of(g), explain_boxes=[(119.5, 28, 140, 50)])
    assert res.remnants == [] and res.explained_px > 0
    # a box that overlaps the bar (partly covered word) does not explain, only flags
    res = analyse_bar(g, hint_of(g), overlap_boxes=[(100, 28, 140, 50)])
    assert len(res.remnants) == 1 and res.remnants[0].in_word_box


def test_glyph_stroke_merged_into_bar_is_trimmed():
    g, _ = page_with_bar(40.0, 30.0, 120.0, 47.0)
    g[47:49, 60:65] = 0      # a 5-px-wide dark stroke flush below the bar survives a 5x5 opening
    core = bar_core(g, *hint_of(g))
    assert core.rect == (40, 30, 120, 47)
    res = analyse_bar(g, hint_of(g))
    assert [r.edge for r in res.remnants] == ["bottom"]


def test_piecewise_expected_keeps_long_runs_and_bridges_short():
    v = np.array([187] * 20 + [146] + [63] * 15 + [40, 30] + [63] * 10, np.uint8)
    ev = piecewise_expected(v, "top", 187)
    assert ev[0] == 187 and ev[25] == 63
    assert ev[20] == 63              # transition takes the darker neighbour
    assert ev[36] == 63 and ev[37] == 63  # a remnant inside a run keeps the run's value


def test_line_metrics_on_rendered_text():
    rng = random.Random(3)
    case = Case(rng, "slack")
    m = line_metrics(case.gray, case.line_box, [])
    assert m is not None and m.ink_top < m.xh_top < m.baseline <= m.ink_bot


@pytest.mark.skipif(not (FONT_DIR / "arial.ttf").exists(), reason="fonts missing")
def test_synthetic_recall_and_false_positives():
    rng = random.Random(7)
    tp = fn = fp = neg = 0
    for i in range(24):
        mode = ("slack", "short", "tight")[i % 3]
        case = Case(rng, mode)
        res, _ = run_case(case, THR)
        assert res.status == "ok"
        gt = ground_truth(case)
        s = res.edge_summary()
        for e in ("top", "bottom", "left", "right"):
            g_on, d_on = bool(gt["px"][e]), s[e]["n"] > 0
            tp += g_on and d_on
            fn += g_on and not d_on
            fp += d_on and not g_on
            neg += not g_on
    assert tp / max(tp + fn, 1) >= 0.8
    assert fp / max(neg, 1) <= 0.1


def _png(gray):
    b = io.BytesIO()
    Image.fromarray(gray).save(b, format="PNG")
    return b.getvalue()


def _mini_db(path, with_gate):
    con = dbm.connect(path)
    g, _ = page_with_bar(40.4, 30.4, 120.6, 47.6)
    g[26:31, 70:72] = 0
    g2, _ = page_with_bar(20.2, 10.5, 80.7, 27.5)
    g2[27:31, 30:31] = 0
    with con:
        con.execute("INSERT INTO documents VALUES ('d', 'syn.pdf', NULL, 0, 2, 3, 0)")
        for pno, img in ((0, g), (1, g2)):
            con.execute("INSERT INTO pages (doc_sha256, page_no, img_w, img_h, img_bytes) VALUES (?,?,?,?,?)",
                        ("d", pno, img.shape[1], img.shape[0], _png(img)))
            x, y, w, h = hint_of(img)
            con.execute("INSERT INTO bars (doc_sha256, page_no, idx, x, y, w, h, bg) VALUES (?,?,?,?,?,?,?,?)",
                        ("d", pno, 0, x, y, w, h, 255.0))
        if with_gate:
            con.execute("CREATE TABLE bar_purpose (doc_sha256 TEXT, page_no INTEGER, idx INTEGER, "
                        "purpose TEXT, bar_x INTEGER, bar_y INTEGER, bar_w INTEGER, bar_h INTEGER)")
            x, y, w, h = hint_of(g)
            con.execute("INSERT INTO bar_purpose VALUES ('d', 0, 0, 'non_victim_likely', ?,?,?,?)", (x, y, w, h))
            x, y, w, h = hint_of(g2)
            con.execute("INSERT INTO bar_purpose VALUES ('d', 1, 0, 'victim_likely', ?,?,?,?)", (x, y, w, h))
    con.close()


def test_corpus_gate_and_idempotence(tmp_path):
    db = tmp_path / "t.db"
    _mini_db(db, with_gate=True)
    for _ in range(2):  # idempotent
        s = corpus.run(db, tmp_path / "out")
    con = sqlite3.connect(db)
    rows = con.execute("SELECT page_no, gate, purpose, top_px, detail FROM bar_remnants ORDER BY page_no").fetchall()
    assert len(rows) == 2
    cleared, withheld = rows
    assert cleared[1] == "cleared" and cleared[3] > 0 and json.loads(cleared[4])["remnants"]
    # victim_likely: no per-bar measurements at all, only aggregate counts
    assert withheld[1] == "withheld" and withheld[3] is None and withheld[4] is None
    assert s["all_bars"]["counts"]["ok_any"] == 2
    assert s["cleared_bars"]["counts"]["ok_any"] == 1
    assert con.execute("SELECT COUNT(*) FROM remnant_survey").fetchone()[0] >= 3
    assert not list((tmp_path / "out").glob("debug/*"))  # no crops of real pages


def test_corpus_without_gate_withholds_everything(tmp_path):
    db = tmp_path / "t.db"
    _mini_db(db, with_gate=False)
    corpus.run(db, tmp_path / "out")
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM bar_remnants WHERE gate='withheld' AND detail IS NULL").fetchone()[0] == 2


def test_gate_drift_does_not_clear(tmp_path):
    db = tmp_path / "t.db"
    _mini_db(db, with_gate=True)
    con = sqlite3.connect(db)
    with con:
        con.execute("UPDATE bar_purpose SET bar_w = bar_w + 5 WHERE page_no = 0")
    assert corpus.load_gate(con) == {("d", 1, 0): "victim_likely"}
