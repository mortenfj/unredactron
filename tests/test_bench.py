"""Synthetic benchmark checks (run: uv run pytest tests/test_bench.py)."""
import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench import names as nm
from bench import synth
from bench import widths as W
from bench.run import (Prediction, calibration, default_blanks, evaluate, rank_stats)
from bench.ingest import run as ingest_run


# --------------------------------------------------------------------------- width model
def test_concat_width_matches_full_layout():
    rng = random.Random(1)
    words = ["Mr.", "AVery", "Tyler", "away", "<x@y.com>", "Wave", "\"Yarrow\"", "of", "To", "LT"]
    for _ in range(200):
        parts = [rng.choice(words) for _ in range(rng.randint(2, 4))]
        text = " ".join(parts)
        pens = W.pens(text)
        # any word span inside the line, with whatever follows it
        i = rng.randrange(len(parts))
        s = sum(len(p) + 1 for p in parts[:i])
        e = s + len(parts[i])
        right = text[e] if e < len(text) else None
        assert W.span_width(text[s:e], right) == pytest.approx(pens[e] - pens[s], abs=1e-9)


def test_dictionary_gap_widths_match_layout():
    d = W.Dictionary(["Avery", "Tolley", "Yew", "wave"])
    for left, right in (("To", "Ave"), ("We", "."), ("met", "LT")):
        for pre, suf in (("", ""), (" ", " "), (" ", "")):
            gw = d.gap_widths(pre, suf, right[0])
            for k, word in enumerate(d.words):
                text = left + pre + word + suf + right
                pens = W.pens(text)
                a, b = len(left), len(left) + len(pre) + len(word) + len(suf)
                assert gw[k] == pytest.approx(pens[b] - pens[a], abs=1e-9)


# --------------------------------------------------------------------------- generator pieces
def test_names_are_invented_and_deterministic():
    a, b = nm.people(50, 3), nm.people(50, 3)
    assert a == b
    assert len({p.full for p in a}) == 50
    assert all("@" in p.email and p.first[0].isupper() for p in a)


def test_holdout_is_about_20_percent():
    frac = np.mean([synth.is_held_out(f"SYN-07-{i:05d}") for i in range(2000)])
    assert 0.17 < frac < 0.23


def test_wrap_keeps_slots_whole():
    text, slots = "word " * 40 + "Alder Ashford", [(200, 213, "full")]
    lines = synth.wrap(text, slots, synth.LEFT, synth.RIGHT)
    assert all(synth.LEFT + W.width(t) <= synth.RIGHT for t, _, _ in lines)
    assert sum(len(ls) for _, ls, _ in lines) == 1


def test_default_blanks():
    assert default_blanks("with", "to") == (" ", " ")
    assert default_blanks("Smith <", ">") == ("", "")
    assert default_blanks(None, ",") == ("", "")


# --------------------------------------------------------------------------- metrics
def test_rank_stats_ties_and_coverage():
    p = Prediction(["a", "b", "c", "d"], [0.0, 0.0, -1.0, -2.0], n_fit=2)
    st = rank_stats(p, "b")
    assert st["top1"] == pytest.approx(0.5) and st["top5"] == 1.0 and st["covered"]
    st = rank_stats(p, "c")
    assert st["top1"] == 0.0 and st["top5"] == 1.0 and not st["covered"]
    assert rank_stats(p, "zzz")["top20"] == 0.0
    assert rank_stats(None, "a")["answered"] is False


def test_calibration_perfect_and_overconfident():
    conf = np.array([0.95] * 100)
    assert calibration(conf, np.array([1.0] * 95 + [0.0] * 5))["ece"] == pytest.approx(0.0, abs=1e-9)
    assert calibration(conf, np.zeros(100))["ece"] == pytest.approx(0.95)


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def bench_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench")
    synth.generate(4, seed=11, out=out, n_cast=60, n_distract=200)
    stats = ingest_run(out)
    assert stats["errors"] == 0 and stats["files"] == 4
    return out


def test_truth_is_consistent(bench_dir):
    t = pd.read_parquet(bench_dir / "truth.parquet")
    dic = pd.read_parquet(bench_dir / "dictionary.parquet")
    assert len(t) >= 15 and set(t.kind) <= set(synth.KINDS)
    for r in t.itertuples():
        assert r.line_text[r.char_start:r.char_end] == r.hidden_text
        assert 0 <= r.x0 < r.x1 <= synth.IMG_W and 0 <= r.y0 < r.y1 <= synth.IMG_H
        assert r.gap_px >= r.hidden_width_px - 1e-9
        assert ((dic.kind == r.kind) & (dic.candidate == r.hidden_text)).any()
    assert set(t.held_out) <= {True, False}


def test_pages_look_like_the_originals(bench_dir):
    from ingest.pdf import load_pdf

    t = pd.read_parquet(bench_dir / "truth.parquet")
    doc = t.doc.iloc[0]
    page = next(load_pdf(str(bench_dir / "pdfs" / f"{doc}.pdf")))
    assert page.gray.shape == (1056, 816) and page.is_gray_native
    assert (page.gray == 255).mean() > 0.85
    text = " ".join(w.text for w in page.words)
    for r in t[t.doc == doc].itertuples():  # no OCR word sits under a bar
        for w in page.words:
            assert not (r.x0 + 1 < w.cx < r.x1 - 1 and r.y0 < w.cy < r.y1), (w.text, r.hidden_text)
    assert "SYN" not in text  # the stamp is outside the raster


def test_visible_text_matches_render_model(bench_dir):
    from render.engine import render_line
    from render.fit import DEFAULT_SPEC, Window, bar_mask
    from render.page import load_page

    runs = pd.read_parquet(bench_dir / "runs.parquet")
    runs = runs[(runs.hidden == "[]") & ~runs.bold].head(8)
    exact = []
    for r in runs.itertuples():
        page = load_page(str(bench_dir / "pdfs" / f"{r.doc}.pdf"))
        rl = render_line(r.text, DEFAULT_SPEC, (r.x0, r.baseline))
        win = Window(page.gray, bar_mask(page.gray), r.baseline - 14, r.baseline + 5,
                     int(r.x0) - 3, int(rl.pens[-1]) + 4)
        exact.append(win.stats(rl)["exact_frac_ink"])
    assert np.mean(exact) > 0.99


def test_ingest_finds_bars_at_subpixel_edges(bench_dir):
    from bench.run import load, match_detections

    truth, _, bars = load(bench_dir)
    det, st = match_detections(truth, bars)
    assert st["detected"] >= 0.85 * st["truth"]
    errs = [abs(d["left_px"] - r.x0) for d, r in zip(det, truth.itertuples())
            if d is not None and d["n_parts"] == 1 and not r.bar_snap]
    assert np.median(errs) < 0.1


def test_harness_end_to_end(bench_dir):
    res = evaluate(bench_dir, split="all", save=False, verbose=False)
    o = res["methods"]["oracle-width"]["all"]
    n = res["methods"]["naive-bar-width"]["all"]
    assert o["coverage"] == 1.0  # the true gap always fits its own answer
    assert o["top20"] >= n["top20"]
    assert "bar-edges" in res["gap"]
