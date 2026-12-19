"""viewer/enhance.py: purpose gate, guard zones and "nothing shown where nothing is". Synthetic data only."""
from __future__ import annotations

import io
import sqlite3

import numpy as np
import pytest
from PIL import Image

from tests.test_viewer import SHA, _make_db
from viewer import data, enhance


def _bar_page(ink: bool):
    """Blank paper, one bar with fractional edges (x 20.4..79.7, y 10.3..22.6); optional hidden ink."""
    H, W = 34, 100
    ys, xs = np.arange(H), np.arange(W)
    cy = np.clip(np.minimum(ys + 1, 22.6) - np.maximum(ys, 10.3), 0, 1)
    cx = np.clip(np.minimum(xs + 1, 79.7) - np.maximum(xs, 20.4), 0, 1)
    paper = np.full((H, W), 255.0)
    if ink:                       # a 2 px wide stem under the bar that reaches 1 px above it
        paper[9:20, 40:42] = 0.0
    g = np.rint(paper * (1 - np.outer(cy, cx)))
    return g, [(20, 10, 60, 13)]


@pytest.mark.parametrize("method", enhance.GLOBAL_METHODS)
def test_global_maps_are_monotone(method):
    for k in (0.0, 0.3, 0.7, 1.0):
        t = enhance.lut(method, k, np.array([0, 3, 4, 27, 89, 255], np.uint8))
        assert np.all(np.diff(t) >= -1e-9)
        assert t.min() >= -1e-9 and t.max() <= 255 + 1e-9


def test_blank_bar_shows_nothing():
    g, bars = _bar_page(ink=False)
    out = enhance.enhance_array(g, bars, "unmix", 1.0)
    assert set(np.unique(out)) <= {0, 255}            # rim gone: bar black, paper white, no tint
    res = enhance.enhance_array(g, bars, "residual", 1.0)
    assert np.all(res[..., 0] == res[..., 1]) and np.all(res[..., 1] == res[..., 2])   # no red, no blue
    assert np.all(enhance.enhance_array(g, bars, "along", 1.0) == 255)


def test_hidden_ink_is_amplified_in_proportion():
    g, bars = _bar_page(ink=True)
    blank, _ = _bar_page(ink=False)
    # top rim row 10 is 70% covered: paper there reads 76, the stem reads 0
    assert blank[10, 50] == pytest.approx(76, abs=1) and g[10, 40] == 0
    out = enhance.enhance_array(g, bars, "unmix", 0.0)[..., 0].astype(int)
    assert out[10, 50] == 255 and out[10, 40] == 0      # T = 1 on bare rim, T = 0 on the stem
    assert out[9, 40] == 0 and out[9, 50] == 255        # outside the bar: unchanged
    changed = out != np.where(blank < 40, 0, 255)
    assert set(zip(*np.nonzero(changed))) <= {(9, 40), (9, 41), (10, 40), (10, 41)}   # only where ink is


def test_same_input_same_output():
    g, bars = _bar_page(ink=True)
    for m in enhance.METHODS:
        assert np.array_equal(enhance.enhance_array(g, bars, m, 0.5), enhance.enhance_array(g.copy(), bars, m, 0.5))


def test_gate_and_guard_zone(tmp_path):
    db = tmp_path / "e.db"
    _make_db(db, ["victim_likely", "non_victim_likely", "uncertain", None, "something_new"])
    con = data.connect_ro(db)
    for idx in (0, 2, 3, 4):                               # restricted, unclassified, unknown label
        for m in ("auto",) + enhance.METHODS:
            assert enhance.enhance_png(con, SHA, 0, idx, m, 0.5) is None
    assert enhance.enhance_png(con, SHA, 0, 1, "not_a_method", 0.5) is None
    png, info = enhance.enhance_png(con, SHA, 0, 1, "unmix", 0.5)
    x0, y0, x1, y1 = info["box"]
    a = np.array(Image.open(io.BytesIO(png)))
    assert a.shape == (y1 - y0, x1 - x0, 4)
    # bars 0 (y 10..22) and 2 (y 50..62) are not cleared: GUARD px around them is transparent and blank
    for y in range(y0, y1):
        near = (10 - enhance.GUARD <= y < 22 + enhance.GUARD) or (50 - enhance.GUARD <= y < 62 + enhance.GUARD)
        cols = slice(max(x0, 20 - enhance.GUARD) - x0, min(x1, 80 + enhance.GUARD) - x0)
        if near:
            assert np.all(a[y - y0, cols] == 0)
        else:
            assert np.all(a[y - y0, cols, 3] == 255)
    assert info["masked_px"] > 0
    before = {m: enhance.enhance_png(con, SHA, 0, 1, m, 0.5)[0] for m in enhance.METHODS}
    con.close()
    # pixels inside a guard zone never influence the layer
    raw = sqlite3.connect(db)
    img = np.array(Image.open(io.BytesIO(raw.execute("SELECT img_bytes FROM pages").fetchone()[0])))
    img[23:29, 12:88] = 77                                 # below restricted bar 0, inside its guard zone
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    raw.execute("UPDATE pages SET img_bytes=?", (buf.getvalue(),))
    raw.commit()
    raw.close()
    con = data.connect_ro(db)
    for m in enhance.METHODS:
        p1, _ = enhance.enhance_png(con, SHA, 0, 1, m, 0.5)
        assert p1 == before[m]
        assert np.all(np.array(Image.open(io.BytesIO(p1)))[: 30 - y0][:, 12 - x0:88 - x0] == 0)
    con.close()
