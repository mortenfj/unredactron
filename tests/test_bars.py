"""Synthetic checks for ingest.bars.detect_bars (no PDFs needed)."""
from __future__ import annotations

import numpy as np

from ingest.bars import detect_bars


def page(h=80, w=300):
    return np.full((h, w), 255, np.uint8)


def test_clean_bar_exact():
    g = page()
    g[20:38, 50:150] = 0
    (b,) = detect_bars(g)
    assert (b.x, b.y, b.w, b.h) == (50, 20, 100, 18)
    assert (b.left, b.right, b.top, b.bottom) == (50.0, 150.0, 20.0, 38.0)


def test_touching_glyph_does_not_move_edges():
    """A ')' set close: a curved stroke that touches the bar over a few rows must not widen
    the bbox or shift the edge. (Ink flush with the edge over >= 5 rows is kept: it cannot
    be told apart from a wider bar.)"""
    g = page()
    g[20:38, 50:150] = 0
    g[16:42, 45:47] = 0  # the stroke, 3 px left of the bar
    g[27:30, 47:50] = 0  # its bulge touches the edge over 3 rows
    (b,) = detect_bars(g)
    assert (b.x, b.w) == (50, 100)
    assert abs(b.left - 50.0) < 0.05 and abs(b.right - 150.0) < 0.05


def test_bar_with_underline_rescued():
    """Underlined line: text stems join the bar to the underline below it, so the dark
    component has a low fill. The bar must still be found, without the underline."""
    g = page()
    g[20:37, 60:140] = 0
    g[38:40, 10:290] = 0  # underline one row below the bar
    for x in range(12, 58, 6):  # glyph stems standing on the underline
        g[24:38, x:x + 2] = 0
    g[30:33, 56:60] = 0  # the last glyph's bowl touches the bar's left edge
    bars = detect_bars(g)
    assert len(bars) == 1
    b = bars[0]
    assert (b.x, b.y, b.w, b.h) == (60, 20, 80, 17)


def test_stacked_bars_split():
    g = page(120)
    g[20:37, 40:240] = 0
    g[37, 40:200] = 60  # 1 px gray seam between the lines' bars (as in the corpus)
    g[38:54, 40:200] = 0
    g[37, 40:41] = 0  # joined at one pixel: one dark component
    bars = detect_bars(g)
    assert [(b.y, b.w) for b in bars] == [(20, 200), (38, 160)]


def test_logo_stroke_not_rescued():
    """A thick gray-noisy stroke in a figure must not be rescued as a bar."""
    rng = np.random.default_rng(0)
    g = page()
    blob = rng.integers(0, 39, size=(20, 30)).astype(np.uint8)  # dark but noisy (scan texture)
    g[20:40, 100:130] = blob
    g[10:60, 98:100] = 0  # thin attached strokes lower the component fill
    g[10:12, 98:200] = 0
    assert detect_bars(g) == []


def test_glyph_strokes_ignored():
    g = page()
    for x in range(20, 200, 8):
        g[20:36, x:x + 3] = 0  # 3 px stems
    assert detect_bars(g) == []
