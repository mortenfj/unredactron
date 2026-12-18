"""Phase 1 renderer checks (run: uv run pytest tests/test_render.py)."""
from dataclasses import replace

import numpy as np
import pytest

from render.engine import FontSpec, render_line
from render.fit import DEFAULT_SPEC, FT_SPEC, bar_mask, fit_one
from render.page import load_page
from render.segments import SEGMENTS


@pytest.fixture(scope="module")
def p37366():
    page = load_page("EFTA00037366", 0)
    return page, bar_mask(page.gray)


def seg(doc, pno, sid):
    return next(s for s in SEGMENTS[(doc, pno)] if s["id"] == sid)


def test_native_image_extraction(p37366):
    page, _ = p37366
    assert page.gray.shape == (1056, 816) and page.gray.dtype == np.uint8
    # digital render: paper is exactly 255 (no scanner noise)
    assert (page.gray == 255).mean() > 0.9
    # OCR words map into the image (96/72 scale, image placed at the page origin)
    w = next(w for w in page.words if w.text == "Contact")
    assert abs(w.x0 - 44) < 3 and abs(w.y0 - 238) < 3


def test_space_and_advances_are_fractional():
    adv = render_line("a b", FT_SPEC, (0.0, 20)).pens
    assert adv[2] - adv[1] == pytest.approx(4.0)  # TNR space = 250/1000 em at 16 px
    # 'a' = 444/1000 em -> 7.104 px: not a whole pixel
    assert adv[1] - adv[0] == pytest.approx(7.104, abs=1e-6)


def test_kerning_applied():
    plain = replace(FT_SPEC, kerning="none")
    assert render_line("We", FT_SPEC, (0, 20)).pens[1] < render_line("We", plain, (0, 20)).pens[1]


def test_quarter_pixel_quantisation():
    a = render_line("o", FT_SPEC, (10.0, 20)).coverage
    b = render_line("o", FT_SPEC, (10.1, 20)).coverage  # rounds to the same 1/4 px phase
    c = render_line("o", FT_SPEC, (10.25, 20)).coverage
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_line_reproduces_pixel_exact(p37366):
    page, mask = p37366
    f = fit_one(page, mask, seg("EFTA00037366", 0, "l6"), DEFAULT_SPEC)
    st = f["win"].stats(render_line(seg("EFTA00037366", 0, "l6")["text"], DEFAULT_SPEC, (f["x"], f["base"])))
    assert f["base"] == 381
    assert abs(f["x"] - 45) < 0.1
    assert st["exact_frac_ink"] > 0.99 and st["max_abs"] <= 1


def test_wrong_font_or_engine_is_clearly_worse(p37366):
    page, mask = p37366
    s = seg("EFTA00037366", 0, "l2a")
    good = fit_one(page, mask, s, DEFAULT_SPEC)["sse"]
    for bad in [replace(DEFAULT_SPEC, path="/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                        raster="ft"),
                replace(FT_SPEC, hinting="normal", advance="hinted", subpixel=1),
                replace(DEFAULT_SPEC, size_px=15.5)]:
        try:
            e = fit_one(page, mask, s, bad)["sse"]
        except OSError:
            pytest.skip("Liberation fonts not installed")
        assert e > 50 * max(good, 1.0)


def test_distinguishes_zero_from_letter_o():
    page = load_page("EFTA00513855", 1)
    mask = bar_mask(page.gray)
    s = seg("EFTA00513855", 1, "dev1")
    e0 = fit_one(page, mask, s, DEFAULT_SPEC)["sse"]
    eo = fit_one(page, mask, {**s, "text": s["alts"][0]}, DEFAULT_SPEC)["sse"]
    assert eo > 100 * max(e0, 1.0)
