"""Tests for native-resolution ingestion (roadmap 0.2)."""
from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
import pymupdf
import pytest
from PIL import Image

from ingest import db as dbm
from ingest.__main__ import ingest_file
from ingest.bars import page_bars
from ingest.pdf import load_pdf

ROOT = Path(__file__).resolve().parents[1]
SMALL = ROOT / "files" / "EFTA00037366.pdf"
BIG = ROOT / "files" / "EFTA00513855.pdf"

pytestmark = pytest.mark.skipif(not SMALL.exists(), reason="sample PDFs missing")


@pytest.fixture(scope="module")
def page():
    return next(load_pdf(str(SMALL)))


def test_image_extracted_losslessly(page):
    assert (page.img_w, page.img_h) == (816, 1056)
    assert page.gray.shape == (1056, 816) and page.gray.dtype == np.uint8
    assert page.is_gray_native
    # byte-exact vs. decoding the raw image stream ourselves (no rendering)
    doc = pymupdf.open(str(SMALL))
    raw = doc.xref_stream(page.img_xref)  # Flate-decoded samples
    ref = np.frombuffer(raw, np.uint8).reshape(1056, 816)
    assert np.array_equal(ref, page.gray)
    # and the stored PNG decodes to the same pixels
    assert np.array_equal(np.array(Image.open(io.BytesIO(page.img_bytes))), page.gray)
    # anti-aliased gray levels survive (a rasterize-and-threshold path would lose them)
    assert len(np.unique(page.gray)) > 100


def test_transform_maps_words_onto_ink(page):
    g = page.gray

    def ink(dx=0, dy=0):
        hits, dark = 0, []
        for w in page.words:
            x0, y0 = int(round(w.x0 + dx)), int(round(w.y0 + dy))
            x1, y1 = int(round(w.x1 + dx)), int(round(w.y1 + dy))
            box = g[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
            if box.size == 0:
                continue
            hits += bool((box < 128).any())
            dark.append(float((box < 128).mean()))
        return hits / len(page.words), float(np.mean(dark))

    hit, dens = ink()
    assert hit > 0.98, hit
    # The placement maximizing ink density lies within a few px of the
    # transform's (OCR boxes include descender space, so the optimum sits ~4 px
    # higher). A wrong transform (810 vs 792 pt page height) is off by ~24 px.
    best_dy = max(range(-15, 16), key=lambda dy: ink(0, dy)[1])
    best_dx = max(range(-8, 9), key=lambda dx: ink(dx, 0)[1])
    assert abs(best_dy) <= 5 and abs(best_dx) <= 3, (best_dx, best_dy)
    assert dens > 1.5 * ink(0, 24)[1]
    # horizontal: each word's first/last ink column lies within ~2 px of its box
    errs = []
    for w in page.words:
        band = g[int(w.y0):int(np.ceil(w.y1)), int(w.x0) - 2:int(np.ceil(w.x1)) + 2] < 128
        cols = np.flatnonzero(band.any(axis=0))
        if len(cols):
            errs += [abs(cols[0] - 2 - (w.x0 - int(w.x0))), abs((cols[-1] + 1 - 2 + int(w.x0)) - w.x1)]
    assert np.median(errs) < 1.5, np.median(errs)


def test_bar_count_and_edges(page):
    bars = page_bars(page)
    # verified visually on data/debug/EFTA00037366_p1.png:
    # From, To, 2+3+2+1+2 body bars, quoted header, 3 in quote, signature
    assert len(bars) == 17
    assert all(b.h == 17 for b in bars)
    assert sum(b.line_id is None for b in bars) == 1  # signature bar above "FBI New York"
    b = next(b for b in bars if (b.x, b.y) == (45, 205))
    # outer right column is 119 gray -> ~53% coverage; top row 187 -> ~27%
    assert b.left == pytest.approx(45.0, abs=0.05)
    assert b.right == pytest.approx(104.53, abs=0.05)
    assert b.top == pytest.approx(204.73, abs=0.05)
    assert b.bottom == pytest.approx(222.4, abs=0.05)
    assert b.right_word is not None and page.words[b.right_word].text == "does"


def test_idempotent_reingest(tmp_path):
    dbp = tmp_path / "t.db"
    con = dbm.connect(dbp)
    r1 = ingest_file(con, str(SMALL), debug=False, data_dir=tmp_path)
    assert r1["bars"] == 17
    counts = lambda: [con.execute(f"select count(*) from {t}").fetchone()[0]
                      for t in ("documents", "pages", "words", "bars", "lines")]
    c1 = counts()
    r2 = ingest_file(con, str(SMALL), debug=False, data_dir=tmp_path)
    assert r2.get("skipped")
    r3 = ingest_file(con, str(SMALL), force=True, debug=False, data_dir=tmp_path)
    assert not r3.get("skipped")
    assert counts() == c1 == [1, 1, c1[2], 17, c1[4]]
    assert (tmp_path / "reports" / "leaks_EFTA00037366.json").exists()
    con.close()
    # schema re-open works
    assert sqlite3.connect(dbp).execute("select count(*) from bars").fetchone()[0] == 17


@pytest.mark.skipif(not BIG.exists(), reason="multi-page sample missing")
def test_multipage_all_native():
    pages = list(load_pdf(str(BIG)))
    assert len(pages) == 24
    assert all((p.img_w, p.img_h) == (816, 1056) for p in pages)
    # page 1 is stored as an Indexed (palette) RGB image; others DeviceGray
    assert all(p.gray.shape == (1056, 816) for p in pages)
