"""Viewer: pipeline-render overlay (bar_render). Synthetic data only."""
from __future__ import annotations

import io
import json
import sqlite3
import threading

import numpy as np
import pytest
from PIL import Image

from tests.test_viewer import AUTH, CAND_PURPOSES, CAND_TEXT, LOGIN, NV, SHA, _leaks, _make_cand_db, get
from viewer import app as vapp
from viewer import data, overlay

# same columns as candidates/renders.py writes
DDL = """CREATE TABLE IF NOT EXISTS bar_render (
  doc_sha256 TEXT, page_no INTEGER, idx INTEGER, rank INTEGER, text TEXT, cand_method TEXT,
  render_method TEXT, wx0 INTEGER, wy0 INTEGER, w INTEGER, h INTEGER, start_px REAL, offset_px REAL,
  baseline INTEGER, font TEXT, size_px REAL, loglik_ratio REAL, ink BLOB, pred BLOB, created REAL,
  PRIMARY KEY (doc_sha256, page_no, idx, rank))"""

# render window and an ink block in page pixels (bar NV covers x 20..80, y 30..42)
WX0, WY0, WW, WH = 15, 26, 70, 20
INK = (30, 32, 34, 38)          # x0, y0, x1, y1 of full ink (page px)
PRED_GRAY = 128
START, OFFSET = 21.0, 1.0       # gap anchor = 20.0
SCALE = 4


def _png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8), "L").save(buf, "PNG")
    return buf.getvalue()


def _ink():
    a = np.zeros((WH, WW), np.uint8)
    x0, y0, x1, y1 = INK
    a[y0 - WY0:y1 - WY0, x0 - WX0:x1 - WX0] = 255
    return a


def _add_renders(db, idxs=range(len(CAND_PURPOSES)), rank=1, text=None, ink=None, pred=True):
    con = sqlite3.connect(db)
    con.execute(DDL)
    for i in idxs:
        t = text if text is not None else (CAND_TEXT[i] if rank == 1 else f"{CAND_TEXT[i]}x")
        con.execute("INSERT OR REPLACE INTO bar_render VALUES (?,0,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                    (SHA, i, rank, t, "t", "pixels-v2-render-1", WX0, WY0, WW, WH, START, OFFSET, 40,
                     "times", 16.0, 1.25, ink if ink is not None else _png(_ink()),
                     _png(np.full((WH, WW), PRED_GRAY)) if pred else None))
    con.commit()
    con.close()


@pytest.fixture
def rdb(tmp_path):
    db = tmp_path / "r.db"
    _make_cand_db(db)
    _add_renders(db)
    return db


def _px(png, x, y, scale=SCALE, crop=None):
    """Colour of page pixel (x, y) in an overlay PNG of the crop box `crop`."""
    im = Image.open(io.BytesIO(png))
    x0, y0 = crop[0], crop[1]
    return im.getpixel(((x - x0) * scale + scale // 2, (y - y0) * scale + scale // 2))


def test_render_used_and_placed(rdb):
    con = data.connect_ro(rdb)
    png, info = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE, snap=True)
    crop = info["crop_box"]
    assert info["source"] == "pipeline" and info["render_status"] == "ok"
    assert info["render"]["offset_px"] == OFFSET and info["render"]["render_method"] == "pixels-v2-render-1"
    assert "text" not in info["render"]
    assert info["gap_start"] == START - OFFSET and info["gap_end"] == START - OFFSET + 58.5
    assert info["left_pen"] == START
    assert info["snap"] is None and "Snap does not apply" in info["snap_note"]   # snap ignored
    tint = overlay.TEXT_RGBA[:3]
    for x in range(INK[0], INK[2]):
        for y in range(INK[1], INK[3]):
            assert _px(png, x, y, crop=crop) == tint, (x, y)
    # just outside the ink block: page pixels (bar black / paper white), not tinted
    assert _px(png, INK[2], INK[1] + 1, crop=crop) == (0, 0, 0)
    assert _px(png, INK[0] - 1, INK[1] + 1, crop=crop) == (0, 0, 0)
    assert _px(png, INK[0] + 1, 27, crop=crop) == (255, 255, 255)
    # rank 2 has no render: Pillow fallback, labelled
    _, i2 = overlay.overlay_png(con, SHA, 0, NV, 2, SCALE)
    assert i2["source"] == "pillow" and i2["render_status"] == "missing"
    assert i2["render_note"].startswith("approximate (Pillow); no pipeline render")
    con.close()


def test_expected_mode_shows_pred(rdb):
    con = data.connect_ro(rdb)
    png, info = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE, expected=True)
    crop = info["crop_box"]
    assert info["expected_shown"] is True
    g = (PRED_GRAY,) * 3
    for x, y in ((INK[0], INK[1]), (40, 35), (WX0 + 1, WY0), (WX0 + WW - 1, WY0 + WH - 1)):
        assert _px(png, x, y, crop=crop) == g, (x, y)      # the prediction, not the page / tint
    assert _px(png, WX0 - 1, WY0 + 5, crop=crop) == (255, 255, 255)   # outside the window: page
    # on-page layer: expected = opaque prediction in the window, transparent elsewhere
    png, info = overlay.overlay_png(con, SHA, 0, NV, 1, 6, on_page=True, expected=True)
    assert _px(png, 40, 35, 6, crop) == g + (255,)
    assert _px(png, WX0 - 1, WY0 + 5, 6, crop)[3] == 0
    con.close()


def test_on_page_uses_render(rdb):
    con = data.connect_ro(rdb)
    png, info = overlay.overlay_png(con, SHA, 0, NV, 1, 6, on_page=True)
    crop = info["crop_box"]
    assert info["source"] == "pipeline"
    im = Image.open(io.BytesIO(png))
    assert im.mode == "RGBA" and im.getpixel((0, 0))[3] == 0
    assert _px(png, INK[0] + 1, INK[1] + 1, 6, crop) == overlay.PAGE_TEXT_RGBA
    assert _px(png, 60, 35, 6, crop) == overlay.PAGE_FILL_RGBA     # bar painted light, no ink there
    con.close()


def test_overlay_info_reports_renders(rdb):
    con = data.connect_ro(rdb)
    cand = data.bar_candidates(con, SHA, 0, NV)
    info = overlay.overlay_info(con, SHA, 0, NV, cand)
    assert info["n_render"] == 1
    assert [r["status"] for r in info["renders"]] == ["ok", "missing", "missing"]
    assert all("text" not in r for r in info["renders"])
    for rank in (1, 2, 3):
        _, pi = overlay.overlay_png(con, SHA, 0, NV, rank, 2)
        assert pi["left_pen"] == info["left_pens"][rank - 1], rank
    con.close()


def test_stale_text_falls_back(tmp_path):
    db = tmp_path / "s.db"
    _make_cand_db(db)
    _add_renders(db, idxs=[NV], text="Some Other Name")
    con = data.connect_ro(db)
    assert data.bar_render(con, SHA, 0, NV, 1) is None
    assert data.bar_render_lookup(con, SHA, 0, NV, 1) == (None, "stale")
    assert data.bar_render_meta(con, SHA, 0, NV)[1] == {"status": "stale"}
    _, info = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE, expected=True)
    assert info["source"] == "pillow" and info["render_status"] == "stale" and info["expected_shown"] is False
    assert "stale" in info["render_note"]
    con.close()


def test_no_table_and_bad_blob_fall_back(tmp_path):
    db = tmp_path / "n.db"
    _make_cand_db(db)
    con = data.connect_ro(db)
    assert data.bar_render_lookup(con, SHA, 0, NV, 1) == (None, "missing")
    _, info = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE)
    assert info["source"] == "pillow" and info["render_status"] == "missing"
    con.close()
    _add_renders(db, idxs=[NV], ink=b"not a png")
    con = data.connect_ro(db)
    _, info = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE)
    assert info["source"] == "pillow" and info["render_status"] == "invalid"
    con.close()


def test_restricted_and_uncandidated_bars_get_no_render(tmp_path):
    db = tmp_path / "g.db"
    _make_cand_db(db)
    _add_renders(db)                     # a render row for every bar, restricted ones included
    con = data.connect_ro(db)
    for i in range(len(CAND_PURPOSES)):
        assert (data.bar_render(con, SHA, 0, i, 1) is not None) == (i == NV), i
        assert data.bar_render_lookup(con, SHA, 0, i, 1)[1] == ("ok" if i == NV else None), i
        assert (data.bar_render_meta(con, SHA, 0, i) != {}) == (i == NV), i
        for kw in ({}, {"expected": True}, {"on_page": True}, {"on_page": True, "expected": True}):
            assert (overlay.overlay_png(con, SHA, 0, i, 1, 2, **kw) is not None) == (i == NV), (i, kw)
    assert data.bar_render(con, SHA, 0, NV, 9) is None          # rank beyond the stored candidates
    con.close()
    c = sqlite3.connect(db)                                      # no candidates row -> no render
    c.execute("DELETE FROM bar_candidates WHERE idx=?", (NV,))
    c.commit()
    c.close()
    con = data.connect_ro(db)
    assert data.bar_render(con, SHA, 0, NV, 1) is None
    assert data.bar_render_lookup(con, SHA, 0, NV, 1) == (None, None)
    assert overlay.overlay_png(con, SHA, 0, NV, 1, 2) is None
    con.close()


def test_http_gate_with_renders(tmp_path):
    db = tmp_path / "h.db"
    _make_cand_db(db)
    _add_renders(db)
    cfg = vapp.Config(port=0, db=db, manifest=tmp_path / "none.csv", allowed_logins={LOGIN})
    srv = vapp.make_server(cfg)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        for i in range(len(CAND_PURPOSES)):
            code, body = get(srv, f"/api/bar/{SHA}/0/{i}", AUTH)
            assert code == 200 and not _leaks(body), i
            for q in ("", "expected=1", "expected=1&info=1", "info=1", "mode=page&expected=1", "snap=1&info=1"):
                code, body = get(srv, f"/overlay/{SHA}/0/{i}/1.png?{q}", AUTH)
                if i == NV:
                    assert code == 200, q
                    if "info=1" in q:
                        j = json.loads(body)
                        assert j["source"] == "pipeline" and j["snap"] is None
                        assert j["expected_shown"] is ("expected=1" in q)
                else:
                    assert code == 403 and not _leaks(body), (i, q)
        _, body = get(srv, f"/api/bar/{SHA}/0/{NV}", AUTH)
        secs = {s["key"]: s for s in json.loads(body)["sections"]}
        assert secs["overlay"]["data"]["n_render"] == 1
        _, page = get(srv, f"/page/{SHA}/0", AUTH)
        assert b'id="t-expected"' in page
        assert get(srv, f"/overlay/{SHA}/0/{NV}/1.png?expected=1")[0] == 403     # login still required
    finally:
        srv.shutdown()
        srv.server_close()


def test_ink_under_full_bar_cover_is_faint(tmp_path):
    db = tmp_path / "c.db"
    _make_cand_db(db)
    _add_renders(db)
    cov = np.zeros((WH, WW), np.uint8)
    mid = (INK[0] + INK[2]) // 2
    cov[:, :mid - WX0] = 255                       # left half of the ink block: fully hidden
    con = sqlite3.connect(db)
    con.execute("ALTER TABLE bar_render ADD COLUMN cov BLOB")
    con.execute("UPDATE bar_render SET cov = ?", (_png(cov),))
    con.commit()
    con.close()
    con = data.connect_ro(db)
    png, info = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE)
    crop, tint = info["crop_box"], overlay.TEXT_RGBA[:3]
    assert info["hidden_faint"] is True and "Faint ink" in info["note"]
    assert _px(png, INK[0], INK[1] + 1, crop=crop) != tint          # hidden: faint blend over the bar
    assert _px(png, INK[2] - 1, INK[1] + 1, crop=crop) == tint      # (partly) visible: full strength
    # expected mode shows the prediction, no fading
    _, ie = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE, expected=True)
    assert ie["hidden_faint"] is False
    con.close()


def test_render_without_cov_draws_full_strength(rdb):
    con = data.connect_ro(rdb)
    _, info = overlay.overlay_png(con, SHA, 0, NV, 1, SCALE)
    assert info["hidden_faint"] is False and "full strength" in info["note"]
    con.close()
