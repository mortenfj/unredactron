"""Pipeline renders of each cleared bar's top candidates, for the viewer (table bar_render).

The viewer's own Pillow drawing is a second renderer: it differs from what the pixel scorer tested by
up to ~1.5 px in width, a few px in pen and in baseline (owner review of 20 bars, 2026-12-20). This job
renders prefix + candidate + suffix with the scorer's own renderer (evidence.pixels: FreeType at the
fitted font/size, quantised pens, the fitted line baseline) at the scorer's best start pen, in the
scorer's own window, and stores two small images per candidate:

  ink   the hidden text's ink coverage alone (0 none .. 255 full)
  pred  the page gray the pipeline predicts there (bar + visible runs + hidden text)
  cov   the fitted bar's coverage of each window pixel (0 .. 255); 255 = fully hidden, so the viewer can
        draw ink there faint and ink the bar leaves (partly) uncovered bright

Only bars with a bar_candidates row (cleared by the purpose gate) are rendered; nothing else is read
out of the page. Rows are keyed by the candidate's stored rank and carry its text, so the viewer can
tell when a render is stale.

    uv run python -m candidates.renders [--shard i/n] [--doc EFTA...] [--k 5] [--redo]
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import time

import numpy as np
from PIL import Image

from render.autofit import DB, load_db_page

from . import generate as G

RENDER_METHOD = "pixels-v3-render-2"
K = 5

DDL = """CREATE TABLE IF NOT EXISTS bar_render (
  doc_sha256 TEXT, page_no INTEGER, idx INTEGER, rank INTEGER, text TEXT, cand_method TEXT,
  render_method TEXT, wx0 INTEGER, wy0 INTEGER, w INTEGER, h INTEGER, start_px REAL, offset_px REAL,
  baseline INTEGER, font TEXT, size_px REAL, loglik_ratio REAL, ink BLOB, pred BLOB, created REAL,
  cov BLOB, PRIMARY KEY (doc_sha256, page_no, idx, rank))"""


def ensure_table(con) -> None:
    con.execute(DDL)
    if "cov" not in {r[1] for r in con.execute("PRAGMA table_info(bar_render)")}:
        con.execute("ALTER TABLE bar_render ADD COLUMN cov BLOB")
    con.commit()


def _png(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8), "L").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def render_bar(page, bar: dict, row: dict, k: int = K) -> list[dict]:
    """Renders of the top k fitting candidates of one bar (stored order), [] when no scene."""
    from evidence import pixels as PX
    from gap.measure import estimate
    cands = [(i + 1, c) for i, c in enumerate(json.loads(row["candidates"] or "[]"))
             if isinstance(c, dict) and c.get("fits")][:k]
    if not cands:
        return []
    est = estimate(page, bar)
    if not est or not est.get("font"):
        return []
    ctx = PX.context_from_page(page, bar, est, row["font"])
    if ctx is None:
        return []
    pre, suf = row["prefix"] or "", row["suffix"] or ""
    texts = [c["text"] for _, c in cands]
    scene = PX.best_scene(page.gray, bar, ctx, texts, pre, suf, None, PX.DEFAULT_NOISE, est.get("sigma_px"))
    an0 = None
    out = []
    for rank, c in cands:
        full = pre + c["text"] + suf
        hid = PX.hidden_layout(scene.ctx.spec, full, scene.ctx.left_char, scene.ctx.right_char)
        r = PX.score_text(scene, full)
        start = float(r["best_start"])
        ink = np.zeros_like(scene.obs, dtype=np.float64)
        PX._place(scene.ctx.spec, hid.gids, PX._qpens(start + hid.rel, scene.ctx.spec.subpixel),
                  scene.ctx.baseline, ink, scene.wx0, scene.wy0)
        pred = PX.predict(scene, hid, start)
        if an0 is None:
            an0 = start - float(r["best_offset_px"])
        h, w = scene.obs.shape
        out.append({"rank": rank, "text": c["text"], "wx0": int(scene.wx0), "wy0": int(scene.wy0), "w": int(w),
                    "h": int(h), "start_px": round(start, 4), "offset_px": round(float(r["best_offset_px"]), 4),
                    "baseline": int(scene.ctx.baseline), "font": row["font"], "size_px": row["size_px"],
                    "loglik_ratio": c.get("loglik_ratio"), "ink": _png(ink), "pred": _png(pred),
                    "cov": _png(scene.B * 255.0)})
    return out


def run(db=DB, doc: str | None = None, shard: tuple[int, int] = (0, 1), k: int = K, redo: bool = False) -> dict:
    con = sqlite3.connect(db, timeout=300)
    con.row_factory = sqlite3.Row
    ensure_table(con)
    bars = {(b["doc_sha256"], b["page_no"], b["idx"]): b for b in G.cleared_bars(con, doc)}
    rows = [dict(r) for r in con.execute(
        "SELECT doc_sha256, page_no, idx, method, font, size_px, prefix, suffix, candidates FROM bar_candidates "
        "WHERE status = 'ok' ORDER BY doc_sha256, page_no, idx")]
    rows = [r for r in rows if (r["doc_sha256"], r["page_no"], r["idx"]) in bars]
    pages = sorted({(r["doc_sha256"], r["page_no"]) for r in rows})
    i, n = shard
    mine = set(pages[i::n])
    have = {(r[0], r[1], r[2]): r[3] for r in con.execute(
        "SELECT doc_sha256, page_no, idx, cand_method || '|' || render_method || '|' || group_concat(text, '|') "
        "FROM bar_render GROUP BY doc_sha256, page_no, idx")}
    t0, n_bars, n_rend, n_skip, n_fail = time.time(), 0, 0, 0, 0
    page_key, page = None, None
    for r in rows:
        key = (r["doc_sha256"], r["page_no"], r["idx"])
        if (key[0], key[1]) not in mine:
            continue
        if not redo and key in have and have[key].startswith(f"{r['method']}|{RENDER_METHOD}|"):
            n_skip += 1
            continue
        if page_key != key[:2]:
            page_key, page = key[:2], load_db_page(con, *key[:2])
        try:
            rs = render_bar(page, bars[key], r, k)
        except Exception:  # noqa: BLE001 - one bad bar must not stop the run
            rs, n_fail = [], n_fail + 1
        con.execute("DELETE FROM bar_render WHERE doc_sha256=? AND page_no=? AND idx=?", key)
        for x in rs:
            con.execute("INSERT INTO bar_render (doc_sha256, page_no, idx, rank, text, cand_method, render_method, "
                        "wx0, wy0, w, h, start_px, offset_px, baseline, font, size_px, loglik_ratio, ink, pred, "
                        "created, cov) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (*key, x["rank"], x["text"], r["method"], RENDER_METHOD, x["wx0"], x["wy0"], x["w"], x["h"],
                         x["start_px"], x["offset_px"], x["baseline"], x["font"], x["size_px"], x["loglik_ratio"],
                         x["ink"], x["pred"], time.time(), x["cov"]))
        con.commit()
        n_bars += 1
        n_rend += len(rs)
        if n_bars % 50 == 0:
            print(f"  {n_bars} bars, {n_rend} renders, {time.time() - t0:.0f}s", flush=True)
    con.close()
    return {"bars": n_bars, "renders": n_rend, "skipped_current": n_skip, "failed": n_fail,
            "secs": round(time.time() - t0)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m candidates.renders")
    ap.add_argument("--doc")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    i, n = (int(x) for x in a.shard.split("/"))
    print(json.dumps(run(doc=a.doc, shard=(i, n), k=a.k, redo=a.redo), indent=1))


if __name__ == "__main__":
    main()
