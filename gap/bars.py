"""Sub-pixel bar rectangles from anti-aliased edge gray levels.

    uv run python -m gap.bars            # all ingested bars -> table bar_geometry

The bars are vector rectangles filled by MuPDF at 96 dpi. MuPDF's anti-aliasing samples each pixel
on a 17 x 15 grid (horizontal x vertical), so a pixel's coverage is n/17 at a vertical edge and
n/15 at a horizontal edge, and gray = bg - coverage * (bg - black) exactly (linear, no gamma; see
`synthetic_linearity`). For every row crossing the left edge,

    x0 = (c + 1) - cov(c - 1) - cov(c)        c = first column with cov > 0.84 (the threshold bbox)

and symmetrically for x1, y0 (per column) and y1. Rows or columns touched by other ink (the pixel
beyond the partial one is not background, or the one inside not full) are skipped. The estimate is
the median; the reported uncertainty is the larger of the per-row spread and the quantisation
half-step (1/34 px horizontally, 1/30 px vertically). MuPDF samples at the start of each 1/17
(1/15) sub-cell, so the raw estimate is biased low by half a step; it is centred.

Linearity is checked on every bar: the fitted rectangle predicts every edge and corner pixel
through the separable coverage model cov = ox * oy; the gray residual (rms) is stored, together
with the residual of a gamma-2.2 alternative.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time

import numpy as np

from render.autofit import DB, connect, list_pages, load_db_page

QX, QY = 17, 15  # MuPDF anti-aliasing sample grid (aa level 8)
METHOD = "aa-edge-v1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS bar_geometry (
    doc_sha256 TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,              -- bars.idx
    x0 REAL, x1 REAL, y0 REAL, y1 REAL,  -- exact rectangle, image px (exclusive right/bottom edges)
    x0_unc REAL, x1_unc REAL, y0_unc REAL, y1_unc REAL,  -- px (max of spread, quantisation half-step)
    n_x0 INTEGER, n_x1 INTEGER, n_y0 INTEGER, n_y1 INTEGER,  -- clean rows/columns used per edge
    width REAL, height REAL,
    black REAL, bg REAL,               -- interior gray and paper gray
    clean INTEGER,                     -- 1 = single rectangle with all four edges measured
    n_parts INTEGER,
    edge_on_grid REAL,                 -- share of partial edge pixels on the 1/17 (1/15) coverage grid
    resid_rms_linear REAL,             -- gray rms of the edge/corner pixels, linear coverage model
    resid_rms_gamma REAL,              -- same with a gamma 2.2 coverage model (should be worse)
    n_resid_px INTEGER,
    method TEXT, updated_at REAL,
    PRIMARY KEY (doc_sha256, page_no, idx)
);
"""


def cov_map(g: np.ndarray, bg: float, black: float) -> np.ndarray:
    return np.clip((bg - g.astype(np.float64)) / max(bg - black, 1.0), 0.0, 1.0)


def overlap(a0: float, a1: float, n: int, origin: int) -> np.ndarray:
    """Overlap of pixel cells [origin+i, origin+i+1) with [a0, a1)."""
    i = origin + np.arange(n, dtype=np.float64)
    return np.clip(np.minimum(i + 1, a1) - np.maximum(i, a0), 0.0, 1.0)


def fit_bar(gray: np.ndarray, x: int, y: int, w: int, h: int, n_parts: int = 1) -> dict:
    H, W = gray.shape
    pad = 3
    rx0, ry0 = max(0, x - pad), max(0, y - pad)
    rx1, ry1 = min(W, x + w + pad), min(H, y + h + pad)
    G = gray[ry0:ry1, rx0:rx1].astype(np.float64)
    inner = gray[y:y + h, x:x + w]
    black = float(np.median(inner[inner < 128])) if (inner < 128).any() else 0.0
    ring = G.copy()
    ring[y - ry0:y - ry0 + h, x - rx0:x - rx0 + w] = -1
    rv = ring[ring >= 200]
    bg = float(np.median(rv)) if rv.size else 255.0
    C = cov_map(G, bg, black)

    def cv(yy, xx):
        if 0 <= yy - ry0 < C.shape[0] and 0 <= xx - rx0 < C.shape[1]:
            return float(C[yy - ry0, xx - rx0])
        return 0.0

    lv, rvv, tv, bv = [], [], [], []
    on_grid, n_partial = 0, 0

    def grid_ok(c, q):
        nonlocal on_grid, n_partial
        if 0.02 < c < 0.98:
            n_partial += 1
            if abs(c * q - round(c * q)) * (bg - black) / q <= 1.01 or abs(c * q - round(c * q)) < 0.07:
                on_grid += 1

    for yy in range(y, y + h):
        a, b, i1 = cv(yy, x - 2), cv(yy, x - 1), cv(yy, x + 1)
        c0 = cv(yy, x)
        if a < 0.02 and i1 > 0.98 and c0 > 0.5:
            lv.append(x + 1 - b - c0)
            grid_ok(b if b > 0.02 else c0, QX)
        a, b, i1 = cv(yy, x + w + 1), cv(yy, x + w), cv(yy, x + w - 2)
        c0 = cv(yy, x + w - 1)
        if a < 0.02 and i1 > 0.98 and c0 > 0.5:
            rvv.append(x + w - 1 + c0 + b)
            grid_ok(b if b > 0.02 else c0, QX)
    for xx in range(x, x + w):
        a, b, i1 = cv(y - 2, xx), cv(y - 1, xx), cv(y + 1, xx)
        c0 = cv(y, xx)
        if a < 0.02 and i1 > 0.98 and c0 > 0.5:
            tv.append(y + 1 - b - c0)
            grid_ok(b if b > 0.02 else c0, QY)
        a, b, i1 = cv(y + h + 1, xx), cv(y + h, xx), cv(y + h - 2, xx)
        c0 = cv(y + h - 1, xx)
        if a < 0.02 and i1 > 0.98 and c0 > 0.5:
            bv.append(y + h - 1 + c0 + b)
            grid_ok(b if b > 0.02 else c0, QY)

    def est(vals, default, q):
        if not vals:
            return float(default), None, 0
        # MuPDF samples at the left/top of each 1/q sub-cell, so n/q coverage puts the edge
        # uniformly in [est, est + 1/q): centre it (verified by synthetic_linearity)
        v = np.asarray(vals) + 0.5 / q
        m = float(np.median(v))
        spread = float(np.median(np.abs(v - m))) * 1.4826
        return m, max(spread, 0.5 / q), len(vals)

    x0, x0u, nx0 = est(lv, x, QX)
    x1, x1u, nx1 = est(rvv, x + w, QX)
    y0, y0u, ny0 = est(tv, y, QY)
    y1, y1u, ny1 = est(bv, y + h, QY)

    # linearity: predict the whole region with the separable coverage model
    # the raw (uncentred) edges reproduce MuPDF's n/q coverages exactly under area overlap
    ox = overlap(x0 - 0.5 / QX, x1 - 0.5 / QX, C.shape[1], rx0)
    oy = overlap(y0 - 0.5 / QY, y1 - 0.5 / QY, C.shape[0], ry0)
    P = np.outer(oy, ox)
    # residual on pixels at the rectangle boundary (partial in the model or observed), not text ink
    # pixels the model says are partially covered (edge and corner pixels), minus other ink
    edge = (P > 0.005) & (P < 0.995)
    clean = edge & (np.abs(C - P) < 0.35)
    n_res = int(clean.sum())
    if n_res:
        g_lin = bg - P * (bg - black)
        g_gam = bg - (P ** (1 / 2.2)) * (bg - black)
        r_lin = float(np.sqrt(np.mean((G[clean] - np.rint(g_lin[clean])) ** 2)))
        r_gam = float(np.sqrt(np.mean((G[clean] - np.rint(g_gam[clean])) ** 2)))
    else:
        r_lin = r_gam = None
    return {
        "x0": round(x0, 4), "x1": round(x1, 4), "y0": round(y0, 4), "y1": round(y1, 4),
        "x0_unc": None if x0u is None else round(x0u, 4), "x1_unc": None if x1u is None else round(x1u, 4),
        "y0_unc": None if y0u is None else round(y0u, 4), "y1_unc": None if y1u is None else round(y1u, 4),
        "n_x0": nx0, "n_x1": nx1, "n_y0": ny0, "n_y1": ny1,
        "width": round(x1 - x0, 4), "height": round(y1 - y0, 4), "black": black, "bg": bg,
        "clean": int(n_parts == 1 and min(nx0, nx1, ny0, ny1) > 0), "n_parts": n_parts,
        "edge_on_grid": round(on_grid / n_partial, 4) if n_partial else None,
        "resid_rms_linear": r_lin, "resid_rms_gamma": r_gam, "n_resid_px": n_res,
    }


def synthetic_linearity(n: int = 40, seed: int = 0) -> dict:
    """Draw rectangles at random sub-pixel positions with PyMuPDF, rasterise at 96 dpi like the corpus,
    and measure how well fit_bar recovers the true edges."""
    import pymupdf

    rng = np.random.default_rng(seed)
    doc = pymupdf.open()
    pg = doc.new_page(width=612, height=792)
    truth = []
    for i in range(n):
        col, row = i % 5, i // 5
        x0 = 20 + col * 150 + rng.uniform(0, 10)
        y0 = 20 + row * 40 + rng.uniform(0, 10)
        x1 = x0 + rng.uniform(8, 120)
        y1 = y0 + rng.uniform(12, 24)
        pg.draw_rect(pymupdf.Rect(x0 * 0.75, y0 * 0.75, x1 * 0.75, y1 * 0.75), color=None, fill=(0, 0, 0), width=0)
        truth.append((x0, x1, y0, y1))
    pix = pg.get_pixmap(dpi=96, colorspace=pymupdf.csGRAY, alpha=False)
    g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    errs = {"x0": [], "x1": [], "y0": [], "y1": []}
    lin, gam = [], []
    for x0, x1, y0, y1 in truth:
        bx, by = int(math.floor(x0 + 0.5)), int(math.floor(y0 + 0.5))
        sub = g[int(y0) - 1:int(y1) + 2, int(x0) - 1:int(x1) + 2] < 40
        ys, xs = np.nonzero(sub)
        bx, by = int(x0) - 1 + xs.min(), int(y0) - 1 + ys.min()
        bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        f = fit_bar(g, bx, by, bw, bh)
        for k, t in zip(("x0", "x1", "y0", "y1"), (x0, x1, y0, y1)):
            errs[k].append(f[k] - t)
        lin.append(f["resid_rms_linear"])
        gam.append(f["resid_rms_gamma"])
    out = {k: {"mean": float(np.mean(v)), "max_abs": float(np.max(np.abs(v))), "rms": float(np.sqrt(np.mean(np.square(v))))}
           for k, v in errs.items()}
    out["resid_rms_linear_mean"] = float(np.mean(lin))
    out["resid_rms_gamma_mean"] = float(np.mean(gam))
    return out


def run(db=DB, doc: str | None = None) -> dict:
    con = connect(db, readonly=False)
    con.executescript(SCHEMA)
    pages = list_pages(con, doc)
    n, t0 = 0, time.time()
    rows_all = []
    for sha, _name, pno in pages:
        bars = con.execute("SELECT idx, x, y, w, h, n_parts FROM bars WHERE doc_sha256=? AND page_no=?",
                           (sha, pno)).fetchall()
        if not bars:
            continue
        page = load_db_page(con, sha, pno)
        rows = []
        for idx, x, y, w, h, npart in bars:
            f = fit_bar(page.gray, x, y, w, h, npart or 1)
            rows.append((sha, pno, idx, f["x0"], f["x1"], f["y0"], f["y1"], f["x0_unc"], f["x1_unc"], f["y0_unc"],
                         f["y1_unc"], f["n_x0"], f["n_x1"], f["n_y0"], f["n_y1"], f["width"], f["height"], f["black"],
                         f["bg"], f["clean"], f["n_parts"], f["edge_on_grid"], f["resid_rms_linear"],
                         f["resid_rms_gamma"], f["n_resid_px"], METHOD, time.time()))
            rows_all.append(f)
        with con:
            con.executemany(f"INSERT OR REPLACE INTO bar_geometry VALUES ({','.join('?' * 27)})", rows)
        n += len(rows)
    con.close()
    clean = [f for f in rows_all if f["clean"]]
    summ = {
        "bars": n, "clean": len(clean), "secs": round(time.time() - t0, 1),
        "edge_on_grid_mean": float(np.mean([f["edge_on_grid"] for f in rows_all if f["edge_on_grid"] is not None])),
        "resid_rms_linear_median": float(np.median([f["resid_rms_linear"] for f in clean if f["resid_rms_linear"] is not None])),
        "resid_rms_gamma_median": float(np.median([f["resid_rms_gamma"] for f in clean if f["resid_rms_gamma"] is not None])),
        "x_unc_median": float(np.median([u for f in clean for u in (f["x0_unc"], f["x1_unc"])])),
        "x_unc_p95": float(np.percentile([u for f in clean for u in (f["x0_unc"], f["x1_unc"])], 95)),
        "y_unc_median": float(np.median([u for f in clean for u in (f["y0_unc"], f["y1_unc"])])),
    }
    return summ


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m gap.bars")
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--doc")
    ap.add_argument("--synthetic", action="store_true", help="only run the synthetic edge-recovery check")
    a = ap.parse_args(argv)
    from pathlib import Path
    out = Path("data/gap")
    out.mkdir(parents=True, exist_ok=True)
    syn = synthetic_linearity()
    print("synthetic:", json.dumps(syn, indent=1))
    if a.synthetic:
        return
    s = run(a.db, a.doc)
    s["synthetic"] = syn
    (out / "bar_geometry_summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
