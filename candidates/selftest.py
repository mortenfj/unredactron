"""Corpus self-test for candidate generation: hide VISIBLE text, check that the truth still fits.

    uv run python -m candidates.selftest --n 200         # aggregate numbers only
    uv run python -m candidates.selftest --e2e --n 300   # end-to-end pipeline test (candidates.e2e)

Default source ("fit"): spans of 1-2 words inside well-fitted text runs (render.autofit output,
quality exact/good); the truth is the fitted, OCR-corrected text, and its true pens are recorded.
Source "ocr": visible email tokens and attested multi-token names straight from OCR.

For each sample, a copy of the page image gets a solid bar painted over the word's ink
(padding drawn like the synthetic benchmark: 55 % padded 0.25-3 px, else flush), the word is removed
from the OCR words, and the same estimator + width check as candidates.generate runs. Measures, on
real corpus fonts and layouts:

  covered   the true string fits (|width - gap| <= tol)
  in_pool   the true string is in the slot's pool (lexicon coverage)
  n_fit     ambiguity (pool entries that fit)

Only visible text is used, nothing is written to the database, and only aggregates are printed.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sqlite3
import time
from dataclasses import replace

import numpy as np

from bench.widths import Dictionary
from render.autofit import DB, load_db_page, spec_for

from . import pool as P
from .generate import MIN_TOL, blanks, dictionary

EMAIL_TOKEN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def sample_targets(con, n: int, seed: int) -> list[dict]:
    """Visible email tokens and attested multi-token names (as consecutive words on one line)."""
    rng = random.Random(seed)
    pages = con.execute("SELECT DISTINCT doc_sha256, page_no FROM words").fetchall()
    rng.shuffle(pages)
    idx = P.name_index()
    out: list[dict] = []
    for sha, pg in pages:
        ws = con.execute("SELECT idx, text, x0, y0, x1, y1, line_id FROM words WHERE doc_sha256=? AND page_no=? "
                         "AND line_id IS NOT NULL ORDER BY line_id, x0", (sha, pg)).fetchall()
        by_line = collections.defaultdict(list)
        for w in ws:
            by_line[w[6]].append(w)
        found = []
        for lid, lw in by_line.items():
            for j, w in enumerate(lw):
                if EMAIL_TOKEN.match(w[1] or ""):
                    found.append(("email", [w]))
                if j + 1 < len(lw):
                    pair = lw[j:j + 2]
                    if all((t[1] or "")[:1].isupper() for t in pair) and \
                            " ".join(P.norm_tokens(" ".join(t[1] for t in pair))) in idx and \
                            pair[1][2] - pair[0][4] < 12:
                        found.append(("name", pair))
        if found:
            kind, words = rng.choice(found)
            out.append({"sha": sha, "page": pg, "kind": kind, "words": words})
        if len(out) >= n:
            break
    return out


def sample_targets_fit(con, n: int, seed: int) -> list[dict]:
    """Spans of 1-2 words inside well-fitted runs (data/render/corpus_fit.parquet, quality exact/good).

    The truth is the FITTED text (OCR corrected by the renderer fit) and its pens, so OCR errors do
    not count as gap errors. A span is used only when every visible word next to it on the line is in
    the same run (its pens are then known)."""
    import pandas as pd
    fit = pd.read_parquet(P.ROOT / "data" / "render" / "corpus_fit.parquet",
                          columns=["sha", "page", "line_id", "quality", "words_json"])
    good = fit[fit.quality.isin(["exact", "good"])].sample(frac=1.0, random_state=seed)
    rng = random.Random(seed)
    idx = P.name_index()
    out, seen_pages = [], collections.Counter()
    excluded = collections.Counter()
    for r in good.itertuples():
        if seen_pages[(r.sha, r.page)] >= 2:
            continue
        ws = json.loads(r.words_json)
        if not ws:
            continue
        j = rng.randrange(len(ws))
        k = min(len(ws), j + rng.choice([1, 1, 2]))
        span = ws[j:k]
        text = " ".join(w["text"] for w in span)
        if len(text) < 3 or any(not w["text"] for w in span):
            continue
        line_words = con.execute("SELECT idx, x0, x1 FROM words WHERE doc_sha256=? AND page_no=? AND line_id=?",
                                 (r.sha, int(r.page), int(r.line_id))).fetchall()
        run_idx = {w["idx"] for w in ws}
        span_idx = {w["idx"] for w in span}
        sx0 = min(x0 for i, x0, _ in line_words if i in span_idx) if line_words else None
        sx1 = max(x1 for i, _, x1 in line_words if i in span_idx) if line_words else None
        if sx0 is None:
            continue
        left_vis = [i for i, x0, x1 in line_words if x1 <= sx0 + 1 and i not in span_idx]
        right_vis = [i for i, x0, x1 in line_words if x0 >= sx1 - 1 and i not in span_idx]
        if not left_vis and not right_vis:
            excluded["alone_on_line"] += 1   # no visible text on the line: no gap to measure (Phase 2 scope)
            continue
        if (left_vis and j == 0) or (right_vis and k == len(ws)) or \
                any(i not in run_idx for i in left_vis[-1:] + right_vis[:1]):
            continue
        kind = "email" if EMAIL_TOKEN.match(text) else ("name" if " ".join(P.norm_tokens(text)) in idx else "word")
        out.append({"sha": r.sha, "page": int(r.page), "kind": kind, "line_id": int(r.line_id), "truth": text,
                    "hidden": sorted(span_idx),
                    "true_l": ws[j - 1]["pen1"] if j > 0 else span[0]["pen0"],
                    "true_r": ws[k]["pen0"] if k < len(ws) else span[-1]["pen1"],
                    "closed": j > 0 and k < len(ws),
                    "span_pen0": span[0]["pen0"], "span_pen1": span[-1]["pen1"],
                    "left_text": ws[j - 1]["text"] if j > 0 else None,
                    "right_text": ws[k]["text"] if k < len(ws) else None})
        seen_pages[(r.sha, r.page)] += 1
        if len(out) >= n:
            break
    print(f"sample frame exclusions: {dict(excluded)}", flush=True)
    return out


def ink_extent(gray: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int] | None:
    ya, yb = max(0, int(y0)), min(gray.shape[0], int(np.ceil(y1)) + 1)
    xa, xb = max(0, int(x0) - 2), min(gray.shape[1], int(np.ceil(x1)) + 2)
    sub = gray[ya:yb, xa:xb] < 160
    cols, rows = np.flatnonzero(sub.any(0)), np.flatnonzero(sub.any(1))
    if not len(cols):
        return None
    return xa + int(cols[0]), ya + int(rows[0]), xa + int(cols[-1]) + 1, ya + int(rows[-1]) + 1


def paint_bar(gray: np.ndarray, x0f: float, x1f: float, y0: int, y1: int) -> np.ndarray:
    """Solid black bar from x0f to x1f (fractional) with area-coverage anti-aliasing at the
    left/right edges, rows y0..y1-1 (as a vector renderer draws a filled rectangle)."""
    g = gray.astype(np.float32)
    a, b = int(np.floor(x0f)), int(np.floor(x1f))
    if a == b:
        g[y0:y1, a] *= 1.0 - (x1f - x0f)
    else:
        g[y0:y1, a] *= 1.0 - (a + 1 - x0f)          # partly covered left column
        g[y0:y1, a + 1:b] = 0.0
        if x1f > b:
            g[y0:y1, b] *= 1.0 - (x1f - b)          # partly covered right column
    return np.clip(np.round(g), 0, 255).astype(np.uint8)


def run(n: int = 200, seed: int = 7, db=DB, source: str = "fit", style: str = "corpus") -> dict:
    from gap.measure import estimate

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=120)
    con.execute("PRAGMA busy_timeout = 120000")
    rng = np.random.default_rng(seed)
    targets = sample_targets_fit(con, n, seed) if source == "fit" else sample_targets(con, n, seed)
    res = []
    t0 = time.time()
    for k, t in enumerate(targets):
        try:
            page = load_db_page(con, t["sha"], t["page"])
        except sqlite3.OperationalError:
            continue
        if source == "fit":
            hid = set(t["hidden"])
            ws = [(w.idx, w.text, w.x0, w.y0, w.x1, w.y1, w.line_id) for w in page.words if w.idx in hid]
            truth = t["truth"]
        else:
            ws = t["words"]
            truth = " ".join(w[1] for w in ws)
        if not ws:
            continue
        ext = ink_extent(page.gray, min(w[2] for w in ws), min(w[3] for w in ws),
                         max(w[4] for w in ws), max(w[5] for w in ws))
        if ext is None:
            continue
        if style == "corpus" and source == "fit":
            # corpus closed bars sit on the hidden text's advance box (median padding ~0 px on both
            # sides, bar_gap pad_left_px/pad_right_px), drawn with fractional anti-aliased edges
            pl = pr = 0.0
            hx0, hx1 = t["span_pen0"], t["span_pen1"]
            y0, y1 = ext[1] - 1, ext[3] + 1
            gray = paint_bar(page.gray, hx0, hx1, y0, y1)
            x0, x1 = int(np.floor(hx0)), int(np.ceil(hx1))
        else:
            pl, pr = [(float(rng.uniform(0.25, 3.0)) if rng.random() < 0.55 else 0.0) for _ in range(2)]
            x0, y0, x1, y1 = int(round(ext[0] - pl)), ext[1] - 1, int(round(ext[2] + pr)), ext[3] + 1
            gray = page.gray.copy()
            gray[y0:y1, x0:x1] = 0
        hidden = {w[0] for w in ws}
        words = [w for w in page.words if w.idx not in hidden]
        line = sorted((w for w in words if w.line_id == ws[0][6]), key=lambda w: w.x0)
        lt = next((w.text for w in reversed(line) if w.x1 <= x0 + 1), None)
        rt = next((w.text for w in line if w.x0 >= x1 - 1), None)
        if source == "fit":  # fitted (OCR-corrected) neighbour text
            lt, rt = t["left_text"] or lt, t["right_text"] or rt
        page2 = replace(page, gray=gray, words=words)
        bar = {"idx": 0, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "line_id": ws[0][6], "n_parts": 1}
        r = {"kind": t["kind"], "ok": False}
        try:
            est = estimate(page2, bar)
            if not est:
                r["fail"] = "no_estimate"
            elif not est.get("font"):
                r["fail"] = f"no_font:{est.get('status')}"
        except Exception as e:  # noqa: BLE001
            est, r["fail"] = None, f"error:{type(e).__name__}"
        if est and est.get("font") and np.isfinite(est["width_px"]):
            slot = t["kind"]
            pre, suf, right = blanks(slot, lt, rt, est)
            spec = spec_for(est["font"], float(est["size_px"]))
            tol = max(MIN_TOL, 2 * float(est["sigma_px"]))
            wt = float(Dictionary([truth], spec).gap_widths(pre, suf, right)[0])
            if slot in ("email", "name"):
                pool, d = dictionary(slot, est["font"], float(est["size_px"]))
                n_fit = int((np.abs(d.gap_widths(pre, suf, right) - est["width_px"]) <= tol).sum())
                in_pool = truth in d.index
            else:
                n_fit, in_pool = None, None
            r.update(style=style, ok=True, font=est["font"], status=est.get("status"), err=wt - est["width_px"], tol=tol,
                     covered=abs(wt - est["width_px"]) <= tol, in_pool=in_pool,
                     n_fit=n_fit, sigma=float(est["sigma_px"]), pre=pre, suf=suf, has_right=right is not None,
                     lt_end=(lt or "")[-1:], rt_start=(rt or "")[:1], pad=(round(pl, 2), round(pr, 2)),
                     est_l=est["left_px"], est_r=est.get("right_px"), est_w=est["width_px"],
                     true_l=t.get("true_l"), true_r=t.get("true_r"), closed=t.get("closed"),
                     size=float(est["size_px"]), n_chars=len(truth))
        res.append(r)
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(targets)} {time.time() - t0:.0f}s", flush=True)
            _save(res, style)
    con.close()
    _save(res, style)
    return summarize(res)


def _save(res: list[dict], style: str = "corpus") -> None:
    import pandas as pd
    out = P.ROOT / "data" / "candidates" / f"selftest_rows_{style}.parquet"   # local only (data/ is gitignored)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res).to_parquet(out, index=False)


def summarize(res: list[dict]) -> dict:
    out: dict = {"samples": len(res), "estimated": sum(r["ok"] for r in res)}
    ok = [r for r in res if r["ok"]]
    for key, grp in [("all", ok)] + [(f"kind={k}", [r for r in ok if r["kind"] == k]) for k in ("email", "name", "word")] + \
            [(f"font={f}", [r for r in ok if r["font"] == f]) for f in sorted({r["font"] for r in ok})] + \
            [(f"status={s}", [r for r in ok if r["status"] == s]) for s in sorted({str(r["status"]) for r in ok})]:
        if not grp:
            continue
        e = np.abs([r["err"] for r in grp])
        nf = [r["n_fit"] for r in grp if r["n_fit"] is not None]
        out[key] = {"n": len(grp), "covered": round(float(np.mean([r["covered"] for r in grp])), 3),
                    "within_1px": round(float((e <= 1).mean()), 3), "median_abs_err": round(float(np.median(e)), 3),
                    "in_pool": (round(float(np.mean([r["in_pool"] for r in grp if r["in_pool"] is not None])), 3)
                                if any(r["in_pool"] is not None for r in grp) else None),
                    "median_n_fit": float(np.median(nf)) if nf else None}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m candidates.selftest")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--style", choices=["corpus", "bench"], default="corpus",
                    help="corpus: bar on the hidden span's advance box with AA edges (measured corpus style); "
                         "bench: ink box + random padding like the synthetic benchmark")
    ap.add_argument("--source", choices=["fit", "ocr"], default="fit",
                    help="fit: spans of well-fitted runs, truth = fitted text (default); ocr: OCR emails/names")
    ap.add_argument("--e2e", action="store_true", help="end-to-end pipeline self-test (candidates.e2e)")
    ap.add_argument("--shard", default="0/1", help="e2e: i/n, run every n-th sample")
    ap.add_argument("--summarize", action="store_true", help="e2e: merge shard rows and print the report")
    ap.add_argument("--n-rerank", type=int, help="e2e: pixel-scored nearest fits per bar")
    ap.add_argument("--tag", default="", help="e2e: row file tag")
    ap.add_argument("--bar-style", choices=["line_box", "ink"], default="line_box",
                    help="e2e: bars on the font line box like real bars (tips show), or whole rows past the ink")
    ap.add_argument("--edge-style", choices=["real", "model"], default="real",
                    help="e2e: bar edge pixels off by a few levels as measured on real bars, or exactly as modelled")
    ap.add_argument("--sigma-edge", type=float, help="e2e: pixel scorer sd for partly covered pixels (default: off)")
    a = ap.parse_args(argv)
    if a.e2e:
        from . import e2e
        from .generate import N_RERANK
        e2e.BAR_STYLE = a.bar_style
        e2e.EDGE_STYLE = a.edge_style
        if a.sigma_edge is not None:
            from evidence import pixels as PX
            PX.DEFAULT_NOISE.sigma_edge = a.sigma_edge
        if not a.summarize:
            i, k = (int(x) for x in a.shard.split("/"))
            e2e.run(a.n, a.seed, (i, k), n_rerank=a.n_rerank or N_RERANK, tag=a.tag)
        if a.summarize or a.shard == "0/1":
            e2e.report(a.tag)
        return
    run(a.n, a.seed, source=a.source, style=a.style)


if __name__ == "__main__":
    main()
