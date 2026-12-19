"""Pixel evidence on real corpus pages: hide VISIBLE text under painted bars (candidates.selftest).

    uv run python -m evidence.selftest --n 150

Same sampling and painting as candidates.selftest (visible email tokens and attested two-token
names; solid bar over the word's ink box, 55 % padded 0.25-3 px per side, else flush; integer
edges, one row above/below the ink). The name/email pools are large (thousands of entries fit a
gap), so the test is relative: when the truth fits, it is scored together with N_RERANK - 1
width-fitting pool entries drawn at random, and its rank among them is compared for width only,
pixels only and width + pixels. Only visible text is used, nothing is written to the database, and only
aggregate numbers are printed. Painted bars have integer edges and overwrite the pixels (no
anti-aliased bar edge), so this checks the renderer/noise model on real fonts and layouts rather
than the bar-edge model.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from dataclasses import replace

import numpy as np

from render.autofit import DB, load_db_page

N_RERANK = 60


def run(n: int = 150, seed: int = 11, db=DB) -> dict:
    from candidates.generate import blanks, dictionary
    from candidates.selftest import ink_extent, sample_targets
    from evidence import pixels as PX
    from gap.measure import estimate

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=300)
    rng = np.random.default_rng(seed)
    targets = sample_targets(con, n, seed)
    rows = []
    t0 = time.time()
    for k, t in enumerate(targets):
        page = load_db_page(con, t["sha"], t["page"])
        ws = t["words"]
        truth = " ".join(w[1] for w in ws)
        ext = ink_extent(page.gray, min(w[2] for w in ws), min(w[3] for w in ws),
                         max(w[4] for w in ws), max(w[5] for w in ws))
        if ext is None:
            continue
        pl, pr = [(float(rng.uniform(0.25, 3.0)) if rng.random() < 0.55 else 0.0) for _ in range(2)]
        x0, y0, x1, y1 = int(round(ext[0] - pl)), ext[1] - 1, int(round(ext[2] + pr)), ext[3] + 1
        gray = page.gray.copy()
        gray[y0:y1, x0:x1] = 0
        hidden = {w[0] for w in ws}
        words = [w for w in page.words if w.idx not in hidden]
        line = sorted((w for w in words if w.line_id == ws[0][6]), key=lambda w: w.x0)
        lt = next((w.text for w in reversed(line) if w.x1 <= x0 + 1), None)
        rt = next((w.text for w in line if w.x0 >= x1 - 1), None)
        page2 = replace(page, gray=gray, words=words)
        bar = {"idx": 0, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "line_id": ws[0][6], "n_parts": 1}
        r = {"kind": t["kind"], "ok": False, "flush": pl == 0 and pr == 0, "pad_side": int(pl > 0) + int(pr > 0)}
        try:
            est = estimate(page2, bar)
        except Exception:  # noqa: BLE001
            est = None
        if not (est and est.get("font") and np.isfinite(est["width_px"])):
            rows.append(r)
            continue
        slot = t["kind"]
        pre, suf, right = blanks(slot, lt, rt, est)
        pool, d = dictionary(slot, est["font"], float(est["size_px"]))
        if truth not in d.index:
            r["status"] = "not_in_pool"
            rows.append(r)
            continue
        err = d.gap_widths(pre, suf, right) - est["width_px"]
        sig = float(est["sigma_px"] or 0.5)
        tol = max(0.5, 2 * sig)
        ti_pool = d.index[truth]
        fit = np.flatnonzero(np.abs(err) <= tol)
        r.update(ok=True, font=est["font"], covered=bool(abs(err[ti_pool]) <= tol), n_fit=int(len(fit)))
        if not r["covered"] or len(fit) < 2:
            rows.append(r)
            continue
        # the truth among N_RERANK - 1 width-fitting peers drawn at random (the pools are large)
        others = fit[fit != ti_pool]
        peers = rng.choice(others, size=min(N_RERANK - 1, len(others)), replace=False)
        idx = np.concatenate([[ti_pool], peers])
        top = [d.words[i] for i in idx]
        ti = 0
        ctx = PX.context_from_page(page2, bar, est)
        if ctx is None:
            r["ok"] = False
            rows.append(r)
            continue
        t1 = time.time()
        res = PX.score_candidates(gray, bar, est, top, ctx, pre, suf)
        llr = np.array([x["loglik_ratio"] for x in res])
        comb = PX.combine(err[idx], sig, llr)
        w = -np.abs(err[idx])
        rk = lambda s: float((s > s[ti] + 1e-9).sum() + ((np.abs(s - s[ti]) <= 1e-9).sum() + 1) / 2)  # noqa: E731
        r.update(width_rank=rk(w), comb_rank=rk(comb), pixel_rank=rk(llr), truth_scored=True,
                 truth_llr=float(llr[ti]), n_peers=len(top) - 1,
                 peers_pruned=float(np.mean(llr[1:] < -3)), peers_llr_gt_truth=float(np.mean(llr[1:] > llr[ti])),
                 n_px=res[0]["n_px"], secs=time.time() - t1, quality=ctx.quality,
                 ll_per_px_truth=res[0]["max_loglik"] / max(res[0]["n_px"], 1),
                 ll_per_px_best=max(x["max_loglik"] for x in res) / max(res[0]["n_px"], 1))
        rows.append(r)
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(targets)} {time.time() - t0:.0f}s", flush=True)
    con.close()
    return summarize(rows)


def summarize(rows: list[dict]) -> dict:
    out: dict = {"samples": len(rows), "estimated_in_pool": sum(r["ok"] for r in rows)}
    ok = [r for r in rows if r["ok"]]
    for key, grp in (("all", ok), ("flush", [r for r in ok if r["flush"]]),
                     ("padded_one_or_both", [r for r in ok if not r["flush"]]),
                     ("email", [r for r in ok if r["kind"] == "email"]), ("name", [r for r in ok if r["kind"] == "name"]),
                     ("fit_exact", [r for r in ok if r.get("quality") == "exact"]),
                     ("fit_good", [r for r in ok if r.get("quality") == "good"]),
                     ("fit_fair_poor", [r for r in ok if r.get("quality") in ("fair", "poor")]),
                     ("fit_none", [r for r in ok if r.get("truth_scored") and r.get("quality") is None])):
        if not grp:
            continue
        def topk(field, k):
            return round(float(np.mean([(r[field] is not None and r[field] <= k) for r in grp])), 3)
        sc = [r for r in grp if r.get("truth_scored")]
        covered = round(float(np.mean([bool(r.get("covered")) for r in grp])), 3)
        grp = sc
        if not grp:
            continue
        out[key] = {"n": len(grp), "truth_fits_share": covered, "median_peers": float(np.median([r["n_peers"] for r in sc])),
                    "median_n_fit": float(np.median([r["n_fit"] for r in sc])),
                    **{f"pixel_only_top{k}": topk("pixel_rank", k) for k in (1, 5)},
                    "peers_pruned_llr_lt_m3": round(float(np.mean([r["peers_pruned"] for r in sc])), 3),
                    "peers_above_truth": round(float(np.mean([r["peers_llr_gt_truth"] for r in sc])), 3),
                    **{f"width_top{k}": topk("width_rank", k) for k in (1, 5, 20)},
                    **{f"pixels_top{k}": topk("comb_rank", k) for k in (1, 5, 20)},
                    "truth_llr_median": round(float(np.median([r["truth_llr"] for r in sc])), 2) if sc else None,
                    "truth_llr_gt0": round(float(np.mean([r["truth_llr"] > 0 for r in sc])), 3) if sc else None,
                    "truth_llr_lt_m3": round(float(np.mean([r["truth_llr"] < -3 for r in sc])), 3) if sc else None,
                    "ll_per_px_truth_median": round(float(np.median([r["ll_per_px_truth"] for r in sc])), 3),
                    "ll_per_px_best_median": round(float(np.median([r["ll_per_px_best"] for r in sc])), 3)}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m evidence.selftest")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--sd-floor", type=float, help="override evidence.pixels.START_SD_FLOOR")
    ap.add_argument("--min-range", type=float, help="override evidence.pixels.START_MIN_RANGE")
    a = ap.parse_args(argv)
    from evidence import pixels as PX
    if a.sd_floor is not None:
        PX.START_SD_FLOOR = a.sd_floor
    if a.min_range is not None:
        PX.START_MIN_RANGE = a.min_range
    run(a.n, a.seed)


if __name__ == "__main__":
    main()
