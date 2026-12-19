"""Measure pixel evidence on the synthetic benchmark (bench/).

    uv run python -m evidence.bench collect --workers 3 [--limit-docs 40] [--learn]
    uv run python -m evidence.bench report [--records data/bench/pixels/records.pkl]

collect: for every dev bar (held-out docs are never touched here), runs the gap estimator, takes the
width-ranked candidates exactly like bench.run's gap renderer method, scores the top N_RERANK with
evidence.pixels (plus random same-width baseline strings) and pickles one record per bar. With
--learn it also accumulates the residual histogram of the TRUE text at its best start (for the
noise model; synthetic truth only).

report: docs are split by hash into a fit half (noise temperature, width sigma scale) and an eval
half; prints top-k/coverage for width-only vs width+pixels overall and by bar padding, and
calibration of the log-likelihood ratio.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from evidence import pixels as P

BENCH = Path("data/bench")
OUT = BENCH / "pixels"
N_RERANK = 60
N_BASELINE = 24


def fit_half(doc: str) -> bool:
    """Docs used to fit tau / width scale (the rest evaluate). Independent of bench's holdout rule."""
    return int(hashlib.sha1(("px:" + doc).encode()).hexdigest(), 16) % 2 == 0


def flush_class(t: dict) -> str:
    if t["bar_snap"]:
        return "snapped"
    if t["bar_pad_l"] == 0 and t["bar_pad_r"] == 0:
        return "flush"
    if t["bar_pad_l"] == 0 or t["bar_pad_r"] == 0:
        return "one_side"
    return "padded"


_G: dict = {}


def _init():
    from bench.run import Dictionaries, load, match_detections
    truth, dic, bars = load(BENCH)
    truth = truth[~truth.held_out].reset_index(drop=True)
    det, _ = match_detections(truth, bars)
    _G["truth"], _G["det"], _G["dicts"] = truth, det, Dictionaries(dic)


def _doc_task(args):
    doc, learn, noise, P.START_SD_FLOOR, P.START_MIN_RANGE = args
    from bench.run import default_blanks
    from gap.measure import estimate
    from ingest.pdf import load_pdf
    if "truth" not in _G:
        _init()
    truth, det, dicts = _G["truth"], _G["det"], _G["dicts"]
    page = list(load_pdf(str(BENCH / "pdfs" / f"{doc}.pdf")))[0]
    recs, hist = [], np.zeros(511, np.int64)
    for i in np.flatnonzero((truth.doc == doc).to_numpy()):
        t, d = truth.iloc[i].to_dict(), det[i]
        rec = {"doc": doc, "bar_id": t["bar_id"], "kind": t["kind"], "truth": t["hidden_text"],
               "pad": flush_class(t), "bar_h": t["bar_h"], "bar_v": t["bar_v"], "position": t["position"],
               "pad_l": t["bar_pad_l"], "pad_r": t["bar_pad_r"], "status": "no_det"}
        if d is None:
            recs.append(rec)
            continue
        t0 = time.time()
        g = estimate(page, d)
        if not g:
            rec["status"] = "no_est"
            recs.append(rec)
            continue
        # width ranking: identical to bench.run.gap_renderer
        lt, rt = d.get("left_word_text"), d.get("right_word_text")
        lt = lt if isinstance(lt, str) and lt else None
        rt = rt if isinstance(rt, str) and rt else None
        pre, suf = default_blanks(lt, rt)
        pre, suf = g.get("prefix", pre), g.get("suffix", suf)
        if g.get("right_px") is None:
            suf = ""
        dd = dicts.by_kind[t["kind"]]
        right = rt[0] if (rt and g.get("right_px") is not None) else None
        w = dd.gap_widths(pre, suf, right)
        err = w - g["width_px"]
        order = np.argsort(np.abs(err), kind="stable")[:500]
        sig = g.get("sigma_px") or 0.5
        tol = max(0.5, 2 * sig)
        rec.update(status="ok", sigma=sig, tol=tol, width_px=g["width_px"], prefix=pre, suffix=suf,
                   n_fit=int((np.abs(err) <= tol).sum()),
                   cands=[dd.words[j] for j in order], err=err[order].astype(np.float32),
                   est_secs=time.time() - t0)
        ctx = P.context_from_page(page, d, g)
        if ctx is None:
            rec["status"] = "no_ctx"
            recs.append(rec)
            continue
        t1 = time.time()
        top = rec["cands"][:N_RERANK]
        scene = P.best_scene(page.gray, d, ctx, top, pre, suf, None, noise, sig)
        rec["baseline_source"] = ctx.baseline_source
        out = P.score_scene(scene, top, pre, suf, noise, N_BASELINE, gap_px=g["width_px"], seed=i, sigma=sig)
        rec.update(px_loglik=np.array([r["loglik"] for r in out["candidates"]]),
                   px_maxll=np.array([r["max_loglik"] for r in out["candidates"]]),
                   px_offset=np.array([r["best_offset_px"] for r in out["candidates"]]),
                   base_ll=out["baseline"].get("loglik"), base_n=out["baseline"]["n"],
                   n_px=out["n_px"], px_secs=time.time() - t1, n_scored=len(top))
        rec["base_lls"] = np.array(out["baseline"].get("lls", []))
        if t["hidden_text"] in top:
            rec["truth_idx"] = top.index(t["hidden_text"])
        else:
            rec["truth_idx"] = None
        rec["truth_px"] = None
        if learn:
            r = P.score_text(scene, pre + t["hidden_text"] + suf, noise, sig)
            hid = P.hidden_layout(ctx.spec, pre + t["hidden_text"] + suf, ctx.left_char, ctx.right_char)
            pred = P.predict(scene, hid, r["best_start"])
            res = (scene.obs - pred)[scene.mask].astype(np.int64)
            hist += np.bincount(res + 255, minlength=511)
            rec["truth_px"] = r
        recs.append(rec)
    return recs, hist


def collect(workers: int = 3, limit_docs: int | None = None, learn: bool = False, out: Path | None = None,
            noise: P.NoiseModel = P.DEFAULT_NOISE, docs_filter: str | None = None, redo: Path | None = None,
            redo_status: tuple = ("no_ctx",)) -> Path:
    _init()
    docs = sorted(_G["truth"].doc.unique())
    if docs_filter == "fit":
        docs = [d for d in docs if fit_half(d)]
    elif docs_filter == "eval":
        docs = [d for d in docs if not fit_half(d)]
    if limit_docs:
        docs = docs[:limit_docs]
    if redo:
        old = pickle.load(open(redo, "rb"))
        keep = [r for r in old["records"] if r["status"] not in redo_status]
        docs = sorted({r["doc"] for r in old["records"] if r["status"] in redo_status})
        noise = old["noise"]  # same likelihood as the kept records
    out = out or OUT / ("learn.pkl" if learn else "records.pkl")
    out.parent.mkdir(parents=True, exist_ok=True)
    recs, hist = [], np.zeros(511, np.int64)
    t0 = time.time()
    tasks = [(d, learn, noise, P.START_SD_FLOOR, P.START_MIN_RANGE) for d in docs]
    with Pool(workers, initializer=_init) as pool:
        for k, (r, h) in enumerate(pool.imap_unordered(_doc_task, tasks)):
            recs += r
            hist += h
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(docs)} docs, {len(recs)} bars, {time.time() - t0:.0f}s", flush=True)
    if redo:
        # replace only the redone bars; keep every other record (and the original noise/hist)
        done = {(r["doc"], r["bar_id"]) for r in keep}
        recs = keep + [r for r in recs if (r["doc"], r["bar_id"]) not in done]
        hist, noise = old["hist"], old["noise"]
    with open(out, "wb") as f:
        pickle.dump({"records": recs, "hist": hist, "noise": noise, "secs": time.time() - t0}, f)
    print(f"wrote {out} ({len(recs)} bars, {time.time() - t0:.0f}s)")
    return out


# --------------------------------------------------------------------------- noise learning
def learn_noise(hist: np.ndarray, iters: int = 200) -> tuple[float, float]:
    """EM for (1 - eps) N(0, sigma) + eps U(256) on an integer residual histogram."""
    r = np.arange(-255, 256, dtype=np.float64)
    n = hist.astype(np.float64)
    sigma, eps = 1.0, 0.01
    for _ in range(iters):
        g = (1 - eps) * np.exp(-0.5 * (r / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
        u = eps / 256.0
        w = g / (g + u)
        eps = float(((1 - w) * n).sum() / n.sum())
        sigma = max(0.5, float(math.sqrt((w * n * r ** 2).sum() / (w * n).sum())))
    return sigma, eps


# --------------------------------------------------------------------------- analysis
def _rank_stats(scores: np.ndarray, ti: int | None) -> dict:
    if ti is None:
        return {"top1": 0.0, "top5": 0.0, "top20": 0.0, "found": False}
    s = scores
    better = int((s > s[ti] + 1e-9).sum())
    tie = int((np.abs(s - s[ti]) <= 1e-9).sum())
    return {**{f"top{k}": float(np.clip((k - better) / tie, 0, 1)) for k in (1, 5, 20)}, "found": True,
            "rank": better + (tie + 1) / 2}


def bar_scores(rec: dict, tau: float, wscale: float, wfloor: float = 0.05) -> dict:
    """Width-only and width+pixel scores over the 500 width-ranked candidates."""
    err = rec["err"].astype(np.float64)
    sw = max(rec["sigma"] * wscale, wfloor)
    wll = -0.5 * (err / sw) ** 2
    n = rec["n_scored"]
    raw = rec["px_loglik"] - (np.logaddexp.reduce(rec["base_lls"]) - math.log(len(rec["base_lls"]))
                              if len(rec.get("base_lls", [])) else 0.0)
    llr = tau * raw
    comb = wll.copy()
    comb[:n] += llr
    comb[n:] -= 1e6  # not scored by pixels: after the reranked ones, in width order
    return {"width": -np.abs(err), "wll": wll, "comb": comb, "llr": llr}


def evaluate_records(recs: list[dict], tau: float, wscale: float) -> pd.DataFrame:
    rows = []
    for rec in recs:
        base = {k: rec[k] for k in ("doc", "bar_id", "kind", "pad", "bar_h", "bar_v", "position")}
        base["fit_half"] = fit_half(rec["doc"])
        if rec["status"] != "ok" or "px_loglik" not in rec:
            if "cands" in rec:  # no pixel context: width ranking for both methods
                ti = rec["cands"].index(rec["truth"]) if rec["truth"] in rec["cands"] else None
                w = _rank_stats(-np.abs(rec["err"].astype(np.float64)), ti)
                covered = bool(ti is not None and abs(rec["err"][ti]) <= rec["tol"])
                rows.append({**base, "ok": True, "covered": covered, "truth_scored": False,
                             **{f"w_{k}": v for k, v in w.items()}, **{f"c_{k}": v for k, v in w.items()},
                             "truth_llr": np.nan, "max_other_llr": np.nan, "top_llr": np.nan,
                             "top_llr_margin": np.nan, "px_secs_per_cand": np.nan})
            else:
                rows.append({**base, "ok": False})
            continue
        sc = bar_scores(rec, tau, wscale)
        ti = rec["cands"].index(rec["truth"]) if rec["truth"] in rec["cands"] else None
        w = _rank_stats(sc["width"], ti)
        c = _rank_stats(sc["comb"], ti)
        tol = rec["tol"]
        n_fit = rec["n_fit"]
        covered = bool(ti is not None and abs(rec["err"][ti]) <= tol)
        llr = sc["llr"]
        top = int(np.argmax(sc["comb"]))
        post = np.exp(sc["comb"][:rec["n_scored"]] - np.logaddexp.reduce(sc["comb"][:rec["n_scored"]]))
        rows.append({**base, "ok": True, "n_px": rec["n_px"], "n_fit": n_fit, "covered": covered,
                     **{f"w_{k}": v for k, v in w.items()}, **{f"c_{k}": v for k, v in c.items()},
                     "truth_scored": bool(ti is not None and ti < rec["n_scored"]),
                     "truth_llr": float(llr[ti]) if ti is not None and ti < rec["n_scored"] else np.nan,
                     "max_other_llr": float(np.max(np.delete(llr, ti))) if ti is not None and ti < rec["n_scored"]
                     else float(np.max(llr)),
                     "top_llr": float(llr[top]) if top < rec["n_scored"] else np.nan,
                     "top_llr_margin": float(np.sort(llr)[-1] - np.sort(llr)[-2]) if len(llr) > 1 else np.nan,
                     "post_top": float(post.max()),
                     "px_secs_per_cand": rec["px_secs"] / max(1, rec["n_scored"] + rec["base_n"])})
    return pd.DataFrame(rows)


def softmax_nll(recs, tau, wscale) -> float:
    """Mean negative log posterior of the truth among the reranked candidates (fit objective)."""
    tot, n = 0.0, 0
    for rec in recs:
        if rec["status"] != "ok" or "px_loglik" not in rec or rec.get("truth_idx") is None:
            continue
        sc = bar_scores(rec, tau, wscale)["comb"][:rec["n_scored"]]
        tot += -(sc[rec["truth_idx"]] - np.logaddexp.reduce(sc))
        n += 1
    return tot / max(n, 1)


def fit_params(recs) -> tuple[float, float]:
    best = None
    for ws in (0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0):
        for tau in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
            v = softmax_nll(recs, tau, ws)
            if best is None or v < best[0]:
                best = (v, tau, ws)
    return best[1], best[2]


def summarise(df: pd.DataFrame) -> dict:
    d = df[df.ok]
    out = {"n": int(len(df)), "n_ok": int(len(d))}
    for p in ("w", "c"):
        for k in (1, 5, 20):
            out[f"{p}_top{k}"] = round(100 * float(d[f"{p}_top{k}"].sum() / max(len(df), 1)), 1)
    out["coverage"] = round(100 * float(d.covered.astype(float).sum() / max(len(df), 1)), 1)
    out["truth_in_reranked"] = round(100 * float(d.truth_scored.astype(float).mean()), 1) if len(d) else None
    return out


def report(path: Path, tau: float | None = None, wscale: float | None = None) -> dict:
    data = pickle.load(open(path, "rb"))
    recs = data["records"]
    fit = [r for r in recs if fit_half(r["doc"])]
    if tau is None or wscale is None:
        tau, wscale = fit_params(fit)
    # width-only reference with the same width model (for an honest comparison, tau = 0)
    df = evaluate_records(recs, tau, wscale)
    res = {"tau": tau, "wscale": wscale, "noise": vars(data["noise"]), "secs": data.get("secs")}
    for name, sub in (("all", df), ("fit_half", df[df.fit_half]), ("eval_half", df[~df.fit_half])):
        res[name] = summarise(sub)
        res[name + "_by_pad"] = {k: summarise(g) for k, g in sub.groupby("pad")}
        res[name + "_by_bar_h"] = {k: summarise(g) for k, g in sub.groupby("bar_h")}
        res[name + "_by_kind"] = {k: summarise(g) for k, g in sub.groupby("kind")}
    # calibration (eval half): llr of truth vs others, top-1 reliability by top llr margin
    ev = df[(~df.fit_half) & df.ok]
    if ev.empty:
        ev = df[df.ok]
    sc = ev[ev.truth_scored]
    res["llr"] = {
        "truth_llr_median": float(sc.truth_llr.median()), "truth_llr_p10": float(sc.truth_llr.quantile(0.1)),
        "truth_llr_p90": float(sc.truth_llr.quantile(0.9)),
        "truth_llr_gt0": float((sc.truth_llr > 0).mean()), "truth_llr_lt_m3": float((sc.truth_llr < -3).mean()),
        "truth_beats_all_others": float((sc.truth_llr > sc.max_other_llr).mean()),
    }
    rel = []
    for thr in (0, 1, 2, 3, 5, 10, 20):
        m = ev.top_llr >= thr
        rel.append({"top_llr_ge": thr, "n": int(m.sum()), "share": round(float(m.mean()), 3),
                    "top1_acc": round(float(ev[m].c_top1.mean()), 3) if m.any() else None})
    res["reliability_by_top_llr"] = rel
    rel2 = []
    for thr in (0, 1, 2, 3, 5, 10):
        m = ev.top_llr_margin >= thr
        rel2.append({"margin_ge": thr, "n": int(m.sum()), "top1_acc": round(float(ev[m].c_top1.mean()), 3)
                     if m.any() else None})
    res["reliability_by_llr_margin"] = rel2
    # posterior calibration (eval half): softmax over the reranked set vs top-1 accuracy
    pv = ev.dropna(subset=["post_top"]) if "post_top" in ev else ev.iloc[:0]
    cal, ece = [], 0.0
    for lo, hi in ((0, .1), (.1, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)):
        m = (pv.post_top >= lo) & (pv.post_top < hi)
        if m.any():
            acc, cf = float(pv[m].c_top1.mean()), float(pv[m].post_top.mean())
            ece += m.mean() * abs(acc - cf)
            cal.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(m.sum()), "mean_conf": round(cf, 3),
                        "top1_acc": round(acc, 3)})
    res["posterior_calibration"] = {"ece": round(float(ece), 4), "curve": cal}
    res["px_ms_per_string_median"] = round(1000 * float(ev.px_secs_per_cand.median()), 1)
    return res


def main(argv=None) -> int:
    import json
    ap = argparse.ArgumentParser(prog="python -m evidence.bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--limit-docs", type=int)
    c.add_argument("--learn", action="store_true")
    c.add_argument("--docs", choices=["all", "fit", "eval"], default="all")
    c.add_argument("--sigma", type=float)
    c.add_argument("--eps", type=float)
    c.add_argument("--out")
    c.add_argument("--sd-floor", type=float, help="override evidence.pixels.START_SD_FLOOR")
    c.add_argument("--min-range", type=float, help="override evidence.pixels.START_MIN_RANGE")
    c.add_argument("--redo", help="records.pkl: recollect only its bars with status no_ctx and merge")
    r = sub.add_parser("report")
    r.add_argument("--records", default=str(OUT / "records.pkl"))
    r.add_argument("--tau", type=float)
    r.add_argument("--wscale", type=float)
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        if a.sd_floor is not None:
            P.START_SD_FLOOR = a.sd_floor
        if a.min_range is not None:
            P.START_MIN_RANGE = a.min_range
        noise = P.NoiseModel(sigma=a.sigma or P.DEFAULT_NOISE.sigma, eps=a.eps or P.DEFAULT_NOISE.eps,
                             temperature=P.DEFAULT_NOISE.temperature)
        p = collect(a.workers, a.limit_docs, a.learn, Path(a.out) if a.out else None, noise,
                    None if a.docs == "all" else a.docs, Path(a.redo) if a.redo else None)
        if a.learn:
            h = pickle.load(open(p, "rb"))["hist"]
            s, e = learn_noise(h)
            tot = h.sum()
            print(json.dumps({"sigma": s, "eps": e, "n_px": int(tot), "exact_share": float(h[255] / tot),
                              "abs_le_2": float(h[253:258].sum() / tot), "abs_gt_20": float((h[:235].sum() + h[276:].sum()) / tot)}))
    else:
        print(json.dumps(report(Path(a.records), a.tau, a.wscale), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
