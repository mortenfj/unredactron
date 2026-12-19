"""Benchmark harness (roadmap 0.4): coverage, top-k, calibration and ambiguity per method.

    uv run python -m bench.run                       # dev split, all built-in methods
    uv run python -m bench.run --methods oracle-width naive-bar-width
    uv run python -m bench.run --gap gap.measure:estimate   # add a gap/ estimator (see GapFn)
    uv run python -m bench.run --split holdout --final       # held-out docs: final numbers only

Inputs (from bench.synth and bench.ingest): data/bench/truth.parquet, dictionary.parquet and
bench.db (the real ingest pipeline run over the synthetic PDFs). Writes
data/bench/results/<timestamp>_<split>.json (metrics) and _bars.parquet (per-bar records).

Method interface
----------------
A method is a callable  method(bar: BarCase) -> Prediction | None.  BarCase carries what a real
pipeline would see (the detected bar from ingest, the page's visible words, the span kind) and,
separately, the truth (`case.truth`), which only oracle methods may read. Prediction holds
candidates best first with scores (higher is better), optionally a confidence (the method's
probability that its top-1 is right) and n_fit (how many leading candidates the method says fit;
coverage = answer among them). Ties in score are scored as random tie-breaks (expected top-k).

Gap estimator interface (what gap/ is expected to provide)
----------------------------------------------------------
    estimate(page: ingest.pdf.PageData, bar: dict) -> dict | None
`bar` is the ingest `bars` row (x, y, w, h, left_px, right_px, top_px, bottom_px, line_id,
left_word, right_word, left_word_text, right_word_text, left_gap, right_gap, ...). Return
    {"left_px": pen after the last visible character before the bar (or None at line start),
     "right_px": pen before the first visible character after it (or None at line end),
     "width_px": right_px - left_px, or the bar-derived width for open-ended gaps,
     "sigma_px": optional 1-sigma uncertainty,
     "prefix"/"suffix": optional blank characters assumed inside the gap (default: a space
                        between words, none next to brackets, quotes and punctuation)}
Truth for the same quantities is in truth.parquet (gap_left_px, gap_right_px, gap_px, gap_prefix,
gap_suffix); the Phase 2 exit criterion is |width_px - gap_px| <= 1 px for >= 95% of bars.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from bench import widths as W
from bench.synth import NAME_KINDS

DEFAULT_DIR = Path("data/bench")
TOPK = (1, 5, 20)
MAX_CANDS = 500


# --------------------------------------------------------------------------- data
@dataclass
class BarCase:
    doc: str
    page: int
    bar_id: int
    kind: str  # span kind (treated as known: a stand-in for Phase 2 bar classification)
    det: dict | None  # matched ingest bar row, None if ingest missed the bar
    truth: dict = field(repr=False, default_factory=dict)  # ORACLE ONLY


@dataclass
class Prediction:
    candidates: list[str]
    scores: list[float]
    confidence: float | None = None
    n_fit: int | None = None
    extra: dict = field(default_factory=dict)


def load(bench_dir: Path = DEFAULT_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    truth = pd.read_parquet(bench_dir / "truth.parquet")
    for c in ("right_char", "left_char"):
        truth[c] = truth[c].astype(object).where(truth[c].notna(), None)
    dic = pd.read_parquet(bench_dir / "dictionary.parquet")
    db = bench_dir / "bench.db"
    if db.exists():
        con = sqlite3.connect(str(db))
        # latest ingest per file name (a regenerated PDF has a new sha256)
        bars = pd.read_sql("""
            SELECT d.filename, b.* FROM bars b JOIN documents d ON d.sha256 = b.doc_sha256
            WHERE d.ingested_at = (SELECT MAX(ingested_at) FROM documents d2 WHERE d2.filename = d.filename)""", con)
        con.close()
        bars["doc"] = bars.filename.str.replace(r"\.pdf$", "", regex=True)
    else:
        bars = pd.DataFrame()
    return truth, dic, bars


def match_detections(truth: pd.DataFrame, bars: pd.DataFrame, min_iou: float = 0.5) -> tuple[list, dict]:
    """Match each truth bar to the ingest bar with the best IoU (sub-pixel edges)."""
    det = [None] * len(truth)
    if bars.empty:
        return det, {"detected": 0, "truth": len(truth), "extra_detections": 0}
    used = set()
    by_doc = {d: g for d, g in bars.groupby("doc")}
    for i, t in enumerate(truth.itertuples()):
        g = by_doc.get(t.doc)
        if g is None:
            continue
        g = g[g.page_no == t.page]
        best, bi = 0.0, None
        for r in g.itertuples():
            ix = min(t.x1, r.right_px) - max(t.x0, r.left_px)
            iy = min(t.y1, r.bottom_px) - max(t.y0, r.top_px)
            if ix <= 0 or iy <= 0:
                continue
            inter = ix * iy
            union = (t.x1 - t.x0) * (t.y1 - t.y0) + (r.right_px - r.left_px) * (r.bottom_px - r.top_px) - inter
            if inter / union > best:
                best, bi = inter / union, r.Index
        if bi is not None and best >= min_iou:
            det[i] = {**bars.loc[bi].to_dict(), "iou": best}
            used.add(bi)
    docs = set(truth.doc)
    n_bars = int(bars.doc.isin(docs).sum())
    return det, {"detected": sum(d is not None for d in det), "truth": len(truth),
                 "extra_detections": n_bars - len(used)}


# --------------------------------------------------------------------------- methods
class Dictionaries:
    def __init__(self, dic: pd.DataFrame):
        self.by_kind = {k: W.Dictionary(g.candidate.tolist()) for k, g in dic.groupby("kind")}
        self._pil: dict = {}

    def pil_widths(self, kind: str) -> np.ndarray:
        v = self._pil.get(kind)
        if v is None:
            from PIL import ImageFont
            f = ImageFont.truetype(W.TIMES_PATH, 16)
            v = self._pil[kind] = np.array([f.getlength(w) for w in self.by_kind[kind].words])
        return v


def _ranked(words: list[str], err: np.ndarray, tol: float, conf_fn=None) -> Prediction:
    order = np.argsort(err, kind="stable")[:MAX_CANDS]
    n_fit = int((err <= tol).sum())
    conf = conf_fn(err, order) if conf_fn else None
    return Prediction([words[i] for i in order], [-float(err[i]) for i in order], conf, n_fit,
                      {"n_within_0.25": int((err <= 0.25).sum()), "n_within_0.5": int((err <= 0.5).sum()),
                       "n_within_1": int((err <= 1.0).sum())})


def oracle_width(dicts: Dictionaries, tol: float = 0.25) -> Callable:
    """Upper bound for width-only matching: the TRUE gap width and blank layout (from truth), every
    dictionary entry of the span's kind laid out with the Phase 1 model in the same context, scored
    by |candidate gap width - true gap width|. Confidence = 1 / (number within `tol`)."""
    def method(c: BarCase) -> Prediction:
        t = c.truth
        d = dicts.by_kind[c.kind]
        w = d.gap_widths(t["gap_prefix"], t["gap_suffix"], t["right_char"])
        err = np.abs(w - t["gap_px"])
        return _ranked(d.words, err, tol, lambda e, o: 1.0 / max(1, int((e <= tol).sum())))
    method.__name__ = "oracle-width"
    return method


def naive_bar_width(dicts: Dictionaries, tol_frac: float = 0.03) -> Callable:
    """The old unredactron approach: integer bar pixel width vs PIL getlength(candidate) at 16 px,
    ranked by |difference|; 'fits' within 3%; confidence = the old 'match %' (1 - relative error)."""
    def method(c: BarCase) -> Prediction | None:
        if c.det is None:
            return None
        bw = float(c.det["w"])
        d = dicts.by_kind[c.kind]
        err = np.abs(dicts.pil_widths(c.kind) - bw)
        return _ranked(d.words, err, tol_frac * bw,
                       lambda e, o: float(max(0.0, 1.0 - e[o[0]] / bw)))
    method.__name__ = "naive-bar-width"
    return method


def default_blanks(left_text: str | None, right_text: str | None) -> tuple[str, str]:
    """Blank characters assumed inside a gap from what is visible around it."""
    pre = "" if not left_text or left_text[-1] in "<\"'(“‘[" else " "
    suf = "" if not right_text or right_text[0] in ">\"')”’],.;:?!" else " "
    return pre, suf


def bar_edges_gap(page, bar: dict) -> dict:
    """Built-in gap 'estimator': the bar's own sub-pixel edges, i.e. assume the bar is the text."""
    return {"left_px": bar["left_px"], "right_px": bar["right_px"],
            "width_px": bar["right_px"] - bar["left_px"], "prefix": "", "suffix": ""}


def gap_renderer(dicts: Dictionaries, gap_fn: Callable, name: str, pages: Callable,
                 tol: float = 0.5) -> Callable:
    """Phase 1 renderer widths scored against an ESTIMATED gap (from gap_fn on the detected bar).
    Right neighbour character and blanks come from the visible OCR words next to the bar."""
    def method(c: BarCase) -> Prediction | None:
        if c.det is None:
            return None
        g = gap_fn(pages(c.doc, c.page), c.det)
        if not g:
            return None
        lt, rt = c.det.get("left_word_text"), c.det.get("right_word_text")
        lt = lt if isinstance(lt, str) and lt else None
        rt = rt if isinstance(rt, str) and rt else None
        pre, suf = default_blanks(lt, rt)
        pre, suf = g.get("prefix", pre), g.get("suffix", suf)
        if g.get("right_px") is None:
            suf = ""
        d = dicts.by_kind[c.kind]
        right = rt[0] if (rt and g.get("right_px") is not None) else None
        w = d.gap_widths(pre, suf, right)
        err = np.abs(w - g["width_px"])
        sig = g.get("sigma_px") or tol
        return _ranked(d.words, err, max(tol, 2 * sig),
                       lambda e, o: 1.0 / max(1, int((e <= max(tol, 2 * sig)).sum())))
    method.__name__ = name
    return method


def gap_pixels(dicts: Dictionaries, gap_fn: Callable, name: str, pages: Callable, tol: float = 0.5,
               n_rerank: int = 60) -> Callable:
    """gap_renderer's width ranking, then the n_rerank best-fitting candidates reranked by width
    log-likelihood + pixel evidence (evidence.pixels: rendered candidate + fitted bar vs the pixels
    around the bar, as a log-likelihood ratio against random same-width strings). The others follow
    in width order. Confidence = softmax posterior of the top candidate over the reranked set."""
    from evidence import pixels as PX

    def method(c: BarCase) -> Prediction | None:
        if c.det is None:
            return None
        page = pages(c.doc, c.page)
        g = gap_fn(page, c.det)
        if not g:
            return None
        lt, rt = c.det.get("left_word_text"), c.det.get("right_word_text")
        lt = lt if isinstance(lt, str) and lt else None
        rt = rt if isinstance(rt, str) and rt else None
        pre, suf = default_blanks(lt, rt)
        pre, suf = g.get("prefix", pre), g.get("suffix", suf)
        if g.get("right_px") is None:
            suf = ""
        d = dicts.by_kind[c.kind]
        right = rt[0] if (rt and g.get("right_px") is not None) else None
        err = d.gap_widths(pre, suf, right) - g["width_px"]
        sig = g.get("sigma_px") or tol
        t = max(tol, 2 * sig)
        order = np.argsort(np.abs(err), kind="stable")[:MAX_CANDS]
        n_fit = int((np.abs(err) <= t).sum())
        words = [d.words[i] for i in order]
        top = words[:n_rerank]
        ctx = PX.context_from_page(page, c.det, g)
        if ctx is None:
            llr = [0.0] * len(top)
        else:
            res = PX.score_candidates(page.gray, c.det, g, top, ctx, pre, suf)
            llr = [r["loglik_ratio"] for r in res]
        comb = PX.combine(err[order[:n_rerank]], sig, llr)
        post = PX.posterior(comb)
        rest = -1e6 - np.abs(err[order[n_rerank:]])
        scores = np.concatenate([comb, rest])
        o2 = np.argsort(-scores, kind="stable")
        return Prediction([words[i] for i in o2], [float(scores[i]) for i in o2], float(post.max()), n_fit,
                          {"n_within_0.25": int((np.abs(err) <= 0.25).sum()),
                           "n_within_0.5": int((np.abs(err) <= 0.5).sum()),
                           "n_within_1": int((np.abs(err) <= 1.0).sum())})
    method.__name__ = name
    return method


# --------------------------------------------------------------------------- metrics
def rank_stats(pred: Prediction | None, answer: str) -> dict:
    """Expected top-k under random tie-breaking, coverage, ambiguity."""
    out = {"answered": pred is not None and bool(pred.candidates)}
    if not out["answered"]:
        return {**out, "found": False, "covered": False, "n_fit": None, "confidence": None,
                **{f"top{k}": 0.0 for k in TOPK}, "rank": None}
    try:
        i = pred.candidates.index(answer)
    except ValueError:
        i = None
    s = np.array(pred.scores)
    if i is None:
        tk = {f"top{k}": 0.0 for k in TOPK}
        rank = None
    else:
        better = int((s > s[i] + 1e-9).sum())
        tie = int((np.abs(s - s[i]) <= 1e-9).sum())
        tk = {f"top{k}": float(np.clip((k - better) / tie, 0.0, 1.0)) for k in TOPK}
        rank = better + (tie + 1) / 2
    covered = i is not None and pred.n_fit is not None and i < pred.n_fit
    if i is not None and pred.n_fit is not None and not covered:  # tied with the last fitting one
        covered = bool(pred.n_fit > 0 and abs(s[i] - s[pred.n_fit - 1]) <= 1e-9)
    return {**out, "found": i is not None, "covered": covered, "n_fit": pred.n_fit,
            "confidence": pred.confidence, "rank": rank, **tk, **pred.extra}


def calibration(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> dict:
    ok = ~np.isnan(conf)
    conf, correct = conf[ok], correct[ok]
    if conf.size == 0:
        return {"ece": None, "curve": []}
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    curve, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        ece += m.mean() * abs(acc - cf)
        curve.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                      "mean_conf": round(cf, 4), "accuracy": round(acc, 4)})
    return {"ece": round(float(ece), 4), "curve": curve}


def summarise(df: pd.DataFrame) -> dict:
    out = {"n": int(len(df)), "answered": float(df.answered.mean()),
           "coverage": float(df.covered.mean()),
           **{f"top{k}": float(df[f"top{k}"].mean()) for k in TOPK}}
    nf = df.n_fit.dropna()
    out["median_n_fit"] = float(nf.median()) if len(nf) else None
    for c in ("n_within_0.25", "n_within_0.5", "n_within_1"):
        if c in df and df[c].notna().any():
            out[f"median_{c}"] = float(df[c].median())
    out["calibration"] = calibration(df.confidence.astype(float).to_numpy(), df.top1.to_numpy())
    return out


def gap_report(truth: pd.DataFrame, det: list, gap_fn: Callable, pages: Callable) -> dict:
    """Gap width error vs truth (closed gaps: text on both sides) and vs hidden text width."""
    rows = []
    for t, d in zip(truth.to_dict("records"), det):
        if d is None:
            continue
        g = gap_fn(pages(t["doc"], t["page"]), d)
        if not g:
            continue
        rows.append({"kind": t["kind"], "position": t["position"], "closed": t["gap_closed_right"]
                     and t["gap_left_is_text"], "err_gap": g["width_px"] - t["gap_px"],
                     "err_hidden": g["width_px"] - t["hidden_width_px"]})
    if not rows:
        return {}
    r = pd.DataFrame(rows)
    out = {}
    for name, sub in (("all", r), ("closed", r[r.closed]), ("open", r[~r.closed])):
        if len(sub):
            out[name] = {"n": int(len(sub)),
                         "within_1px_of_gap": float((sub.err_gap.abs() <= 1).mean()),
                         "median_abs_err_gap": float(sub.err_gap.abs().median()),
                         "mean_err_gap": float(sub.err_gap.mean()),
                         "within_1px_of_hidden_text": float((sub.err_hidden.abs() <= 1).mean())}
    return out


# --------------------------------------------------------------------------- driver
def load_gap_fn(spec: str) -> Callable:
    mod, _, fn = spec.partition(":")
    return getattr(importlib.import_module(mod), fn or "estimate")


def evaluate(bench_dir: Path = DEFAULT_DIR, split: str = "dev", methods: list[str] | None = None,
             gap: str | None = None, save: bool = True, verbose: bool = True) -> dict:
    truth, dic, bars = load(bench_dir)
    if split == "dev":
        truth = truth[~truth.held_out]
    elif split == "holdout":
        truth = truth[truth.held_out]
    truth = truth.reset_index(drop=True)
    det, det_stats = match_detections(truth, bars)
    dicts = Dictionaries(dic)

    page_cache: dict = {}

    def pages(doc: str, pno: int):
        key = (doc, pno)
        if key not in page_cache:
            from ingest.pdf import load_pdf
            for p in load_pdf(str(bench_dir / "pdfs" / f"{doc}.pdf")):
                page_cache[(doc, p.page_no)] = p
        return page_cache[key]

    registry = {
        "oracle-width": oracle_width(dicts),
        "naive-bar-width": naive_bar_width(dicts),
        "bar-edges+renderer": gap_renderer(dicts, bar_edges_gap, "bar-edges+renderer", pages),
    }
    gap_fns = {"bar-edges": bar_edges_gap}
    if gap:
        fn = load_gap_fn(gap)
        gap_fns[gap] = fn
        registry[f"gap[{gap}]+renderer"] = gap_renderer(dicts, fn, f"gap[{gap}]+renderer", pages)
        registry[f"gap[{gap}]+pixels"] = gap_pixels(dicts, fn, f"gap[{gap}]+pixels", pages)
    names = methods or list(registry)

    cases = [BarCase(t["doc"], t["page"], t["bar_id"], t["kind"], d, t)
             for t, d in zip(truth.to_dict("records"), det)]
    results = {"split": split, "n_bars": len(cases), "n_docs": int(truth.doc.nunique()),
               "detection": det_stats, "methods": {}, "gap": {},
               "dictionary_sizes": {k: len(v.words) for k, v in dicts.by_kind.items()}}
    per_bar = []
    for name in names:
        fn = registry[name]
        t0 = time.time()
        recs = []
        for c in cases:
            st = rank_stats(fn(c), c.truth["hidden_text"])
            recs.append({"doc": c.doc, "page": c.page, "bar_id": c.bar_id, "kind": c.kind,
                         "position": c.truth["position"], "bar_h": c.truth["bar_h"],
                         "bar_spaces": c.truth["bar_spaces"], "method": name, **st})
        df = pd.DataFrame(recs)
        per_bar.append(df)
        m = {"all": summarise(df), "seconds": round(time.time() - t0, 1)}
        m["names"] = summarise(df[df.kind.isin(NAME_KINDS)])
        m["by_kind"] = {k: summarise(g) for k, g in df.groupby("kind")}
        m["by_position"] = {k: summarise(g) for k, g in df.groupby("position")}
        m["by_bar_spaces"] = {k: summarise(g) for k, g in df.groupby("bar_spaces")}
        for v in m["by_kind"].values():
            v.pop("calibration")
        for grp in ("by_position", "by_bar_spaces"):
            for v in m[grp].values():
                v.pop("calibration")
        results["methods"][name] = m
    for gname, gfn in gap_fns.items():
        results["gap"][gname] = gap_report(truth, det, gfn, pages)
    if verbose:
        print_report(results)
    if save:
        out = bench_dir / "results"
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        (out / f"{stamp}_{split}.json").write_text(json.dumps(results, indent=1, default=float))
        pd.concat(per_bar).to_parquet(out / f"{stamp}_{split}_bars.parquet", index=False)
        if verbose:
            print(f"\nwrote {out / f'{stamp}_{split}.json'}")
    return results


def _fmt(x, pct=True):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{100 * x:5.1f}%" if pct else f"{x:g}"


def print_report(r: dict) -> None:
    d = r["detection"]
    print(f"split={r['split']}  docs={r['n_docs']}  bars={r['n_bars']}  "
          f"ingest detected {d['detected']}/{d['truth']} (extra detections: {d['extra_detections']})")
    print("dictionary sizes:", r["dictionary_sizes"])
    hdr = f"{'method':24s} {'subset':8s} {'n':>5s} {'cover':>7s} {'top1':>7s} {'top5':>7s} {'top20':>7s} " \
          f"{'med#fit':>8s} {'med#<=.25':>9s} {'ECE':>6s}"
    print("\n" + hdr)
    for name, m in r["methods"].items():
        for sub in ("all", "names"):
            s = m[sub]
            print(f"{name:24s} {sub:8s} {s['n']:5d} {_fmt(s['coverage'])} {_fmt(s['top1'])} "
                  f"{_fmt(s['top5'])} {_fmt(s['top20'])} {_fmt(s['median_n_fit'], False):>8s} "
                  f"{_fmt(s.get('median_n_within_0.25'), False):>9s} "
                  f"{_fmt(s['calibration']['ece'], False):>6s}")
    print("\nby kind (top1 / top20 / median # fitting):")
    for name, m in r["methods"].items():
        parts = [f"{k}: {_fmt(v['top1']).strip()}/{_fmt(v['top20']).strip()}/{_fmt(v['median_n_fit'], False)}"
                 for k, v in m["by_kind"].items()]
        print(f"  {name:22s} " + "  ".join(parts))
    print("\nby position (top1):")
    for name, m in r["methods"].items():
        print(f"  {name:22s} " + "  ".join(f"{k}: {_fmt(v['top1']).strip()}" for k, v in m["by_position"].items()))
    if r["gap"]:
        print("\ngap estimators (|width - true gap| <= 1 px):")
        for g, v in r["gap"].items():
            if v:
                print(f"  {g:22s} " + "  ".join(
                    f"{k}: {_fmt(s['within_1px_of_gap']).strip()} (n={s['n']}, med|err|={s['median_abs_err_gap']:.2f}, "
                    f"vs hidden text {_fmt(s['within_1px_of_hidden_text']).strip()})" for k, s in v.items()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.run")
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")
    ap.add_argument("--final", action="store_true", help="required for --split holdout/all")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--gap", help="module:function gap estimator, e.g. gap.measure:estimate")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)
    if a.split != "dev" and not a.final:
        ap.error("held-out docs are for final numbers only: pass --final to evaluate on them")
    evaluate(Path(a.dir), a.split, a.methods, a.gap, save=not a.no_save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
