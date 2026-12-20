"""Offline pixel noise-model study on the e2e self-test (tune half only, unless --held).

The e2e run (candidates.e2e with evidence.pixels.DIAG) stores, per pixel-scored candidate at its best start,
histograms of |observed - predicted| gray over the compared pixels, split into the top/bottom edge strips
(region 0) and the side strips (region 1), and the same for the random same-width strings each bar's
baseline uses. That is enough to re-score every candidate under another residual model or region weights
without re-rendering: llr' = tau * (LL(candidate) - log mean exp LL(baseline strings)), LL = sum over
regions w_r * sum over bins count * logpdf(bin centre). (Best start only, where production marginalises
over starts: an approximation for comparing models, not a replacement for a real run.)

    uv run python -m candidates.pixtune --tag _lb            # grid on the tune half
    uv run python -m candidates.pixtune --tag _lb --held --pick sigma=..,eps=..,...   # one model, held half
"""
from __future__ import annotations

import argparse
import itertools
import json
import math

import numpy as np
import pandas as pd

from . import e2e as E
from . import generate as G

CENTRES = np.array([0.0, 1.0, 2.0, 3.5, 6.5, 12.5, 24.5, 48.5, 100.0])


def logpdf(r: np.ndarray, sigma: float, eps: float) -> np.ndarray:
    g = (1.0 - eps) * np.exp(-0.5 * (r / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    return np.log(g + eps / 256.0)


def _ll(h, lp, w: tuple[float, float]) -> float:
    """h: [rows visible, sides visible, rows partial, sides partial] (or the older [rows, sides]);
    lp: (log pdf for visible pixels, for partial pixels); w: (rows weight, sides weight)."""
    if len(h) == 2:
        return w[0] * float(np.dot(h[0], lp[0])) + w[1] * float(np.dot(h[1], lp[0]))
    return (w[0] * float(np.dot(h[0], lp[0])) + w[1] * float(np.dot(h[1], lp[0]))
            + w[0] * float(np.dot(h[2], lp[1])) + w[1] * float(np.dot(h[3], lp[1])))


def rescore(rows: pd.DataFrame, feats: pd.DataFrame, sigma: float, eps: float, tau: float,
            w: tuple[float, float], sigma_edge: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows, feats) with llr / llr_prod / truth_llr replaced under the given model (NaN where no hist)."""
    lp = (logpdf(CENTRES, sigma, eps), logpdf(CENTRES, sigma_edge or sigma, eps))
    base = {}
    for r in rows.itertuples():
        bh = json.loads(r.baseline_hists) if isinstance(getattr(r, "baseline_hists", None), str) else None
        if bh:
            v = np.array([_ll(h, lp, w) for h in bh])
            base[r.sid] = float(np.logaddexp.reduce(v) - math.log(len(v)))
    f = feats.copy()
    hs = f["hist"].to_numpy()
    sids = f["sid"].to_numpy()
    new = np.full(len(f), np.nan)
    for i, (h, sid) in enumerate(zip(hs, sids)):
        if isinstance(h, str) and h != "null" and sid in base:
            new[i] = tau * (_ll(json.loads(h), lp, w) - base[sid])
    had = np.isfinite(f["llr"].to_numpy())
    hadp = np.isfinite(f["llr_prod"].to_numpy())
    f["llr"] = np.where(had, new, np.nan)
    f["llr_prod"] = np.where(hadp, new, np.nan)
    tl = f[f.truth].set_index("sid")["llr"]
    r2 = rows.copy()
    r2["truth_llr"] = r2["sid"].map(tl)
    return r2, f


def metrics(rows: pd.DataFrame, feats: pd.DataFrame, split: str) -> dict:
    s = E.add_ranks(rows[rows.split == split], feats)
    out = {}
    for name, g in (("all", s), ("name", s[s.kind == "name"]), ("email", s[s.kind == "email"])):
        rk = g["rank"].astype("float")
        out[f"{name}_top1"] = round(float((rk == 1).sum() / max(len(g), 1)), 3)
        out[f"{name}_top20"] = round(float((rk <= 20).sum() / max(len(g), 1)), 3)
    eg = s[s.quality.isin(G.PIXEL_QUALITIES) & s.truth_llr.notna()]
    out["eg_n"] = int(len(eg))
    out["eg_truth_llr_lt_m3"] = round(float((eg.truth_llr < -3).mean()), 3) if len(eg) else None
    # how often a wrong candidate out-scores the truth on pixels alone (exact/good, both scored)
    by = dict(tuple(feats.groupby("sid")))
    beat = []
    for r in eg.itertuples():
        f = by.get(r.sid)
        if f is None:
            continue
        wrong = f.loc[~f.truth, "llr"].to_numpy()
        wrong = wrong[np.isfinite(wrong)]
        if len(wrong):
            beat.append(float((wrong > r.truth_llr).mean()))
    out["eg_share_wrong_above_truth"] = round(float(np.mean(beat)), 4) if beat else None
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m candidates.pixtune")
    ap.add_argument("--tag", default="_lb")
    ap.add_argument("--held", action="store_true", help="evaluate on the held-out half (one model: --pick)")
    ap.add_argument("--pick", help="sigma=..,eps=..,tau=..,wrows=..,wsides=..[,sedge=..]")
    a = ap.parse_args(argv)
    rows, feats = E.load(a.tag)
    split = "held" if a.held else "tune"
    if a.pick:
        p = dict(kv.split("=") for kv in a.pick.split(","))
        m = dict(sigma=float(p["sigma"]), eps=float(p["eps"]), tau=float(p["tau"]),
                 w=(float(p["wrows"]), float(p["wsides"])), sigma_edge=float(p["sedge"]) if "sedge" in p else None)
        r2, f2 = rescore(rows, feats, **m)
        print(json.dumps({"split": split, "model": p, **metrics(r2, f2, split)}))
        return
    if a.held:
        raise SystemExit("--held needs --pick (choose on the tune half first)")
    print(json.dumps({"split": split, "model": "stored (production v1)", **metrics(rows, feats, split)}))
    grid = itertools.product((0.5,), (7e-4, 1e-2), (2.0, 0.5), ((1, 1), (1, 0.25)), (None, 2.0, 4.0, 8.0))
    for sigma, eps, tau, w, se in grid:
        r2, f2 = rescore(rows, feats, sigma, eps, tau, w, se)
        print(json.dumps({"sigma": sigma, "eps": eps, "tau": tau, "wrows": w[0], "wsides": w[1], "sedge": se,
                          **metrics(r2, f2, split)}), flush=True)


if __name__ == "__main__":
    main()
