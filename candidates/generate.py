"""Candidate generation for gate-cleared bars (ROADMAP Phase 3).

    uv run python -m candidates.generate                 # all cleared bars -> table bar_candidates
    uv run python -m candidates.generate --limit 20 -v
    uv run python -m candidates.generate --stats         # summary of the table
    uv run python -m candidates.generate --limit 20 --dry-run --out-jsonl rows.jsonl   # no DB writes

Only bars whose purpose is `non_victim_likely` are read (the query filters on it and every row is
checked again). Per bar:

1. slot type from the gate's role guess and the visible neighbours (candidates.slots); credential
   and financial numbers, phone numbers and postal addresses are skipped;
2. the gap is measured with gap.measure.estimate, the estimator validated on the benchmark
   (fits the bar's line from the page image, returns pens, sigma, font and size);
3. every pool entry is laid out with the fitted font and size between the visible neighbours
   (bench.widths.Dictionary: advances + kerning at the joins), and fits when
   |width - gap| <= max(0.5, 2 sigma);
4. trust tiers: corroborated (another document shows a fitting text between the same flanks),
   supported (seen in the corpus AND its person is named on the line/page), plausible (either),
   width_only;
5. pixel evidence (evidence.pixels.rerank), only when the visible runs that give the pens fit
   exact/good: the N_RERANK nearest-width fits plus the supported ones are scored against the pixels
   around the bar. Where pixels apply, "supported" also needs llr > 0, and llr < -3 caps a candidate
   at "plausible";
6. within a tier, candidates are ordered by width log-likelihood + pixel llr + corpus/context terms
   (rank_score); stored: the ambiguity (fitting entries per source and tier) and the ranked fits
   with loglik_ratio, best_offset_px and posterior, plus the nearest non-fitting entries.

rank_bar() is shared with the end-to-end self-test (candidates.e2e). A fitting candidate is a
hypothesis, never a result.
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from bench.run import default_blanks
from bench.widths import Dictionary
from render.autofit import DB, load_db_page, spec_for

from . import pool as P
from . import widths as W
from .slots import ATTEMPTED, slot_type

METHOD = "cand-v11"   # v11: line fits no longer depend on pages fitted before (render.autofit.CORPUS_SPECS)
# trust tiers (higher = better). corroborated (a duplicate document shows the string) comes later.
TIER_WIDTH, TIER_PLAUSIBLE, TIER_SUPPORTED, TIER_CORROBORATED = 1, 2, 3, 4
TIER_NAMES = {TIER_WIDTH: "width_only",          # generated / never seen, no link to the page
              TIER_PLAUSIBLE: "plausible",        # seen in the corpus, OR its person is named on the line/page
              TIER_SUPPORTED: "supported",        # seen in the corpus AND its person is named on the line/page
              TIER_CORROBORATED: "corroborated"}  # another document shows this text between the same visible flanks
FLANK_FILE = Path(__file__).resolve().parents[1] / "data" / "candidates" / "flank_reveals.parquet"


@lru_cache(maxsize=1)
def flank_reveals() -> dict:
    """(sha, page, idx) -> [(text, n_docs)] from candidates.flank (cleared bars only); {} if not built."""
    if not FLANK_FILE.exists():
        return {}
    import pandas as pd
    out: dict = collections.defaultdict(list)
    for r in pd.read_parquet(FLANK_FILE).itertuples(index=False):
        out[(r.doc_sha256, int(r.page_no), int(r.idx))].append((r.text, int(r.n_docs)))
    return dict(out)
MIN_TOL = 0.5
TOP_FIT = 50
TOP_NEAR = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS bar_candidates (
    doc_sha256 TEXT NOT NULL,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    slot TEXT NOT NULL,             -- name | email | email_local | email_domain | skip:<reason>
    status TEXT NOT NULL,           -- ok | no_gap | skipped
    font TEXT, size_px REAL,
    gap_px REAL, sigma_px REAL, tol_px REAL,
    left_px REAL, right_px REAL,    -- measured pens (right_px NULL when inferred from the bar edge)
    prefix TEXT, suffix TEXT, right_char TEXT,
    gap_status TEXT,                -- estimate status: ok | line_start | line_end | ...
    pool_size INTEGER,
    n_fit INTEGER,                  -- ambiguity: pool entries within tol
    n_fit_by_source TEXT,           -- JSON {source: n}
    context_persons INTEGER,        -- email slots: persons named in the visible line / gate role
    n_fit_context INTEGER,          -- fitting entries that belong to one of those persons
    candidates TEXT,                -- JSON [{text, err, source, person, prior, fits, tier, score,
                                    --        loglik_ratio, best_offset_px, posterior}] in rank order
    fit_quality TEXT,               -- worst autofit quality of the runs giving the pens (exact|good|fair|poor)
    pixel_status TEXT,              -- ok | not_applied (fit not exact/good) | no_context | off
    pixel_method TEXT, pixel_n_scored INTEGER,
    method TEXT, updated_at REAL,
    PRIMARY KEY (doc_sha256, page_no, idx)
);
"""

def dictionary(slot: str, font: str, size: float) -> tuple[P.Pool, Dictionary]:
    """(pool, widths) for a slot at the fitted font and size: size-independent pair tables cached
    on disk (candidates.widths), bit-identical to bench.widths.Dictionary, bounded in memory."""
    return W.dictionary(slot, font, size)


def cleared_bars(con: sqlite3.Connection, doc: str | None = None) -> list[dict]:
    q = ("SELECT b.doc_sha256, b.page_no, b.idx, b.x, b.y, b.w, b.h, b.n_parts, b.line_id, "
         "b.left_word_text, b.right_word_text, u.purpose, u.reasons FROM bars b "
         "JOIN bar_purpose u USING (doc_sha256, page_no, idx) JOIN documents d ON d.sha256 = b.doc_sha256 "
         "WHERE u.purpose = 'non_victim_likely'" + (" AND d.filename LIKE ?" if doc else "")
         + " ORDER BY b.doc_sha256, b.page_no, b.idx")
    cols = ["doc_sha256", "page_no", "idx", "x", "y", "w", "h", "n_parts", "line_id", "left_word_text",
            "right_word_text", "purpose", "reasons"]
    out = []
    for r in con.execute(q, ((f"{doc}%",) if doc else ())):
        d = dict(zip(cols, r))
        try:
            d["role"] = (json.loads(d.pop("reasons") or "{}").get("llm") or {}).get("role")
        except (ValueError, AttributeError):
            d["role"] = None
        out.append(d)
    return out


def blanks(slot: str, lt: str | None, rt: str | None, est: dict) -> tuple[str, str, str | None]:
    pre, suf = default_blanks(lt, rt)
    if "prefix" in est:
        pre = est["prefix"]
    if "suffix" in est:          # e.g. a justified line's stretched space, taken out of the gap at its width
        suf = est["suffix"]
    if lt and (lt.endswith("@") or lt.lower().endswith("mailto:")):
        pre = ""
    if slot == "email_local" or (rt and rt[0] == "@"):
        suf = ""
    right = rt[0] if (rt and est.get("right_px") is not None) else None
    if est.get("justified_right"):
        right = None             # a (stretched) space still follows the hidden text: no pair kerning
    if est.get("right_px") is None:
        suf, right = "", None
    return pre, suf, right


def line_text(page, bar: dict) -> str:
    lid = bar.get("line_id")
    ws = sorted((w for w in page.words if w.line_id == lid), key=lambda w: w.x0)
    return " ".join(w.text for w in ws if not (w.x1 > bar["x"] and w.x0 < bar["x"] + bar["w"]))


# ---------------------------------------------------------------------------------------- ranking
# Within a trust tier candidates are ordered by a log-score:
#   width log-likelihood + W_PIXELS * pixel llr (evidence.pixels.combine; llr only where pixels apply)
#   + W_DOCS * log(1 + n_docs) + W_PRIOR * log(1 + prior) + W_CTX * context person + W_ONPAGE * person on page
# The weights were tuned on the tuning half of the e2e self-test (candidates.e2e) only.
# tuned 2026-12-19 on the tuning half (158 samples, grid search: top-20 + names top-1 + top-1 / 2)
W_DOCS = 0.0
W_PRIOR = 0.5
W_CTX = 5.0
W_ONPAGE = 0.0       # the person-on-page link already lifts the tier; no extra weight helped
W_PIXELS = 1.0
PIXEL_QUALITIES = ("exact", "good")   # pixel evidence only on lines whose visible text fits this well
N_RERANK = 1000       # nearest-width fits scored by pixels (~7 ms each; open gaps have thousands of fits)
MAX_RERANK = 1200     # plus supported-tier fits, up to this many scored in all
LLR_SUPPORT = 0.0     # "supported" needs llr > this where pixels apply
LLR_CAP = -3.0        # llr below this: never above "plausible"
QUALITY_ORDER = ("exact", "good", "fair", "poor")


def fit_quality(est: dict) -> str | None:
    """Worst autofit quality of the visible runs that gave the gap's pens (None: no run measured)."""
    qs = [q for q in (est.get("left_quality"), est.get("right_quality")) if q in QUALITY_ORDER]
    return max(qs, key=QUALITY_ORDER.index) if qs else None


def assign_tiers(seen, in_ctx, in_doc, llr, pixels_apply: bool) -> np.ndarray:
    """Trust tier per candidate. seen: in the corpus; in_ctx/in_doc: its person is named on the line /
    page; llr: pixel log-likelihood ratio (NaN = not scored). Where pixels apply, "supported" also needs
    llr > LLR_SUPPORT, and llr < LLR_CAP caps the tier at "plausible". Without pixels, "plausible" at most."""
    seen, in_ctx, in_doc = (np.asarray(a, bool) for a in (seen, in_ctx, in_doc))
    llr = np.asarray(llr, np.float64)
    link = in_ctx | in_doc
    # "supported" needs the pixels to have been checked and to agree: on the realistic self-test, supported
    # without a pixel check was right 7 of 33 times (corpus + named on a page full of names means little)
    sup = seen & link & bool(pixels_apply)
    if pixels_apply:
        sup &= np.nan_to_num(llr, nan=-np.inf) > LLR_SUPPORT
    tier = np.where(sup, TIER_SUPPORTED, np.where(seen | link, TIER_PLAUSIBLE, TIER_WIDTH))
    if pixels_apply:
        tier = np.where(np.nan_to_num(llr, nan=0.0) < LLR_CAP, np.minimum(tier, TIER_PLAUSIBLE), tier)
    return tier


def rank_score(err, sigma: float, llr, ndocs, prior, in_ctx, in_doc, weights: dict | None = None) -> np.ndarray:
    """Within-tier log-score (see the module constants). llr NaN = not scored (no pixel term)."""
    from evidence.pixels import combine
    w = {"docs": W_DOCS, "prior": W_PRIOR, "ctx": W_CTX, "onpage": W_ONPAGE, "pixels": W_PIXELS, **(weights or {})}
    s = combine(err, sigma, w["pixels"] * np.asarray(llr, np.float64))
    return (s + w["docs"] * np.log1p(np.asarray(ndocs, np.float64))
            + w["prior"] * np.log1p(np.maximum(np.asarray(prior, np.float64), 0.0))
            + w["ctx"] * np.asarray(in_ctx, np.float64) + w["onpage"] * np.asarray(in_doc, np.float64))


@dataclass
class Ranking:
    """Everything rank_bar knows about one bar (arrays aligned with `fit`, in final rank order)."""
    status: str
    est: dict | None = None
    font: str | None = None              # face the hidden text is laid out in (may differ from est["font"])
    pre: str = ""
    suf: str = ""
    right: str | None = None
    tol: float = 0.0
    pl: P.Pool | None = None
    w: np.ndarray | None = None          # gap width of every pool entry
    err: np.ndarray | None = None        # w - measured gap (signed)
    keep: np.ndarray | None = None       # pool entries considered (leave-doc-out views drop some)
    n_docs: np.ndarray | None = None
    prior: np.ndarray | None = None
    fit: np.ndarray | None = None
    seen: np.ndarray | None = None
    in_ctx: np.ndarray | None = None
    in_doc: np.ndarray | None = None
    llr: np.ndarray | None = None
    offset: np.ndarray | None = None
    post: np.ndarray | None = None
    tier: np.ndarray | None = None
    score: np.ndarray | None = None
    ctx: set = field(default_factory=set)
    corr: list = field(default_factory=list)          # flank reveals that fit (corroborated tier, rank first)
    corr_capped: list = field(default_factory=list)   # flank reveals the pixels contradict (llr < LLR_CAP)
    quality: str | None = None
    pixels_apply: bool = False
    pixel: dict = field(default_factory=dict)   # status, method, quality, n_scored, secs

    def rank_of(self, i: int) -> int | None:
        """1-based rank of pool entry i among the ranked fits (after corroborated), None if it does not fit."""
        hit = np.flatnonzero(self.fit == i)
        return int(hit[0]) + 1 + len(self.corr) if len(hit) else None


FACE_PROBE = 40      # nearest-width fits per face when choosing between a bold face and its regular pair
FACE_MARGIN = 10.0   # nats by which the bold face must explain the pixels better to be kept


def choose_face(bar, page, slot, est, pre, suf, right, tol, keep, lt, pixels_apply) -> tuple[str, dict | None]:
    """Face of the hidden text. The estimator takes its font from the visible neighbours, and next to a
    bold label ("Name:" in bold, value in regular) the hidden text is mostly the regular face (e2e
    tuning half: 20 of 22 bars fitted bold hid regular text, apart from old Liberation-bold line fits).
    So a bold fitted face with a regular pair gives the regular face, unless pixel evidence applies and
    the bold face's nearest-width candidates explain the pixels better by FACE_MARGIN nats (best
    marginal log-likelihood of each face's FACE_PROBE nearest-width fits)."""
    from evidence import pixels as PX
    f = est["font"]
    reg = PX.regular_of(f) if PX.is_bold(f) else None
    if reg is None:
        return f, None
    if not pixels_apply:
        return reg, None
    best = {}
    for face in (reg, f):
        pl, d = dictionary(slot, face, float(est["size_px"]))
        e = np.asarray(d.gap_widths(pre, suf, right), np.float64) - est["width_px"]
        ok = np.abs(e) <= tol
        if keep is not None and len(keep) == len(ok):
            ok &= keep
        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(np.abs(e[idx]), kind="stable")[:FACE_PROBE]]
        if not len(idx):
            continue
        res = PX.rerank(page, bar, est, [pl.words[i] for i in idx], e[idx], pre, suf, n=len(idx), font=face)
        if res["status"] == "ok" and res["candidates"]:
            best[face] = max(c["loglik"] for c in res["candidates"])
    probe = {k: round(v, 2) for k, v in best.items()}
    if f in best and (reg not in best or best[f] > best[reg] + FACE_MARGIN):
        return f, probe
    return reg, probe


def pool_slot(slot: str, page, bar: dict) -> str:
    """Pool used for a slot: names on a visible line written in capitals are tried in capitals."""
    if slot == "name" and P.is_caps_line(line_text(page, bar)):
        return "name_upper"
    return slot


def rank_bar(bar: dict, page, slot: str, view=None, flank: bool = True, pixels: bool = True,
             n_rerank: int = N_RERANK, weights: dict | None = None,
             pixel_qualities: tuple = PIXEL_QUALITIES, always_score=(), diag_n_rerank: int | None = None) -> Ranking:
    """Width fit, trust tiers, pixel evidence and ranking for one bar. Shared by the generator and the
    e2e self-test. view: optional candidates.loo.View (leave-doc-out mask and counts); pixel_qualities:
    line-fit qualities on which pixel evidence is used (the self-test widens it for diagnostics);
    always_score: pool indices scored whenever they fit (self-test: the truth); diag_n_rerank: n_rerank on
    qualities outside PIXEL_QUALITIES (diagnostics only)."""
    from gap.measure import estimate

    est = estimate(page, bar)
    if not est or not est.get("font") or not est.get("size_px") or not np.isfinite(est["width_px"]):
        return Ranking("no_gap", est=est)
    lt = bar.get("left_word_text") or None
    rt = bar.get("right_word_text") or None
    pre, suf, right = blanks(slot, lt, rt, est)
    sigma = float(est["sigma_px"])
    tol = max(MIN_TOL, 2 * sigma)
    quality = fit_quality(est)
    apply = bool(pixels) and quality in pixel_qualities
    keep = view.keep if view is not None else None
    pslot = pool_slot(slot, page, bar)
    font, face_probe = choose_face(bar, page, pslot, est, pre, suf, right, tol, keep, lt, apply)
    pl, d = dictionary(pslot, font, float(est["size_px"]))
    w = np.asarray(d.gap_widths(pre, suf, right), np.float64)
    err = w - est["width_px"]
    if keep is None:
        keep = np.ones(len(pl), bool)
    ndocs_all = view.n_docs if view is not None else (pl.n_docs if pl.n_docs is not None else np.zeros(len(pl), int))
    prior_all = view.prior if view is not None else pl.prior
    fit = np.flatnonzero((np.abs(err) <= tol) & keep)
    ctx: set = set()
    if slot.startswith("email"):
        # the address owner is often visible on the line ("Name <[bar]>") or named by the gate's
        # role guess (made from visible context only); their own forms rank first
        ctx = P.persons_in(" ".join([bar.get("role") or "", line_text(page, bar)]))
    # persons named anywhere in the page's visible text (not under any bar): "is this person in the document?"
    on_page = P.persons_in(" ".join(w_.text for w_ in page.words)) if pl.owners is not None else set()
    owners = [set(o.split("|")) - {""} for o in pl.owners[fit]] if pl.owners is not None else [set()] * len(fit)
    in_ctx = np.array([bool(o & ctx) for o in owners], bool) if ctx else np.zeros(len(fit), bool)
    in_doc = np.array([bool(o & on_page) for o in owners], bool)
    ndocs = ndocs_all[fit]
    seen = ndocs > 0

    # flank corroboration: text another document shows between the same visible flanks, if it fits
    corr = []
    reveals = flank_reveals().get((bar.get("doc_sha256"), bar.get("page_no"), bar.get("idx")), []) if flank else []
    if reveals:
        texts = [t for t, _ in reveals]
        wf = Dictionary(texts, spec_for(font, float(est["size_px"]))).gap_widths(pre, suf, right)
        for (t, n), wv in sorted(zip(reveals, wf), key=lambda z: (-z[0][1], abs(z[1] - est["width_px"]))):
            if abs(wv - est["width_px"]) <= tol:
                corr.append({"text": t, "err": round(float(wv - est["width_px"]), 3), "source": "corpus_flank",
                             "person": "", "prior": float(n), "fits": True, "n_docs": n, "context_person": False,
                             "person_on_page": False, "tier": TIER_NAMES[TIER_CORROBORATED]})

    llr = np.full(len(fit), np.nan)
    offset = np.full(len(fit), np.nan)
    post = np.full(len(fit), np.nan)
    pix = {"status": "not_applied" if pixels else "off", "method": None, "quality": quality, "n_scored": 0,
           "face_probe": face_probe}
    if apply and (len(fit) or corr):
        from evidence import pixels as PX
        t1 = time.time()
        base = assign_tiers(seen, in_ctx, in_doc, np.full(len(fit), np.inf), False)
        nr = n_rerank if (quality in PIXEL_QUALITIES or diag_n_rerank is None) else diag_n_rerank
        near = np.argsort(np.abs(err[fit]), kind="stable")[:nr]
        forced = np.flatnonzero(np.isin(fit, np.asarray(list(always_score), int)))
        extra = np.flatnonzero(base >= TIER_SUPPORTED)
        extra = extra[np.argsort(-ndocs[extra], kind="stable")]
        sel = list(dict.fromkeys(forced.tolist() + near.tolist() + extra.tolist()))[:max(MAX_RERANK, len(near)) + len(forced)]
        texts = [pl.words[fit[j]] for j in sel] + [c["text"] for c in corr if c["text"] not in d.index]
        errs = [float(err[fit[j]]) for j in sel] + [c["err"] for c in corr if c["text"] not in d.index]
        res = PX.rerank(page, bar, est, texts, errs, pre, suf, n=len(texts), font=font)
        pix.update(status=res["status"], method=res["method"], n_scored=len(res["candidates"]),
                   pixel_context_quality=res.get("quality"), secs=round(time.time() - t1, 2))
        if res["status"] == "ok":
            by_text = {r["text"]: r for r in res["candidates"]}
            if PX.DIAG:
                pix["hist_by_text"] = {t: r.get("hist") for t, r in by_text.items()}
                pix["baseline_hists"] = res.get("baseline_hists")
            for j in sel:
                r = by_text.get(pl.words[fit[j]])
                if r is not None and r["loglik_ratio"] is not None:
                    llr[j], offset[j], post[j] = r["loglik_ratio"], r["best_offset_px"], r["posterior"]
            for c in corr:
                r = by_text.get(c["text"])
                if r is not None:
                    c.update(loglik_ratio=r["loglik_ratio"], best_offset_px=r["best_offset_px"], posterior=r["posterior"])
                    if r["loglik_ratio"] is not None and r["loglik_ratio"] < LLR_CAP:
                        c["tier"] = TIER_NAMES[TIER_PLAUSIBLE]   # pixels contradict the reveal
        else:
            apply = False
    tier = assign_tiers(seen, in_ctx, in_doc, llr, apply)
    score = rank_score(err[fit], sigma, llr if apply else np.full(len(fit), np.nan), ndocs, prior_all[fit],
                       in_ctx, in_doc, weights)
    order = np.lexsort((-score, -tier))
    corr_ok = [c for c in corr if c["tier"] == TIER_NAMES[TIER_CORROBORATED]]
    corr_cap = [c for c in corr if c["tier"] != TIER_NAMES[TIER_CORROBORATED]]
    return Ranking("ok", est=est, font=font, pre=pre, suf=suf, right=right, tol=tol, pl=pl, w=w, err=err, keep=keep,
                   n_docs=ndocs_all, prior=prior_all, fit=fit[order], seen=seen[order], in_ctx=in_ctx[order],
                   in_doc=in_doc[order], llr=llr[order], offset=offset[order], post=post[order], tier=tier[order],
                   score=score[order], ctx=ctx, corr=corr_ok, corr_capped=corr_cap, quality=quality, pixels_apply=apply,
                   pixel=pix)


def _num(x, nd=3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def candidates_for(bar: dict, page, slot: str) -> dict:
    rk = rank_bar(bar, page, slot)
    if rk.status != "ok":
        return {"status": rk.status}
    est, pl, w, err, fit = rk.est, rk.pl, rk.w, rk.err, rk.fit
    pos = {int(i): k for k, i in enumerate(fit.tolist())}

    def item(i, fits):
        own = set(str(pl.owners[i]).split("|")) - {""} if pl.owners is not None else {str(pl.person[i])}
        k = pos.get(int(i))
        out = {"text": pl.words[i], "err": round(float(err[i]), 3), "source": str(pl.source[i]),
               "person": str(pl.person[i]), "prior": round(float(rk.prior[i]), 2), "fits": fits,
               "n_docs": int(rk.n_docs[i]), "context_person": bool(own & rk.ctx),
               "person_on_page": bool(rk.in_doc[k]) if k is not None else False,
               "tier": TIER_NAMES[int(rk.tier[k])] if (fits and k is not None) else "near_miss"}
        if k is not None:
            out.update(score=_num(rk.score[k]), loglik_ratio=_num(rk.llr[k]), best_offset_px=_num(rk.offset[k], 4),
                       posterior=_num(rk.post[k], 5))
        return out

    corr = rk.corr
    corr_texts = {c["text"] for c in corr + rk.corr_capped}
    fit_items = [c for c in (item(i, True) for i in fit[:TOP_FIT]) if c["text"] not in corr_texts]
    if rk.corr_capped:   # contradicted reveals go below the supported tier
        k = sum(c["tier"] == TIER_NAMES[TIER_SUPPORTED] for c in fit_items)
        fit_items = fit_items[:k] + rk.corr_capped + fit_items[k:]
    tiers_count = {TIER_NAMES[t]: int((rk.tier == t).sum()) for t in (TIER_SUPPORTED, TIER_PLAUSIBLE, TIER_WIDTH)}
    tiers_count[TIER_NAMES[TIER_PLAUSIBLE]] += len(rk.corr_capped)
    tiers_count = {TIER_NAMES[TIER_CORROBORATED]: len(corr), **tiers_count}
    near = np.argsort(np.abs(err), kind="stable")
    near = near[(np.abs(err[near]) > rk.tol) & rk.keep[near]][:TOP_NEAR]
    by_src = collections.Counter(pl.source[fit].tolist())
    if corr or rk.corr_capped:
        by_src["corpus_flank"] = len(corr) + len(rk.corr_capped)
    return {"status": "ok", "font": rk.font, "size_px": float(est["size_px"]),
            "left_px": round(float(est["left_px"]), 4),
            "right_px": None if est.get("right_px") is None else round(float(est["right_px"]), 4),
            "gap_px": round(float(est["width_px"]), 4), "sigma_px": round(float(est["sigma_px"]), 4),
            "tol_px": round(rk.tol, 4), "prefix": rk.pre, "suffix": rk.suf, "right_char": rk.right,
            "gap_status": est.get("status"), "pool_size": len(pl), "n_fit": int(len(fit)) + len(corr) + len(rk.corr_capped),
            "n_fit_by_source": json.dumps(dict(by_src)),
            "context_persons": len(rk.ctx), "n_fit_context": int(rk.in_ctx.sum()),
            "n_fit_by_tier": json.dumps(tiers_count),
            "fit_quality": rk.quality, "pixel_status": rk.pixel.get("status"),
            "pixel_method": rk.pixel.get("method"), "pixel_n_scored": rk.pixel.get("n_scored"),
            "candidates": json.dumps(corr + fit_items + [item(i, False) for i in near])}


def run(db: Path = DB, doc: str | None = None, limit: int | None = None, verbose: bool = False,
        shard: tuple[int, int] = (0, 1), dry_run: bool = False, out_jsonl: Path | None = None) -> dict:
    """dry_run: open the database read-only and write nothing to it (rows go to out_jsonl if given)."""
    if dry_run:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=120)
        have = set()
    else:
        con = sqlite3.connect(str(db), timeout=120)
        con.executescript(SCHEMA)
        have = {r[1] for r in con.execute("PRAGMA table_info(bar_candidates)")}
    jf = open(out_jsonl, "w") if out_jsonl else None
    col_types = {"left_px": "REAL", "right_px": "REAL", "context_persons": "INTEGER", "n_fit_context": "INTEGER",
                 "n_fit_by_tier": "TEXT", "fit_quality": "TEXT", "pixel_status": "TEXT", "pixel_method": "TEXT",
                 "pixel_n_scored": "INTEGER"}
    for col in ([] if dry_run else col_types):
        if col not in have:
            try:
                con.execute(f"ALTER TABLE bar_candidates ADD COLUMN {col} {col_types[col]}")
            except sqlite3.OperationalError:  # another shard added it first
                pass
    bars = cleared_bars(con, doc)
    i, n = shard
    if n > 1:  # split by page so each page is fitted by one process
        bars = [b for b in bars if (int(b["doc_sha256"][:8], 16) + int(b["page_no"])) % n == i]
    if limit:
        bars = bars[:limit]
    t0, counts = time.time(), collections.Counter()
    page_key, page = None, None
    for k, bar in enumerate(bars):
        if bar["purpose"] != "non_victim_likely":  # belt and braces: never touch other classes
            raise RuntimeError("non-cleared bar reached candidate generation")
        slot = slot_type(bar["role"], bar["left_word_text"], bar["right_word_text"])
        row = {"slot": slot}
        if slot not in ATTEMPTED:
            row["status"] = "skipped"
        elif bar["line_id"] is None:
            row["status"] = "no_gap"
        else:
            key = (bar["doc_sha256"], bar["page_no"])
            if key != page_key:
                page_key, page = key, load_db_page(con, *key)
            try:
                row.update(candidates_for(bar, page, slot))
            except Exception as e:  # noqa: BLE001
                row["status"] = "no_gap"
                if verbose:
                    print(f"  error {bar['idx']}: {type(e).__name__}: {e}", file=sys.stderr)
        counts[(slot if slot in ATTEMPTED else "skip", row["status"])] += 1
        cols = ["doc_sha256", "page_no", "idx", "slot", "status", "font", "size_px", "gap_px", "sigma_px", "tol_px",
                "left_px", "right_px",
                "prefix", "suffix", "right_char", "gap_status", "pool_size", "n_fit", "n_fit_by_source",
                "context_persons", "n_fit_context", "n_fit_by_tier", "fit_quality", "pixel_status", "pixel_method",
                "pixel_n_scored", "candidates", "method", "updated_at"]
        vals = {**{c: None for c in cols}, **row, "doc_sha256": bar["doc_sha256"], "page_no": bar["page_no"],
                "idx": bar["idx"], "method": METHOD, "updated_at": time.time()}
        if jf:
            jf.write(json.dumps({c: vals[c] for c in cols if c != "updated_at"}) + "\n")
        if not dry_run:
            with con:
                con.execute(f"INSERT OR REPLACE INTO bar_candidates ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                            [vals[c] for c in cols])
        if verbose and row["status"] == "ok":
            print(f"  {k + 1}/{len(bars)} {slot:12s} gap {row['gap_px']:.2f}±{row['sigma_px']:.2f} "
                  f"{row['font']} {row['size_px']:g}px n_fit={row['n_fit']}", file=sys.stderr)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(bars)} bars, {time.time() - t0:.0f}s", flush=True)
    con.close()
    if jf:
        jf.close()
    out = {"bars": len(bars), "secs": round(time.time() - t0, 1),
           "by_slot_status": {f"{a}/{b}": n for (a, b), n in sorted(counts.items())}}
    print(json.dumps(out, indent=1))
    return out


def stats(db: Path = DB) -> dict:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT slot, status, n_fit, gap_status FROM bar_candidates").fetchall()
    rows2 = con.execute("SELECT slot, status, n_fit, gap_status, COALESCE(context_persons, 0), "
                        "COALESCE(n_fit_context, 0) FROM bar_candidates").fetchall()
    out: dict = {"rows": len(rows), "by_slot_status": dict(collections.Counter(f"{s}/{t}" for s, t, _, _ in rows))}
    for slot in ATTEMPTED:
        n = np.array([f for s, t, f, _ in rows if s == slot and t == "ok"])
        if len(n):
            cx = np.array([c for s, t, _, _, c, _ in rows2 if s == slot and t == "ok"])
            cn = np.array([f for s, t, _, _, _, f in rows2 if s == slot and t == "ok"])
            out[slot + "_context"] = {"with_context_person": int((cx > 0).sum()),
                                      "context_fit_0": int(((cx > 0) & (cn == 0)).sum()),
                                      "context_fit_1": int(((cx > 0) & (cn == 1)).sum()),
                                      "context_fit_2_5": int(((cx > 0) & (cn >= 2) & (cn <= 5)).sum()),
                                      "context_fit_gt5": int(((cx > 0) & (cn > 5)).sum())}
            out[slot] = {"bars": int(len(n)), "n_fit_0": int((n == 0).sum()), "n_fit_1": int((n == 1).sum()),
                         "n_fit_2_10": int(((n >= 2) & (n <= 10)).sum()), "n_fit_11_100": int(((n > 10) & (n <= 100)).sum()),
                         "n_fit_gt100": int((n > 100).sum()), "median_n_fit": float(np.median(n))}
    print(json.dumps(out, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m candidates.generate")
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--doc", help="filename prefix")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: process the i-th of n page shards")
    ap.add_argument("--dry-run", action="store_true", help="read-only: write nothing to the database")
    ap.add_argument("--out-jsonl", help="also write each row as JSON to this file")
    a = ap.parse_args(argv)
    if a.stats:
        stats(Path(a.db))
    else:
        i, n = (int(x) for x in a.shard.split("/"))
        run(Path(a.db), a.doc, a.limit, a.verbose, (i, n), a.dry_run,
            Path(a.out_jsonl) if a.out_jsonl else None)


if __name__ == "__main__":
    main()
