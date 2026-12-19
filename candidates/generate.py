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
4. stored: the ambiguity (number of fitting entries, per source) and the fitting entries ranked
   by corpus prior (width fit is not yet weighed against prior; that is Phase 4), plus the few
   nearest non-fitting entries for diagnostics.

Width is the only evidence here. A fitting candidate is a hypothesis, never a result.
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from bench.run import default_blanks
from bench.widths import Dictionary
from render.autofit import DB, load_db_page, spec_for

from . import pool as P
from . import widths as W
from .slots import ATTEMPTED, slot_type

METHOD = "cand-v6"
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
    candidates TEXT,                -- JSON [{text, err, source, person, prior, fits}]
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
    if lt and (lt.endswith("@") or lt.lower().endswith("mailto:")):
        pre = ""
    if slot == "email_local" or (rt and rt[0] == "@"):
        suf = ""
    right = rt[0] if (rt and est.get("right_px") is not None) else None
    if est.get("right_px") is None:
        suf, right = "", None
    return pre, suf, right


def line_text(page, bar: dict) -> str:
    lid = bar.get("line_id")
    ws = sorted((w for w in page.words if w.line_id == lid), key=lambda w: w.x0)
    return " ".join(w.text for w in ws if not (w.x1 > bar["x"] and w.x0 < bar["x"] + bar["w"]))


def candidates_for(bar: dict, page, slot: str) -> dict:
    from gap.measure import estimate

    est = estimate(page, bar)
    if not est or not est.get("font") or not est.get("size_px") or not np.isfinite(est["width_px"]):
        return {"status": "no_gap"}
    lt = bar.get("left_word_text") or None
    rt = bar.get("right_word_text") or None
    pre, suf, right = blanks(slot, lt, rt, est)
    pl, d = dictionary(slot, est["font"], float(est["size_px"]))
    w = d.gap_widths(pre, suf, right)
    err = np.abs(w - est["width_px"])
    tol = max(MIN_TOL, 2 * float(est["sigma_px"]))
    fit = np.flatnonzero(err <= tol)
    ctx: set = set()
    if slot.startswith("email"):
        # the address owner is often visible on the line ("Name <[bar]>") or named by the gate's
        # role guess (made from visible context only); their own forms rank first
        ctx = P.persons_in(" ".join([bar.get("role") or "", line_text(page, bar)]))
    # persons named anywhere in the page's visible text (not under any bar): "is this person in the document?"
    on_page = P.persons_in(" ".join(w.text for w in page.words)) if pl.owners is not None else set()
    owners = [set(o.split("|")) - {""} for o in pl.owners[fit]] if pl.owners is not None else [set()] * len(fit)
    in_ctx = np.array([bool(o & ctx) for o in owners], bool) if ctx else np.zeros(len(fit), bool)
    in_doc = np.array([bool(o & on_page) for o in owners], bool)
    seen = pl.n_docs[fit] > 0 if pl.n_docs is not None else np.zeros(len(fit), bool)
    tier = np.where(seen & (in_ctx | in_doc), TIER_SUPPORTED, np.where(seen | in_ctx | in_doc, TIER_PLAUSIBLE, TIER_WIDTH))
    ndocs = pl.n_docs[fit] if pl.n_docs is not None else np.zeros(len(fit), int)
    order = np.lexsort((err[fit], -pl.prior[fit], -ndocs, ~in_ctx, -tier))   # tier, context person, docs, prior, width
    fit, tier, in_ctx, in_doc = fit[order], tier[order], in_ctx[order], in_doc[order]
    tier_of = dict(zip(fit.tolist(), tier.tolist()))
    in_doc_of = dict(zip(fit.tolist(), in_doc.tolist()))
    near = np.argsort(err, kind="stable")
    near = near[err[near] > tol][:TOP_NEAR]

    def item(i, fits):
        own = set(str(pl.owners[i]).split("|")) - {""} if pl.owners is not None else {str(pl.person[i])}
        return {"text": pl.words[i], "err": round(float(w[i] - est["width_px"]), 3), "source": str(pl.source[i]),
                "person": str(pl.person[i]), "prior": round(float(pl.prior[i]), 2), "fits": fits,
                "n_docs": int(pl.n_docs[i]) if pl.n_docs is not None else 0,
                "context_person": bool(own & ctx), "person_on_page": bool(in_doc_of.get(i, False)),
                "tier": TIER_NAMES[tier_of[i]] if fits else "near_miss"}

    # flank corroboration: text another document shows between the same visible flanks, if it fits
    corr = []
    reveals = flank_reveals().get((bar.get("doc_sha256"), bar.get("page_no"), bar.get("idx")), [])
    if reveals:
        texts = [t for t, _ in reveals]
        wf = Dictionary(texts, spec_for(est["font"], float(est["size_px"]))).gap_widths(pre, suf, right)
        for (t, n), wv in sorted(zip(reveals, wf), key=lambda z: (-z[0][1], abs(z[1] - est["width_px"]))):
            if abs(wv - est["width_px"]) <= tol:
                corr.append({"text": t, "err": round(float(wv - est["width_px"]), 3), "source": "corpus_flank",
                             "person": "", "prior": float(n), "fits": True, "n_docs": n, "context_person": False,
                             "person_on_page": False, "tier": TIER_NAMES[TIER_CORROBORATED]})
    corr_texts = {c["text"] for c in corr}
    fit_items = [c for c in (item(i, True) for i in fit[:TOP_FIT]) if c["text"] not in corr_texts]
    tiers_count = {TIER_NAMES[t]: int((tier == t).sum()) for t in (TIER_SUPPORTED, TIER_PLAUSIBLE, TIER_WIDTH)}
    tiers_count = {TIER_NAMES[TIER_CORROBORATED]: len(corr), **tiers_count}

    by_src = collections.Counter(pl.source[fit].tolist())
    if corr:
        by_src["corpus_flank"] = len(corr)
    return {"status": "ok", "font": est["font"], "size_px": float(est["size_px"]),
            "left_px": round(float(est["left_px"]), 4),
            "right_px": None if est.get("right_px") is None else round(float(est["right_px"]), 4),
            "gap_px": round(float(est["width_px"]), 4), "sigma_px": round(float(est["sigma_px"]), 4),
            "tol_px": round(tol, 4), "prefix": pre, "suffix": suf, "right_char": right,
            "gap_status": est.get("status"), "pool_size": len(pl), "n_fit": int(len(fit)) + len(corr),
            "n_fit_by_source": json.dumps(dict(by_src)),
            "context_persons": len(ctx), "n_fit_context": int(in_ctx.sum()),
            "n_fit_by_tier": json.dumps(tiers_count),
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
    for col in ([] if dry_run else ("left_px", "right_px", "context_persons", "n_fit_context", "n_fit_by_tier")):
        if col not in have:
            try:
                con.execute(f"ALTER TABLE bar_candidates ADD COLUMN {col} {'TEXT' if col.endswith('by_tier') else 'INTEGER' if col.startswith(('context', 'n_')) else 'REAL'}")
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
                "context_persons", "n_fit_context", "n_fit_by_tier", "candidates", "method", "updated_at"]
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
