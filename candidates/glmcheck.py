"""GLM context check: does a candidate fit the visible context of its bar? (ROADMAP Phase 4.3)

GLM (z.ai, llm/client.py) reads the page's visible text around one cleared bar, with that bar marked
[TARGET] and every other bar [REDACTED], and rates each of the bar's top candidates for how well it fits
(who would plausibly be named or addressed there), plus the chance that none of them fits. It sees no
pixels and no widths: an independent layer next to the width and pixel evidence.

Measured before it is trusted: `evaluate` runs it on the e2e self-test (visible text hidden under painted
bars, truth known; tune half for choices, held half once). There, every other visible occurrence of the
hidden text's tokens on the page is masked too, since real documents usually redact a person everywhere.

    uv run python -m candidates.glmcheck eval --tag _re --split tune --n 60
    uv run python -m candidates.glmcheck run              # cleared bars -> table bar_glmcheck (viewer, info only)

Held-out result (pixels-v2 self-test): names 65.7% -> 71.4% top-1 when combined with the generator order,
emails worse (72% -> 44%). So `run` stores the opinion for the viewer as information only: it never enters
ranking or trust tiers.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import e2e as E
from . import generate as G

PROMPT_VERSION = "glmcheck-1"   # masking v2: substrings
K = 10                 # candidates shown per bar
CONTEXT_LINES = 8      # lines above and below the target line
MAX_CHARS = 3000
RUN_SLOTS = ("name", "name_upper", "email", "email_local")   # measured on these only; phones/addresses: no

SYSTEM = ("You check candidate fillers for one redaction in a publicly released document. Judge only from "
          "the visible text you are given. Reply with strict JSON only.")

TEMPLATE = """Visible text of a document page. [TARGET] marks the redaction to fill; [REDACTED] marks other
redactions (unknown text). Words are from OCR and may contain errors.

---
{context}
---

Each candidate below fits the physical width of [TARGET] equally well, so judge only whether it fits the
context: the kind of item expected there ({slot}), consistency with names, email addresses, greetings,
signatures, roles and places visible on the page, and the writing conventions of the document. Do not
prefer a candidate for being famous.

Candidates:
{cands}

For each candidate give p = the probability (0 to 1) that it is the redacted text, and give none = the
probability that none of them is. The p values and none should sum to about 1."""

SCHEMA = '{"p": [<one number per candidate, in order>], "none": <number>, "why": "<one short sentence>"}'


def _lines(words, bars: list[dict], target: tuple[int, float, float] | None, mask: set[str]) -> list[str]:
    """Page text by line, top to bottom; bars on a line become [REDACTED] (target: [TARGET])."""
    by: dict[int, list[tuple[float, str]]] = {}
    ys: dict[int, float] = {}
    tl, tx0, tx1 = target if target else (None, None, None)
    for w in words:
        if w.line_id < 0:
            continue
        cx = (w.x0 + w.x1) / 2
        if tl is not None and w.line_id == tl and tx0 - 0.5 <= cx <= tx1 + 0.5:
            continue                                          # under the target bar
        txt = w.text
        if mask and any(m in txt.lower() for m in mask):    # also inside addresses, e.g. jsmith@...
            txt = "[REDACTED]"
        by.setdefault(w.line_id, []).append((w.x0, txt))
        ys[w.line_id] = min(ys.get(w.line_id, 1e9), w.y0)
    for b in bars:
        if b.get("line_id") is None:
            continue
        lid = int(b["line_id"])
        is_t = tl is not None and lid == tl and abs(b["x"] - tx0) < 3
        by.setdefault(lid, []).append((float(b["x"]), "[TARGET]" if is_t else "[REDACTED]"))
        ys.setdefault(lid, float(b["y"]))
    if tl is not None and not any(t == "[TARGET]" for _, t in by.get(tl, [])):
        by.setdefault(tl, []).append((tx0, "[TARGET]"))
    order = sorted(by, key=lambda k: ys.get(k, 0))
    return [(k, " ".join(t for _, t in sorted(by[k]))) for k in order]


def context_text(words, bars, target, mask=frozenset()) -> str:
    lines = _lines(words, bars, target, set(mask))
    ti = next((i for i, (k, _) in enumerate(lines) if k == target[0]), 0)
    sel = lines[max(0, ti - CONTEXT_LINES): ti + CONTEXT_LINES + 1]
    txt = "\n".join(t for _, t in sel)
    if len(txt) > MAX_CHARS:                         # keep the target line in view
        i = txt.find("[TARGET]")
        a = max(0, i - MAX_CHARS // 2)
        txt = txt[a:a + MAX_CHARS]
    return txt


def build_prompt(context: str, slot: str, cands: list[str]) -> str:
    slot_txt = {"email": "an email address", "email_local": "the part of an email address before the @",
                "name": "a person's name", "name_upper": "a person's name in capitals"}.get(slot, slot)
    return TEMPLATE.format(context=context, slot=slot_txt,
                           cands="\n".join(f"{i + 1}. {c}" for i, c in enumerate(cands)))


def parse(reply: dict, n: int) -> tuple[np.ndarray, float] | None:
    try:
        p = np.array([float(x) for x in reply["p"]], np.float64)
        none = float(reply.get("none", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    if len(p) != n or not np.isfinite(p).all():
        return None
    p, none = np.clip(p, 0, 1), min(max(none, 0.0), 1.0)
    s = p.sum() + none
    return (p / s, none / s) if s > 0 else (np.full(n, 1.0 / (n + 1)), 1.0 / (n + 1))


# ------------------------------------------------------------------------------ e2e evaluation
GENERIC = {"gmail", "yahoo", "hotmail", "aol", "com", "org", "net", "edu", "gov", "mail", "outlook", "msn",
           "icloud", "live", "me", "co", "uk", "info", "biz", "us"}


def truth_tokens(truth: str) -> set[str]:
    """Tokens of the hidden text (3+ letters, not generic address parts) to mask wherever they appear."""
    return {x for x in (t.lower() for t in re.split(r"[^A-Za-z0-9]+", truth)) if len(x) >= 3 and x not in GENERIC}
def production_order(f, sigma: float, quality: str) -> np.ndarray:
    """Row positions of f in the generator's own order (as e2e.production_rank)."""
    col = f.llr_prod if "llr_prod" in f else f.llr
    apply = quality in G.PIXEL_QUALITIES and np.isfinite(col.to_numpy()).any()
    llr = col.to_numpy() if apply else np.full(len(f), np.nan)
    tier = G.assign_tiers(f.ndocs.to_numpy() > 0, f.in_ctx.to_numpy(), f.in_doc.to_numpy(), llr, apply)
    score = G.rank_score(f.err.to_numpy(), sigma, llr, f.ndocs.to_numpy(), f.prior.to_numpy(),
                         f.in_ctx.to_numpy(), f.in_doc.to_numpy())
    return np.lexsort((-score, -tier))


def e2e_items(tag: str, split: str, n: int, seed: int = 7, n_sample: int = 300) -> list[dict]:
    """Self-test bars whose truth is among the generator's top K: context, slot, the K candidates."""
    from render.autofit import DB, load_db_page
    rows, feats = E.load(tag)
    rows = rows[(rows.split == split) & rows.ok & rows.truth_fits.fillna(False)]
    by = dict(tuple(feats.groupby("sid")))
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=300)
    targets = {t["sid"]: t for t in E.sample(con, n_sample, seed)}
    out = []
    for r in rows.itertuples():
        f = by.get(r.sid)
        t = targets.get(r.sid)
        if f is None or t is None or "text" not in f:
            continue
        order = production_order(f, r.sigma, r.quality)
        top = f.iloc[order[:K]]
        if not top.truth.any():
            continue
        page = load_db_page(con, t["sha"], t["page"])
        edit = E.hide_name(page, t) if t["kind"] == "name" else E.draw_email(page, t)
        if edit is None:
            continue
        _, words, x0f, x1f, _, _ = edit
        mask = truth_tokens(t["truth"])
        ctx = context_text(words, [b for b in page.bars], (t["line_id"], x0f, x1f), mask)
        out.append({"sid": r.sid, "kind": r.kind, "slot": r.slot, "quality": r.quality, "context": ctx,
                    "cands": top.text.tolist(), "truth_pos": int(np.flatnonzero(top.truth.to_numpy())[0])})
        if len(out) >= n:
            break
    con.close()
    return out


def evaluate(tag: str = "_re", split: str = "tune", n: int = 60, workers: int = 2, pace: float = 6.0,
             client=None) -> dict:
    from llm.client import LLMClient
    client = client or LLMClient(system=SYSTEM)
    items = e2e_items(tag, split, n)
    lock, last = threading.Lock(), [0.0]

    def call(it):
        with lock:                                   # spread call starts: no hammering the plan
            wait = last[0] + pace - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            last[0] = time.monotonic()
        try:
            res = client.run(build_prompt(it["context"], it["slot"], it["cands"]), SCHEMA)
            return it, parse(res.data, len(it["cands"]))
        except Exception:  # noqa: BLE001
            return it, None

    with ThreadPoolExecutor(workers) as ex:
        done = list(ex.map(call, items))
    ok = [(it, pr) for it, pr in done if pr is not None]
    prod1 = [it["truth_pos"] == 0 for it, _ in ok]
    glm1 = [int(np.argmax(p)) == it["truth_pos"] for it, (p, _) in ok]
    ptruth = [float(p[it["truth_pos"]]) for it, (p, _) in ok]
    # combined: generator order as a prior (rank r -> 1/r), times GLM's p
    comb1 = []
    for it, (p, _) in ok:
        prior = 1.0 / (np.arange(len(p)) + 1.0)
        comb1.append(int(np.argmax(prior * (p + 1e-3))) == it["truth_pos"])
    # rule chosen on the tune half: names -> combined (generator order x GLM), emails -> generator only
    rule1 = [c if it["kind"] == "name" else g for (it, _), c, g in zip(ok, comb1, prod1)]
    out = {"split": split, "n_items": len(items), "n_scored": len(ok),
           "rule_top1": round(float(np.mean(rule1)), 3) if ok else None,
           "generator_top1": round(float(np.mean(prod1)), 3) if ok else None,
           "glm_top1": round(float(np.mean(glm1)), 3) if ok else None,
           "combined_top1": round(float(np.mean(comb1)), 3) if ok else None,
           "glm_p_truth_median": round(float(np.median(ptruth)), 3) if ok else None,
           "glm_top1_when_conf_ge_0.6": None, "stats": client.stats}
    conf = [(int(np.argmax(p)) == it["truth_pos"]) for it, (p, _) in ok if p.max() >= 0.6]
    if conf:
        out["glm_top1_when_conf_ge_0.6"] = {"n": len(conf), "acc": round(float(np.mean(conf)), 3)}
    for kind in ("name", "email"):
        sub = [(a, b, c) for (it, _), a, b, c in zip(ok, prod1, glm1, comb1) if it["kind"] == kind]
        if sub:
            out[kind] = {"n": len(sub), "generator_top1": round(float(np.mean([s[0] for s in sub])), 3),
                         "glm_top1": round(float(np.mean([s[1] for s in sub])), 3),
                         "combined_top1": round(float(np.mean([s[2] for s in sub])), 3)}
    return out


# ------------------------------------------------------------------------------ production (info only)
GLM_DDL = """CREATE TABLE IF NOT EXISTS bar_glmcheck (
    doc_sha256 TEXT, page_no INTEGER, idx INTEGER, prompt_version TEXT, cand_method TEXT,
    cands TEXT, p TEXT, p_none REAL, why TEXT, created REAL,
    PRIMARY KEY (doc_sha256, page_no, idx))"""


def production_items(con: sqlite3.Connection, doc: str | None = None, min_fit: int = 2) -> list[dict]:
    """Cleared bars with at least `min_fit` fitting candidates: context and the top K fitting ones
    in the stored (generator) order. Victim, uncertain and staff bars are never selected."""
    from render.autofit import load_db_page
    bars = {(b["doc_sha256"], b["page_no"], b["idx"]): b for b in G.cleared_bars(con, doc)}
    rows = con.execute("SELECT doc_sha256, page_no, idx, slot, method, candidates FROM bar_candidates "
                       "WHERE status = 'ok' AND n_fit >= ? ORDER BY doc_sha256, page_no, idx", (min_fit,)).fetchall()
    out, page_key, page = [], None, None
    for sha, pno, idx, slot, method, cj in rows:
        b = bars.get((sha, pno, idx))
        if b is None or b["line_id"] is None or slot not in RUN_SLOTS:
            continue
        try:
            cands = [c["text"] for c in json.loads(cj or "[]") if isinstance(c, dict) and c.get("fits")][:K]
        except (ValueError, KeyError):
            continue
        if len(cands) < min_fit:
            continue
        if page_key != (sha, pno):
            page_key, page = (sha, pno), load_db_page(con, sha, pno)
        ctx = context_text(page.words, page.bars, (int(b["line_id"]), float(b["x"]), float(b["x"] + b["w"])))
        out.append({"key": (sha, pno, idx), "slot": slot, "method": method, "context": ctx, "cands": cands})
    return out


def run(doc: str | None = None, limit: int | None = None, workers: int = 2, pace: float = 6.0,
        redo: bool = False, client=None) -> dict:
    """GLM context opinion for cleared bars -> bar_glmcheck. Skips bars already checked with the same
    prompt version and the same candidate list (unless redo)."""
    from llm.client import LLMClient
    from render.autofit import DB
    client = client or LLMClient(system=SYSTEM)
    con = sqlite3.connect(DB, timeout=300, check_same_thread=False)   # writes are serialised by wlock
    con.execute(GLM_DDL)
    con.commit()
    have = {(r[0], r[1], r[2]): (r[3], r[4]) for r in con.execute(
        "SELECT doc_sha256, page_no, idx, prompt_version, cands FROM bar_glmcheck")}
    items = [it for it in production_items(con, doc)
             if redo or have.get(it["key"]) != (PROMPT_VERSION, json.dumps(it["cands"]))]
    if limit:
        items = items[:limit]
    lock, last, wlock = threading.Lock(), [0.0], threading.Lock()
    n_ok = n_fail = 0

    def call(it):
        nonlocal n_ok, n_fail
        with lock:
            wait = last[0] + pace - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            last[0] = time.monotonic()
        try:
            res = client.run(build_prompt(it["context"], it["slot"], it["cands"]), SCHEMA)
            pr = parse(res.data, len(it["cands"]))
            why = str(res.data.get("why", ""))[:300] if isinstance(res.data, dict) else ""
        except Exception:  # noqa: BLE001
            pr, why = None, ""
        with wlock:
            if pr is None:
                n_fail += 1
                return
            p, none = pr
            con.execute("INSERT OR REPLACE INTO bar_glmcheck VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (*it["key"], PROMPT_VERSION, it["method"], json.dumps(it["cands"]),
                         json.dumps([round(float(x), 4) for x in p]), round(float(none), 4), why, time.time()))
            con.commit()
            n_ok += 1

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(call, items))
    con.close()
    return {"selected": len(items), "stored": n_ok, "failed": n_fail, "stats": client.stats}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m candidates.glmcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="measure on the e2e self-test")
    e.add_argument("--tag", default="_re")
    e.add_argument("--split", choices=["tune", "held"], default="tune")
    e.add_argument("--n", type=int, default=60)
    e.add_argument("--workers", type=int, default=2)
    e.add_argument("--pace", type=float, default=6.0, help="min seconds between call starts")
    r = sub.add_parser("run", help="cleared bars -> bar_glmcheck (viewer, information only)")
    r.add_argument("--doc")
    r.add_argument("--limit", type=int)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--pace", type=float, default=6.0)
    r.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "eval":
        print(json.dumps(evaluate(a.tag, a.split, a.n, a.workers, a.pace), indent=1))
    else:
        print(json.dumps(run(a.doc, a.limit, a.workers, a.pace, a.redo), indent=1))


if __name__ == "__main__":
    main()
