"""Junk audit of stored candidates (cleared bars only, read-only, counts only).

    python -m candidates.audit [--top 5] [--json]

Flags per fitting candidate (shown in the viewer's top lists):
  garbled           OCR garble: a doubled run in the local part / name ("jeeyacationueeyacation"),
                    a near copy (edit distance <= 2) of an address at the same domain that occurs in
                    >= 20x more documents, or an address with a malformed domain / unknown TLD
  never_seen        generated, occurs in no corpus document (tier width_only says the same)
  domain_mismatch   email whose local part is attested, but only at other domains
  person_ambiguous  the string belongs to more than one lexicon person

Gate figures (ROADMAP Phase 3): garbled entries in any top-N must be 0, and "flagged" email top-1
(garbled, domain_mismatch or person_ambiguous) at most 2%. never_seen is reported separately: it is
not junk by itself, it is what the width_only tier already tells the reader.
Exit code 1 when a gate fails (usable in tests / CI on a real DB).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

from . import pool as P

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "unredactron.db"
GARBLE_RATIO = 20.0
MAX_FLAGGED_EMAIL_TOP1 = 0.02
TLD_RE = re.compile(r"\.([a-z]{2,24})$")
LOCAL_RE = re.compile(r"^[a-z0-9._%+'-]+$")


@lru_cache(maxsize=1)
def _email_index() -> tuple[dict, dict, dict]:
    """(address -> n_docs, domain -> [(local, n_docs)], local -> {domains}) over attested addresses."""
    pl = P.pool("email")
    docs, by_dom, loc_doms = {}, collections.defaultdict(list), collections.defaultdict(set)
    for w, n in zip(pl.words, pl.n_docs if pl.n_docs is not None else [0] * len(pl)):
        if n <= 0 or "@" not in w:
            continue
        a = w.lower()
        loc, _, dom = a.partition("@")
        docs[a] = int(n)
        by_dom[dom].append((loc, int(n)))
        loc_doms[loc].add(dom)
    return docs, dict(by_dom), dict(loc_doms)


@lru_cache(maxsize=1)
def _tlds() -> frozenset:
    try:
        from lexicon.hygiene import TLDS as KNOWN_TLDS  # the lexicon address hygiene whitelist
        return frozenset(KNOWN_TLDS)
    except Exception:  # noqa: BLE001
        return frozenset()


def flags(text: str, slot: str, cand: dict) -> set[str]:
    out: set[str] = set()
    t = (text or "").strip()
    if cand.get("tier") != "corroborated" and not cand.get("n_docs"):
        out.add("never_seen")
    if "|" in str(cand.get("owners") or "") or (cand.get("person") == "" and cand.get("source", "").startswith("lexicon")):
        out.add("person_ambiguous")
    if slot.startswith("email") and "@" in t:
        a = t.lower()
        loc, _, dom = a.partition("@")
        docs, by_dom, loc_doms = _email_index()
        n = docs.get(a, 0)
        m = TLD_RE.search(dom)
        tlds = _tlds()
        if not LOCAL_RE.match(loc) or not m or (tlds and m.group(1) not in tlds):
            out.add("garbled")
        if P.REPEAT_RE.search(loc):
            out.add("garbled")
        # near copies are an OCR-garble sign only for strings seen in the corpus; a generated format
        # guess ("first-last@" next to an attested "first.last@") is a guess, not a garble
        if n > 0 and len(loc) >= 6 and any(o != loc and k >= GARBLE_RATIO * max(n, 1) and P._lev_le(loc, o, 2)
                                 for o, k in by_dom.get(dom, ())):
            out.add("garbled")
        if a not in docs and loc in loc_doms and dom not in loc_doms[loc]:
            out.add("domain_mismatch")
    elif slot == "name":
        # a doubled run inside one token ("JohnsonJohnson"), or doubled tokens / token runs; runs across
        # token boundaries are normal in names ("Fernando Fernandez")
        if any(P.REPEAT_RE.search(w) for w in t.lower().split()) or P._doubled_token(t):
            out.add("garbled")
    return out


def audit(con, top: int = 5) -> dict:
    rows = con.execute(
        "SELECT c.slot, c.candidates FROM bar_candidates c JOIN bar_purpose p USING (doc_sha256, page_no, idx) "
        "WHERE p.purpose = 'non_victim_likely' AND c.status = 'ok'").fetchall()
    c = collections.Counter()
    for slot, cj in rows:
        try:
            cands = [x for x in json.loads(cj or "[]") if isinstance(x, dict) and x.get("fits")]
        except ValueError:
            continue
        if not cands:
            continue
        c["bars"] += 1
        kind = "email" if slot.startswith("email") else slot
        c[f"bars_{kind}"] += 1
        for r, x in enumerate(cands[:top]):
            f = flags(x.get("text", ""), slot, x)
            for k in f:
                c[f"top{top}_{k}"] += 1
            c[f"top{top}_entries"] += 1
            if r == 0:
                for k in f:
                    c[f"top1_{kind}_{k}"] += 1
                if kind == "email" and f & {"garbled", "domain_mismatch", "person_ambiguous"}:
                    c["top1_email_flagged"] += 1
    ne = c["bars_email"]
    res = {**c, "top1_email_flagged_share": round(c["top1_email_flagged"] / ne, 4) if ne else 0.0}
    res["gate_garbled_topN_zero"] = c[f"top{top}_garbled"] == 0
    res["gate_email_top1_flagged_le_2pct"] = res["top1_email_flagged_share"] <= MAX_FLAGGED_EMAIL_TOP1
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args(argv)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True, timeout=120)
    res = audit(con, a.top)
    print(json.dumps(res, indent=1))
    return 0 if res["gate_garbled_topN_zero"] and res["gate_email_top1_flagged_le_2pct"] else 1


if __name__ == "__main__":
    sys.exit(main())
