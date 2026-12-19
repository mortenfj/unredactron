"""Leave-document-out pool views for self-tests (candidates.e2e).

A pool string that is visible on a test page is in the lexicon partly BECAUSE that page attested it.
To measure coverage honestly, the test document's own attestations are taken out:

* text occurrences of the document (lexicon text_occurrences.parquet) and header/honorific mentions
  attributed to it (mentions.parquet) are subtracted from each pool string's prior and n_docs;
* attested strings with no attestation left are dropped;
* generated strings of a person with no attestation left are dropped, and generated email addresses
  at a domain that the person is no longer attested at are dropped.

Documents are keyed by their EFTA number (the corpus copies of one document share it). The width
tables are not rebuilt: the result is a mask plus adjusted n_docs/prior arrays over the full pool.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import pool as P

DOC_RE = re.compile(r"(?i)efta(\d{8})")


def doc_key(name: str | None) -> str | None:
    m = DOC_RE.search(name or "")
    return f"EFTA{m.group(1)}" if m else None


@dataclass
class View:
    """keep: pool entries still present; n_docs/prior: adjusted arrays (full pool length)."""
    keep: np.ndarray
    n_docs: np.ndarray
    prior: np.ndarray
    n_dropped: int = 0
    n_reduced: int = 0


@lru_cache(maxsize=1)
def _text_occ() -> tuple[pd.DataFrame, dict]:
    t = pd.read_parquet(P.LEX / "text_occurrences.parquet", columns=["variant_key", "doc_id", "n"])
    t["doc"] = t.doc_id.str.extract(DOC_RE.pattern, expand=False)
    t = t.dropna(subset=["doc"])
    t = t.groupby(["doc", "variant_key"], as_index=False).n.max()   # copies of one doc count once
    return t, t.groupby("doc").indices


@lru_cache(maxsize=1)
def _mentions() -> tuple[pd.DataFrame, dict]:
    m = pd.read_parquet(P.LEX / "mentions.parquet", columns=["person_key", "variant_key", "thread_id", "n"])
    m["doc"] = m.thread_id.str.extract(DOC_RE.pattern, expand=False)
    m = m.dropna(subset=["doc"]).groupby(["doc", "person_key", "variant_key"], as_index=False).n.sum()
    return m, m.groupby("doc").indices


@lru_cache(maxsize=1)
def _variants() -> pd.DataFrame:
    """Lexicon variants of cleared persons (as candidates.pool keeps them), with variant_key."""
    v = pd.read_parquet(P.LEX / "variants.parquet",
                        columns=["person_key", "variant", "variant_key", "kind", "attested", "n_total", "n_text_docs"])
    return v[v.person_key.isin(set(P.persons().person_key))].reset_index(drop=True)


@lru_cache(maxsize=None)
def _sources(slot: str) -> pd.DataFrame:
    """Pool string -> lexicon rows it was built from: word, person_key, variant_key (of the attested
    form behind it), n_total, n_text_docs, attested."""
    v = _variants()
    cols = ["person_key", "variant_key", "n_total", "n_text_docs", "attested"]
    if slot == "name":
        d = P.name_rows(v).assign(word=lambda x: x.variant)
    elif slot == "name_upper":
        d = P.name_rows(v).assign(word=lambda x: x.variant.str.upper())
    elif slot == "email":
        d = v[v.kind == "email"].assign(word=lambda x: x.variant)
    elif slot == "email_local":
        a = v[v.kind == "email"].assign(word=lambda x: x.variant.str.split("@").str[0])
        b = v[v.kind.isin(["email_local", "email_local_generated"])].assign(word=lambda x: x.variant)
        d = pd.concat([a, b])
    elif slot == "email_domain":
        d = v[v.kind == "email"].assign(word=lambda x: x.variant.str.split("@").str[-1].str.lower())
    else:
        raise ValueError(slot)
    return d[["word"] + cols].reset_index(drop=True)


@lru_cache(maxsize=None)
def _word_index(slot: str) -> dict:
    return {w: i for i, w in enumerate(P.pool(slot).words)}


def view(slot: str, doc_name: str) -> View:
    """Leave-document-out view of the slot's pool for the document (filename or EFTA key)."""
    pl = P.pool(slot)
    n = len(pl)
    keep = np.ones(n, bool)
    nd = (pl.n_docs if pl.n_docs is not None else np.zeros(n, int)).copy()
    pr = pl.prior.copy()
    key = doc_key(doc_name)
    if key is None:
        return View(keep, nd, pr)
    key = key[4:]
    t, ti = _text_occ()
    m, mi = _mentions()
    tx = t.iloc[ti[key]] if key in ti else t.iloc[:0]
    mx = m.iloc[mi[key]] if key in mi else m.iloc[:0]
    in_text = dict(zip(tx.variant_key, tx.n))
    in_ment = {(p, k): c for p, k, c in zip(mx.person_key, mx.variant_key, mx.n)}
    if not in_text and not in_ment:
        return View(keep, nd, pr)
    v = _variants()
    # attestation left per (person, variant) row, for every person touched by the document
    touched_keys = set(in_text) | {k for _, k in in_ment}
    touched_persons = set(v.person_key[v.variant_key.isin(touched_keys)]) | {p for p, _ in in_ment}
    vp = v[v.person_key.isin(touched_persons) & v.attested]
    left = vp.n_total.to_numpy() - vp.variant_key.map(in_text).fillna(0).to_numpy() - np.array(
        [in_ment.get((p, k), 0) for p, k in zip(vp.person_key, vp.variant_key)])
    vp = vp.assign(left=left)
    alive = set(vp.person_key[vp.left > 0])
    dead_persons = touched_persons - alive
    gone_keys = {(p, k) for p, k, l in zip(vp.person_key, vp.variant_key, vp.left) if l <= 0}
    live_domains = {(p, a.split("@")[-1].lower()) for p, a, l, kd in zip(vp.person_key, vp.variant, vp.left, vp.kind)
                    if kd == "email" and l > 0}

    src = _sources(slot)
    widx = _word_index(slot)
    hit = src[src.variant_key.isin(touched_keys) | src.person_key.isin(dead_persons)]
    n_red = 0
    for word, g in hit.groupby("word", sort=False):
        i = widx.get(word)
        if i is None:
            continue
        rows = list(zip(g.person_key, g.variant_key, g.attested))
        att = [(p, k) for p, k, a in rows if a]
        if att and all((p, k) in gone_keys or p in dead_persons for p, k in att):
            if str(pl.source[i]) == "lexicon":
                keep[i] = False
                continue
        if not att and all(p in dead_persons for p, _, _ in rows):
            keep[i] = False
            continue
        k_text = max((in_text.get(k, 0) for _, k, _ in rows), default=0)
        k_ment = max((in_ment.get((p, k), 0) for p, k, _ in rows), default=0)
        if k_text or k_ment:
            n_red += 1
            if k_text and nd[i] > 0:
                nd[i] -= 1
            pr[i] = max(0.0, pr[i] - k_text - k_ment)
    if slot == "email" and dead_persons | {p for p, _ in gone_keys}:
        # generated addresses at a domain the owner is no longer attested at
        hurt = dead_persons | {p for p, _ in gone_keys}
        gen = np.flatnonzero(pl.source == "lexicon_generated")
        for i in gen:
            own = set(str(pl.owners[i]).split("|")) - {""}
            if not own or not (own & hurt):
                continue
            dom = pl.words[i].split("@")[-1].lower()
            ok_owner = [p for p in own if p not in hurt or (p, dom) in live_domains]
            if not ok_owner:
                keep[i] = False
    return View(keep, nd, pr, int((~keep).sum()), n_red)
