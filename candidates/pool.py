"""Candidate pools from the corpus person lexicon (data/lexicon, built by lexicon.build).

Persons are kept when confidence is high or medium, they are not flagged as an OCR misreading of
another person, and the lexicon did not exclude them for victim context (excluded persons are not
in persons.parquet at all; victim_context is checked again here).

Pools, one per slot type:
  name          person name forms (full, full_middle, last_first, initial_last, title_last,
                first, last); attested forms and lexicon-generated forms (source tags differ)
  email         attested full addresses, plus generated local parts at each person's own
                attested domains
  email_local   attested local parts, plus generated local parts (first.last, flast, ...)
  email_domain  domains of attested addresses

Every entry carries a source tag, the person_key and a prior count (n_total, how often the form
occurs in the corpus; generated forms get the person's best attested count, downweighted).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEX = ROOT / "data" / "lexicon"
NAME_KINDS = ("full", "full_middle", "last_first", "initial_last", "title_last", "first", "last")
GENERATED_WEIGHT = 0.1


@dataclass
class Pool:
    words: list[str]
    source: np.ndarray      # str per word
    person: np.ndarray      # person_key per word ('' if several)
    prior: np.ndarray       # float, corpus count used as prior weight
    n_docs: np.ndarray = None    # int: corpus documents the exact string occurs in (0 = never seen)
    owners: np.ndarray = None    # str: '|'-joined person_keys of every person the string belongs to

    def __len__(self) -> int:
        return len(self.words)


def _dedupe(df: pd.DataFrame) -> Pool:
    """One row per surface string: keep the best prior; person '' when several persons share it."""
    df = df[df.variant.str.len() > 0]
    g = df.groupby("variant", sort=False)
    best = df.loc[g.prior.idxmax()].set_index("variant")
    nper = g.person_key.nunique()
    best["person_key"] = np.where(nper.reindex(best.index) > 1, "", best.person_key)
    best["owners"] = g.person_key.agg(lambda k: "|".join(sorted({x for x in k if x}))).reindex(best.index)
    best["n_docs"] = (g.n_docs.max() if "n_docs" in df else pd.Series(0, index=best.index)).reindex(best.index)
    best = best.sort_values("prior", ascending=False)
    return Pool(best.index.tolist(), best.source.to_numpy(), best.person_key.to_numpy(),
                best.prior.to_numpy(float), best.n_docs.fillna(0).to_numpy(int), best.owners.fillna("").to_numpy())


@lru_cache(maxsize=None)
def persons(lex: Path = LEX) -> pd.DataFrame:
    p = pd.read_parquet(lex / "persons.parquet",
                        columns=["person_key", "confidence", "ocr_suspect_of", "victim_context", "emails"])
    keep = p.confidence.isin(["high", "medium"]) & p.ocr_suspect_of.isna() & ~p.victim_context.astype(bool)
    return p[keep]


@lru_cache(maxsize=None)
def _variants(lex: Path = LEX) -> pd.DataFrame:
    v = pd.read_parquet(lex / "variants.parquet",
                        columns=["person_key", "variant", "kind", "attested", "generated", "n_total", "n_text_docs"])
    return v[v.person_key.isin(set(persons(lex).person_key))]


def _with_prior(v: pd.DataFrame) -> pd.DataFrame:
    best = v[v.attested].groupby("person_key").n_total.max()
    v = v.assign(prior=np.where(v.attested, v.n_total.astype(float),
                                GENERATED_WEIGHT * v.person_key.map(best).fillna(1.0).astype(float)),
                 source=np.where(v.attested, "lexicon", "lexicon_generated"),
                 n_docs=np.where(v.attested, v.n_text_docs.fillna(0), 0).astype(int))
    return v


REPEAT_RE = re.compile(r"(.{5,}).{0,3}\1")   # "jeeyacationueeyacation": OCR doubled a run


def _lev_le(a: str, b: str, k: int) -> bool:
    """Levenshtein(a, b) <= k (banded, early exit)."""
    if abs(len(a) - len(b)) > k:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        if min(cur) > k:
            return False
        prev = cur
    return prev[-1] <= k


def _doubled_token(name: str) -> bool:
    """'David Mitchell Mitchell' / 'Ann Lee Ann Lee': OCR or header parsing doubled a token or a run of
    tokens (any run of 1-3 tokens immediately repeated)."""
    toks = name.lower().replace(",", " ").split()
    return any(toks[i:i + n] == toks[i + n:i + 2 * n]
               for n in (1, 2, 3) for i in range(len(toks) - 2 * n + 1))


def drop_ocr_noise(att: pd.DataFrame, ratio: float = 20.0, k: int = 2) -> pd.DataFrame:
    """Drop attested addresses that are OCR garbles: a local part with a doubled run, or a near
    copy (edit distance <= k) of an address at the same domain seen >= ratio times more often
    ("jecvacation@" next to "jeevacation@"). Counts are summed over persons, because the lexicon
    attaches one address to every person it co-occurs with."""
    if att.empty:
        return att
    tot = att.groupby(att.variant.str.lower()).n_total.sum()
    loc = tot.index.str.split("@").str[0]
    dom = tot.index.str.split("@").str[-1]
    bad = set(tot.index[[bool(REPEAT_RE.search(l)) for l in loc]])
    by_dom: dict[str, list[tuple[str, float]]] = {}
    for addr, l, d in zip(tot.index, loc, dom):
        by_dom.setdefault(d, []).append((l, float(tot[addr])))
    for addr, l, d in zip(tot.index, loc, dom):
        if addr in bad or len(l) < 6:
            continue
        n = float(tot[addr])
        if any(m >= ratio * n and o != l and _lev_le(l, o, k) for o, m in by_dom[d]):
            bad.add(addr)
    return att[~att.variant.str.lower().isin(bad)]


POOL_CACHE = ROOT / "data" / "candidates" / "pool_cache"


def _pool_inputs(slot: str, lex: Path) -> list[Path]:
    if slot in ("phone", "address"):
        return [ROOT / "data" / "candidates" / ("phones.parquet" if slot == "phone" else "addresses.parquet")]
    return [lex / "persons.parquet", lex / "variants.parquet"]


def _pool_key(slot: str, lex: Path) -> str:
    """Cache key: the input files' size and mtime, plus this module's source (pool rules)."""
    import hashlib
    h = hashlib.sha1(Path(__file__).read_bytes())
    for f in _pool_inputs(slot, lex):
        st = f.stat()
        h.update(f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


@lru_cache(maxsize=None)
def pool(slot: str, lex: Path = LEX) -> Pool:
    """Pool for a slot, cached as parquet under data/candidates/pool_cache/ (rebuilt when the
    lexicon files or this module change)."""
    try:
        path = POOL_CACHE / f"{slot}-{_pool_key(slot, lex)}.parquet"
    except OSError:
        return build_pool(slot, lex)
    if path.exists():
        try:
            d = pd.read_parquet(path)
            return Pool(d.word.tolist(), d.source.to_numpy(object), d.person.to_numpy(object),
                        d.prior.to_numpy(float), d.n_docs.to_numpy(int), d.owners.to_numpy(object))
        except Exception:  # noqa: BLE001  (unreadable cache: rebuild)
            pass
    pl = build_pool(slot, lex)
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pd.DataFrame({"word": pl.words, "source": pl.source, "person": pl.person, "prior": pl.prior,
                  "n_docs": pl.n_docs, "owners": pl.owners}).to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return pl


MID_INITIAL_RE = re.compile(r"(?<= )([A-Z])\.(?= )")


def name_rows(v: pd.DataFrame) -> pd.DataFrame:
    """Name-kind lexicon rows plus generated forms: a middle initial without its period
    ('Harold Q Example' from 'Harold Q. Example'); generated rows are attested=False, n_docs 0."""
    nm = v[v.kind.isin(NAME_KINDS)]
    nm = nm[~nm.variant.map(_doubled_token)]
    fm = nm[(nm.kind == "full_middle") & nm.variant.str.contains(r"(?<= )[A-Z]\.(?= )", regex=True)]
    gen = fm.assign(variant=fm.variant.str.replace(MID_INITIAL_RE, r"\1", regex=True), attested=False)
    if "prior" in gen:
        gen = gen.assign(source="lexicon_generated", prior=gen.prior * GENERATED_WEIGHT, n_docs=0)
    return pd.concat([nm, gen[~gen.variant.isin(set(nm.variant))]], ignore_index=True)


@lru_cache(maxsize=None)
def nodot_forms(lex: Path = LEX) -> frozenset:
    """The generated no-period middle-initial forms (kept out of the e2e self-test's sampling, so its
    fixed sample set does not move when pool rules add forms)."""
    v = _variants(lex)
    r = name_rows(v)
    return frozenset(r.variant[~r.attested & r.kind.eq("full_middle") & ~r.variant.isin(set(v.variant))])


def is_caps_line(text: str, min_letters: int = 4, share: float = 0.9) -> bool:
    """Visible line written in capitals (headers, labels): names there are tried in capitals."""
    letters = [c for c in text or "" if c.isalpha()]
    return len(letters) >= min_letters and sum(c.isupper() for c in letters) >= share * len(letters)


def build_pool(slot: str, lex: Path = LEX) -> Pool:
    v = _with_prior(_variants(lex))
    if slot == "name":
        return _dedupe(name_rows(v))
    if slot == "name_upper":       # the name pool in capitals (lines written in capitals)
        return _dedupe(name_rows(v).assign(variant=lambda d: d.variant.str.upper()))
    if slot == "email_local":
        loc = v[(v.kind == "email_local_generated") | ((v.kind == "email_local") & ~v.variant.map(lambda x: bool(REPEAT_RE.search(x))))]
        att = drop_ocr_noise(v[v.kind == "email"]).assign(variant=lambda d: d.variant.str.split("@").str[0])
        return _dedupe(pd.concat([loc, att]))
    if slot == "email_domain":
        att = v[v.kind == "email"].assign(variant=lambda d: d.variant.str.split("@").str[-1].str.lower())
        return _dedupe(att)
    if slot == "email":
        att = drop_ocr_noise(v[v.kind == "email"])
        dom = att.assign(domain=att.variant.str.split("@").str[-1].str.lower())[["person_key", "domain"]].drop_duplicates()
        # only NAME-derived local parts (first.last, flast, ...) are tried at a person's other
        # domains; an attested local part stays with the address it was seen in
        gen = v[v.kind == "email_local_generated"].merge(dom, on="person_key")
        gen = gen.assign(variant=gen.variant + "@" + gen.domain, source="lexicon_generated",
                         prior=gen.prior * GENERATED_WEIGHT, n_docs=0).drop(columns="domain")
        return _dedupe(pd.concat([att, gen]))
    if slot in ("phone", "address"):
        f = ROOT / "data" / "candidates" / ("phones.parquet" if slot == "phone" else "addresses.parquet")
        c = pd.read_parquet(f)
        df = pd.DataFrame({"variant": c.surface, "person_key": "", "prior": c.n_docs.astype(float),
                           "source": "corpus_" + c.kind, "n_docs": c.n_docs.astype(int)})
        return _dedupe(df)
    raise ValueError(f"no pool for slot {slot!r}")


# ---------------------------------------------------------------------------- context persons
CONTEXT_KINDS = ("full", "full_middle", "last_first", "display_alias")


def norm_tokens(s: str) -> list[str]:
    from lexicon.names import fold
    return re.sub(r"[^a-z0-9]+", " ", fold(s or "").casefold()).split()


@lru_cache(maxsize=None)
def name_index(lex: Path = LEX) -> dict[str, frozenset]:
    """Normalized multi-token attested name form -> person keys (cleared persons only)."""
    v = _variants(lex)
    v = v[v.attested & v.kind.isin(CONTEXT_KINDS)]
    idx: dict[str, set] = {}
    for form, pk in zip(v.variant, v.person_key):
        t = norm_tokens(form)
        if len(t) >= 2:
            idx.setdefault(" ".join(t), set()).add(pk)
    return {k: frozenset(s) for k, s in idx.items()}


def persons_in(text: str, max_n: int = 4) -> set[str]:
    """Person keys whose attested multi-token name form occurs in `text` (visible context)."""
    idx, toks, out = name_index(), norm_tokens(text), set()
    for n in range(2, max_n + 1):
        for i in range(len(toks) - n + 1):
            out |= idx.get(" ".join(toks[i:i + n]), frozenset())
    return out
