"""Count pass over documents-full text.

For a dictionary of variant keys (see names.variant_key) this finds every
occurrence of each key as a sequence of capitalized tokens (or an email
address) in the extracted text of all documents, and records:

  * per (variant, batch): occurrences, documents, upper-case occurrences
  * per (multi-token variant, document): occurrences  -> text_occurrences.parquet
  * victim-context signals per variant:
      - victim_docs: documents that look victim-protective (Jane Doe / Victim-N
        filings, victim interviews/statements, police/incident reports)
      - victim_near: occurrences within NEAR_CHARS of a victim term
        (victim, minor, girl, underage, Jane Doe, ...)

Matching is token based: a run of capitalized tokens (with lowercase name
particles and commas allowed inside) is split into n-grams of 1..5 tokens; an
n-gram counts when its casefolded, accent-folded text equals a variant key.
Unigram counts therefore include occurrences inside longer names.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import pyarrow.parquet as pq

from .names import EMAIL_RE, fold

RUN_RE = re.compile(
    r"[A-Z][\w'\u2019\-]*\.?(?:,?[ ]+(?:(?:de|da|dos|van|von|der|den|del|della|di|du|le|la|bin|ibn|al|el)[ ]+)*"
    r"[A-Z][\w'\u2019\-]*\.?)*"
)
VICTIM_DOC_RE = re.compile(
    r"\bJane Does?\b|\bJane Doe[ #-]*\d+|\bVictim[ #-]?\d+\b|\bMinor Victim|\bvictim (?:interview|statement|impact)"
    r"|\b(?:statement|interview) of (?:the )?victim|\b(?:incident|offense|police) report\b|\bvictim[- ]witness\b"
    r"|\bforensic interview|\bVICTIM\b",
    re.IGNORECASE,
)
VICTIM_TERM_RE = re.compile(
    r"\b(?:victims?|minors?|girls?|underage|under-age|under age|jane doe|massages?|sexual(?:ly)?|abuse[ds]?|"
    r"molest\w*|rape[ds]?|assault\w*|recruit\w*|years? old|teen\w*|high school)\b",
    re.IGNORECASE,
)
NEAR_CHARS = 150
MAX_N = 5

# Set in the parent before forking (shared copy-on-write by workers).
_KEYS: dict[str, int] = {}
_PREFIXES: set[str] = set()
_MULTI: set[int] = set()


def _norm_tok(t: str) -> str:
    return t.casefold()


def _key(toks: list[str]) -> str:
    s = " ".join(toks)
    # trailing punctuation of the last token is not part of the name (keep initials like "J.")
    if s.endswith(","):
        s = s[:-1]
    if s.endswith(".") and not re.search(r"(?:^|\s)\w\.$", s):
        s = s[:-1]
    if s.endswith("'s") or s.endswith("\u2019s"):
        s = s[:-2]
    return s


def scan_text(text: str):
    """Yield (vid, start_offset, is_upper) for every dictionary hit in text."""
    keys, prefixes = _KEYS, _PREFIXES
    for m in RUN_RE.finditer(text):
        run = m.group(0)
        toks = run.split()
        if not toks:
            continue
        ftoks = [fold(t).casefold() for t in toks] if not run.isascii() else [t.casefold() for t in toks]
        base = m.start()
        nt = len(toks)
        for i in range(nt):
            for j in range(i + 1, min(nt, i + MAX_N) + 1):
                k = _key(ftoks[i:j])
                vid = keys.get(k)
                if vid is not None:
                    raw = " ".join(toks[i:j])
                    yield vid, base, raw.isupper() and len(raw) > 2
                if " ".join(ftoks[i:j]).rstrip(",.") not in prefixes:
                    break
    for m in EMAIL_RE.finditer(text):
        vid = keys.get(m.group(0).lower().strip("."))
        if vid is not None:
            yield vid, m.start(), False


def _work(task):
    path, rg = task
    t = pq.ParquetFile(path).read_row_group(rg, columns=["id", "release_batch", "extracted_text"])
    ids = t.column("id").to_pylist()
    batches = t.column("release_batch").to_pylist()
    texts = t.column("extracted_text").to_pylist()
    occ = Counter()          # (vid, batch) -> occurrences
    docs = Counter()         # (vid, batch) -> documents
    upper = Counter()        # vid -> upper-case occurrences
    vnear = Counter()        # vid -> occurrences near a victim term
    vdocs = Counter()        # vid -> victim-context documents containing it
    doc_occ = []             # (vid, doc_id, batch, n) for multi-token variants
    n_victim_docs = 0
    for did, batch, text in zip(ids, batches, texts):
        if not text:
            continue
        batch = batch or "unknown"
        is_vdoc = VICTIM_DOC_RE.search(text) is not None
        n_victim_docs += is_vdoc
        terms = None
        c = Counter()
        for vid, pos, up in scan_text(text):
            c[vid] += 1
            if up:
                upper[vid] += 1
            if vid in _MULTI:
                if terms is None:
                    terms = [m.start() for m in VICTIM_TERM_RE.finditer(text)]
                if terms:
                    k = bisect.bisect_left(terms, pos - NEAR_CHARS)
                    if k < len(terms) and terms[k] <= pos + NEAR_CHARS:
                        vnear[vid] += 1
        for vid, n in c.items():
            occ[(vid, batch)] += n
            docs[(vid, batch)] += 1
            if vid in _MULTI:
                doc_occ.append((vid, did, batch, n))
                if is_vdoc:
                    vdocs[vid] += 1
    return occ, docs, upper, vnear, vdocs, doc_occ, n_victim_docs, len(ids)


def count_variants(keys: dict[str, int], multi: set[int], shards: list[Path], processes: int = 8,
                   verbose: bool = True):
    """Run the count pass. keys: variant_key -> vid; multi: vids whose per-document hits are kept."""
    global _KEYS, _PREFIXES, _MULTI
    _KEYS = keys
    _MULTI = multi
    prefixes = set()
    for k in keys:
        toks = k.split(" ")
        for j in range(1, len(toks)):
            prefixes.add(" ".join(toks[:j]).rstrip(",."))
    _PREFIXES = prefixes
    tasks = [(p.as_posix(), rg) for p in shards for rg in range(pq.ParquetFile(p).metadata.num_row_groups)]
    occ, docs, upper, vnear, vdocs = Counter(), Counter(), Counter(), Counter(), Counter()
    doc_occ: list = []
    nv = nd = 0
    with get_context("fork").Pool(processes) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, tasks, chunksize=1)):
            occ.update(r[0]); docs.update(r[1]); upper.update(r[2]); vnear.update(r[3]); vdocs.update(r[4])
            doc_occ.extend(r[5]); nv += r[6]; nd += r[7]
            if verbose and (i + 1) % 25 == 0:
                print(f"    text scan {i + 1}/{len(tasks)} row groups, {nd:,} docs", flush=True)
    if verbose:
        print(f"    text scan done: {nd:,} docs, {nv:,} victim-context docs", flush=True)
    return {"occ": occ, "docs": docs, "upper": upper, "victim_near": vnear, "victim_docs": vdocs,
            "doc_occ": doc_occ, "n_victim_docs_total": nv, "n_docs_total": nd}
