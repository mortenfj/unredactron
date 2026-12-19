"""Phone-number and postal-address pools from visible corpus text (owner decision 2026-12-19).

    uv run python -m candidates.contacts        # -> data/candidates/{phones,addresses}.parquet

Source: jmail documents-full text (data/jmail/documents_full_*.parquet), visible text only.
Excluded, conservatively:
  * the Volume 8 file entirely (DOJ replaced Data Set 8 because it exposed victims);
  * every document whose text matches the purpose gate's victim patterns (gate.rules
    STRONG_VICTIM or VICTIM_DOC_TYPE) anywhere, so contact details from victim-related
    documents never enter a pool.

Output rows: surface (as written), key (digits for phones, casefolded for addresses), kind,
n_docs, n_total. Only used for gate-cleared bars (candidates.generate).
"""
from __future__ import annotations

import collections
import re
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from gate.rules import STRONG_VICTIM, VICTIM_DOC_TYPE

ROOT = Path(__file__).resolve().parents[1]
JMAIL = ROOT / "data" / "jmail"
OUT = ROOT / "data" / "candidates"
EXCLUDED_FILES = ("documents_full_vol8.parquet",)

PHONE_RE = re.compile(r"(?<![\d-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\d-])")
SUFFIX = (r"Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Place|Pl|Court|Ct|Terrace|"
          r"Parkway|Pkwy|Highway|Hwy|Square|Sq|Plaza|Circle|Cir")
STREET_RE = re.compile(
    rf"(?<![\w-])\d{{1,6}}\s+(?:[NSEW]\.?\s+)?(?:[A-Z0-9][A-Za-z0-9.'-]*\s+){{1,4}}(?:{SUFFIX})\b\.?"
    r"(?:,?\s+(?:Suite|Ste\.?|Floor|Fl\.?|Apt\.?|Unit|#)\s*[\w-]+)?")
CITY_RE = re.compile(r"(?<![\w-])[A-Z][A-Za-z.' -]{1,30},\s+[A-Z]{2}\s+\d{5}(?:-\d{4})?(?![\w-])")


def phone_forms(s: str) -> list[tuple[str, str]]:
    """The number as written, plus the forms a bar may hide: without country code, local part."""
    out = [(s, "phone")]
    m = re.match(r"^\+?1[\s.-]?(.*)$", s)
    if m and m.group(1) != s:
        out.append((m.group(1), "phone_no_cc"))
    tail = re.search(r"\d{3}[\s.-]\d{4}$", s)
    if tail:
        out.append((tail.group(0), "phone_local"))
    return out


def scan_text(t: str, phones: collections.Counter, addrs: collections.Counter, seen: set) -> None:
    for m in PHONE_RE.finditer(t):
        for form, kind in phone_forms(m.group(0).strip()):
            phones[(form, kind)] += 1
            seen.add(("p", form, kind))
    for rx, kind in ((STREET_RE, "street"), (CITY_RE, "city_line")):
        for m in rx.finditer(t):
            s = re.sub(r"\s+", " ", m.group(0).strip())
            addrs[(s, kind)] += 1
            seen.add(("a", s, kind))


def build(jmail: Path = JMAIL, out: Path = OUT) -> dict:
    t0 = time.time()
    phones, addrs = collections.Counter(), collections.Counter()
    p_docs, a_docs = collections.Counter(), collections.Counter()
    n_docs = n_skipped = 0
    for f in sorted(jmail.glob("documents_full_*.parquet")):
        if f.name in EXCLUDED_FILES:
            print(f"skip {f.name} (excluded release)", flush=True)
            continue
        for batch in pq.ParquetFile(f).iter_batches(columns=["extracted_text"], batch_size=2000):
            for t in batch.column(0).to_pylist():
                if not t:
                    continue
                n_docs += 1
                if STRONG_VICTIM.search(t) or VICTIM_DOC_TYPE.search(t):
                    n_skipped += 1
                    continue
                seen: set = set()
                scan_text(t, phones, addrs, seen)
                for k, s, kind in seen:
                    (p_docs if k == "p" else a_docs)[(s, kind)] += 1
        print(f"  {f.name}: {n_docs:,} docs, {n_skipped:,} skipped, {len(phones):,} phone forms, "
              f"{len(addrs):,} address lines, {time.time() - t0:.0f}s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    ph = pd.DataFrame([(s, k, re.sub(r"\D", "", s), p_docs[(s, k)], n) for (s, k), n in phones.items()],
                      columns=["surface", "kind", "key", "n_docs", "n_total"])
    ad = pd.DataFrame([(s, k, s.casefold(), a_docs[(s, k)], n) for (s, k), n in addrs.items()],
                      columns=["surface", "kind", "key", "n_docs", "n_total"])
    ph.to_parquet(out / "phones.parquet", index=False)
    ad.to_parquet(out / "addresses.parquet", index=False)
    stats = {"docs": n_docs, "docs_skipped_victim_patterns": n_skipped, "phone_forms": len(ph),
             "address_lines": len(ad), "secs": round(time.time() - t0, 1)}
    print(stats)
    return stats


if __name__ == "__main__":
    build()
    sys.exit(0)
