"""Quality checks for the lexicon.

    uv run python -m lexicon.quality sample [--n 100] [--seed 0]   # random persons for hand checking
    uv run python -m lexicon.quality candidates                     # compare with candidates.csv

The sample is printed so a human can label each row person / not-person; record
the result in data/lexicon/precision_check.json (see README).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .build import OUT, person_hash
from .names import parse_person_name, variant_key

ROOT = Path(__file__).resolve().parent.parent


def sample(n: int = 100, seed: int = 0, out: Path = OUT, stratum: str | None = None) -> pd.DataFrame:
    p = pd.read_parquet(out / "persons.parquet")
    if stratum:
        p = p[p["sources"].str.contains(stratum)]
    s = p.sample(min(n, len(p)), random_state=seed)
    return s[["person_key", "display_name", "sources", "n_mentions", "confidence", "ocr_suspect_of"]]


def compare_candidates(out: Path = OUT, csv: Path | None = None) -> dict:
    csv = csv or ROOT / "data" / "legacy" / "candidates.csv"
    c = pd.read_csv(csv)
    p = pd.read_parquet(out / "persons.parquet")
    v = pd.read_parquet(out / "variants.parquet")
    ex = pd.read_parquet(out / "excluded_persons.parquet")
    excl_hash = set(ex["person_hash"])
    p = p.assign(corpus_n=p["n_mentions"] - p["n_candidates_csv"])
    in_corpus = dict(zip(p["person_key"], p["corpus_n"] > 0))
    vtext = v.groupby("variant_key")["n_total"].sum()
    res = {"entries": int(len(c)), "full_names": 0, "full_found_in_corpus": 0, "full_only_in_csv": 0,
           "full_excluded_victim_context": 0, "full_unparseable": 0,
           "single_tokens": 0, "single_found_in_corpus": 0, "single_missing": 0}
    missing = []
    for name in c["name"].astype(str):
        for part in [x.strip() for x in name.split("/") if x.strip()]:
            if " " in part or "," in part:
                res["full_names"] += 1
                pn = parse_person_name(part)
                if pn is None or not pn.is_full:
                    res["full_unparseable"] += 1
                    continue
                if person_hash(pn.key) in excl_hash:
                    res["full_excluded_victim_context"] += 1
                elif in_corpus.get(pn.key):
                    res["full_found_in_corpus"] += 1
                else:
                    res["full_only_in_csv"] += 1
                    missing.append(pn.key)
            else:
                res["single_tokens"] += 1
                if vtext.get(variant_key(part), 0) > 0:
                    res["single_found_in_corpus"] += 1
                else:
                    res["single_missing"] += 1
    # corpus persons with strong evidence that candidates.csv lacks
    strong = p[(p["confidence"] == "high") & (p["n_candidates_csv"] == 0)]
    res["high_confidence_persons_not_in_csv"] = int(len(strong))
    res["_missing_keys"] = missing  # kept in the JSON for the project only; not for public reports
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "candidates"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stratum", default=None)
    a = ap.parse_args()
    if a.cmd == "sample":
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(sample(a.n, a.seed, stratum=a.stratum).to_string())
    else:
        r = compare_candidates()
        (OUT / "candidates_comparison.json").write_text(json.dumps(r, indent=2))
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, indent=2))


if __name__ == "__main__":
    main()
