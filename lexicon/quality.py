"""Quality checks for the lexicon.

    uv run python -m lexicon.quality sample [--n 100] [--seed 0]   # random persons for hand checking
    uv run python -m lexicon.quality candidates                     # compare with candidates.csv
    uv run python -m lexicon.quality emails [--out DIR] [--vs DIR]   # address hygiene counts (run after each build)

The sample is printed so a human can label each row person / not-person; record
the result in data/lexicon/precision_check.json (see README).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .build import OUT, person_hash
from .hygiene import garble_family, glued_name_token, junk_reason, wrong_owner_garbles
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


def email_report(out: Path = OUT, hubs: int = 5) -> dict:
    """Counts only (no addresses or names): the OCR-garble / ownership bug class.

    * attested emails, owners, weak far-domain garbles (email_ocr_suspect)
    * structurally junk addresses still present (should be 0 after hygiene)
    * for the `hubs` most frequent addresses: size of their OCR garble family among attested
      emails, and how many of those sit on a different person than the hub
    * wrong-owner garbles: near-copies of a >= 20x more frequent address with another owner
    * phantom persons: a name token carries address text ("...gmailcom")
    * persons and persons in the candidate pool (confidence high/medium, no ocr_suspect_of,
      not victim_context)
    * the address_hygiene section of build_stats.json (what the build dropped/merged)"""
    p = pd.read_parquet(out / "persons.parquet")
    v = pd.read_parquet(out / "variants.parquet", columns=["person_key", "variant", "kind", "n_total"])
    em = v[v["kind"] == "email"]
    addrs = em["variant"].str.lower().tolist()
    owners = em["person_key"].tolist()
    ns = em["n_total"].astype(int).tolist()
    locs = [a.split("@")[0] for a in addrs]
    order = sorted(range(len(addrs)), key=lambda i: -ns[i])
    fam, seen = [], set()
    for i in order:  # hubs: most frequent addresses, one per family (skip garbles of an earlier hub)
        if len(fam) >= hubs:
            break
        if i in seen:
            continue
        members = [j for j in garble_family(locs, locs[i]) if j != i]
        seen.update(members)
        fam.append({"hub": len(fam) + 1, "hub_n_total": ns[i], "family": len(members),
                    "family_other_owner": sum(owners[j] != owners[i] for j in members)})
    pool = p["confidence"].isin(["high", "medium"]) & p["ocr_suspect_of"].isna() & ~p["victim_context"].astype(bool)
    phantom = p.apply(lambda r: any(glued_name_token(t) for t in f"{r['first']} {r['last']}".split()), axis=1)
    stats_f = out / "build_stats.json"
    hyg = json.loads(stats_f.read_text()).get("address_hygiene", {}) if stats_f.exists() else {}
    return {
        "attested_emails": len(addrs),
        "email_owners": len(set(owners)),
        "email_ocr_suspect": int((v["kind"] == "email_ocr_suspect").sum()),
        "junk_addresses_remaining": sum(junk_reason(a) is not None for a in addrs),
        "hub_garble_families": fam,
        "wrong_owner_garbles": wrong_owner_garbles(list(zip(addrs, owners, ns))),
        "phantom_persons": int(phantom.sum()),
        "phantom_persons_in_pool": int((phantom & pool).sum()),
        "persons": int(len(p)),
        "persons_in_pool": int(pool.sum()),
        "persons_ocr_suspect": int(p["ocr_suspect_of"].notna().sum()),
        "build_address_hygiene": hyg,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "candidates", "emails"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stratum", default=None)
    ap.add_argument("--out", type=Path, default=OUT, help="lexicon directory (emails)")
    ap.add_argument("--vs", type=Path, default=None, help="second lexicon directory to compare (emails)")
    a = ap.parse_args()
    if a.cmd == "emails":
        r = email_report(a.out)
        if a.vs is not None:
            r = {"new": r, "old": email_report(a.vs)}
        print(json.dumps(r, indent=2, default=int))
        return
    if a.cmd == "sample":
        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print(sample(a.n, a.seed, stratum=a.stratum).to_string())
    else:
        r = compare_candidates()
        (OUT / "candidates_comparison.json").write_text(json.dumps(r, indent=2))
        print(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}, indent=2))


if __name__ == "__main__":
    main()
