"""Same content under different file names (roadmap 0.3 item 2).

Near-duplicate matching on extracted text (documents-full) with sampled 5-word
shingles and an inverted index. Prototype scope: the locally cached shards
(VOL00008 family + "other": House Oversight, court records, VOL00001-5, VOL00012).
Add more shards with --shards (VOL00009/10/DataSet11 are 86-214 MB each).

Output: data/compare/content_pairs.parquet  (ids, batches, filenames, sizes, jaccard)

Run:  uv run python -m compare.content_match [--shards documents_full_vol8 documents_full_other]
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import pandas as pd

from compare.common import OUT_DIR, get_con, norm_words, shard_src, shingles

K = 5
MOD = 4          # keep shingles whose hash % MOD == 0 (unbiased Jaccard estimate)
MAX_DF = 25      # ignore shingles shared by more docs than this (boilerplate)
MIN_SHARED = 4
MIN_JACCARD = 0.25


def run(shards: list[str]) -> pd.DataFrame:
    con = get_con()
    frames = []
    for view in shards:
        frames.append(
            con.sql(
                f"""SELECT id, release_batch, original_filename, size, page_count, extracted_text
                    FROM read_parquet('{shard_src(view)}') WHERE extracted_text IS NOT NULL"""
            ).df()
        )
    docs = pd.concat(frames, ignore_index=True).drop_duplicates("id").reset_index(drop=True)
    print(f"indexing {len(docs)} documents from {shards}")
    sets: list[set[int]] = []
    index: dict[int, list[int]] = defaultdict(list)
    for i, t in enumerate(docs.extracted_text):
        s = shingles(norm_words(t), k=K, mod=MOD)
        sets.append(s)
        for h in s:
            index[h].append(i)
    docs = docs.drop(columns=["extracted_text"])
    docs["release_batch"] = docs.release_batch.fillna("(none)")
    shared: dict[tuple[int, int], int] = defaultdict(int)
    for posting in index.values():
        if 1 < len(posting) <= MAX_DF:
            for x in range(len(posting)):
                for y in range(x + 1, len(posting)):
                    shared[(posting[x], posting[y])] += 1
    rows = []
    for (a, b), n in shared.items():
        if n < MIN_SHARED:
            continue
        sa, sb = sets[a], sets[b]
        j = n / (len(sa) + len(sb) - n)
        if j < MIN_JACCARD:
            continue
        ra, rb = docs.iloc[a], docs.iloc[b]
        if ra.release_batch > rb.release_batch:
            ra, rb = rb, ra
        rows.append(
            dict(
                id_a=ra.id, id_b=rb.id, batch_a=ra.release_batch, batch_b=rb.release_batch,
                file_a=ra.original_filename, file_b=rb.original_filename,
                size_a=ra["size"], size_b=rb["size"], pages_a=ra["page_count"], pages_b=rb["page_count"],
                shared=n, jaccard=round(j, 4),
                containment=round(n / max(1, min(len(sa), len(sb))), 4),
            )
        )
    pairs = pd.DataFrame(rows)
    pairs["same_filename"] = pairs.file_a.str.upper() == pairs.file_b.str.upper()
    pairs["same_batch"] = pairs.batch_a == pairs.batch_b
    pairs["same_size"] = pairs.size_a.notna() & (pairs.size_a == pairs.size_b)
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", default=["documents_full_vol8", "documents_full_other"])
    args = ap.parse_args()
    pairs = run(args.shards)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(OUT_DIR / "content_pairs.parquet", index=False)
    pd.set_option("display.width", 200)
    cross = pairs[~pairs.same_batch]
    print(f"near-duplicate pairs (jaccard>={MIN_JACCARD}): {len(pairs)}; cross-batch: {len(cross)}")
    print(f"cross-batch with a DIFFERENT filename: {(~cross.same_filename).sum()}")
    print(
        cross.assign(fn=cross.same_filename.map({True: "same_name", False: "diff_name"}))
        .groupby(["batch_a", "batch_b", "fn"]).size().unstack(fill_value=0)
        .sort_values("diff_name", ascending=False).head(20).to_string()
    )
    # Renumbering check: for mutual-best cross-batch EFTA matches, EFTA(b) - EFTA(a).
    c = cross.sort_values("jaccard", ascending=False)
    best = c.drop_duplicates(["id_a", "batch_b"]).merge(
        c.drop_duplicates(["id_b", "batch_a"])[["id_a", "id_b"]], on=["id_a", "id_b"])
    best = best[best.file_a.str.match(r"(?i)EFTA\d{8}") & best.file_b.str.match(r"(?i)EFTA\d{8}")
                & (best.jaccard >= 0.5)].copy()
    best["efta_offset"] = best.file_b.str[4:12].astype(int) - best.file_a.str[4:12].astype(int)
    print("\nEFTA number offset between batches for mutual-best matches (jaccard>=0.5), top offsets:")
    for (ba, bb), g in best.groupby(["batch_a", "batch_b"]):
        if len(g) >= 20:
            print(f"  {ba} -> {bb}: n={len(g)} same_number={int((g.efta_offset == 0).sum())} "
                  f"top={g.efta_offset.value_counts().head(5).to_dict()}")
    within = pairs[pairs.same_batch & ~pairs.same_filename]
    print(f"within-batch duplicates under different names: {len(within)}")


if __name__ == "__main__":
    main()
