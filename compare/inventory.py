"""Inventory of documents released in more than one release_batch (roadmap 0.3 item 1).

Identity key:
  * EFTA-numbered files: the original_filename (EFTA00037366.pdf).
  * everything else (court records named 001.pdf ...): source_url, else path, because
    generic names like 001.pdf collide across unrelated cases.

Outputs
  data/compare/multi_release.parquet        one row per copy
  data/compare/multi_release_pairs.parquet  one row per (copy a, copy b) pair with size
                                            and text-similarity metrics

Run:  uv run python -m compare.inventory
"""

from __future__ import annotations

import itertools

import pandas as pd

from compare.common import OUT_DIR, get_con, jaccard, load_texts, norm_words, shard_for, shingles


def build(con=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = con or get_con()
    copies = con.sql(
        """
        WITH d AS (
            SELECT *,
                   CASE WHEN original_filename ILIKE 'EFTA%' THEN upper(original_filename)
                        ELSE coalesce(source_url, path) END AS doc_key
            FROM documents
        ), m AS (
            SELECT doc_key FROM d GROUP BY doc_key HAVING count(DISTINCT release_batch) > 1
        )
        SELECT d.doc_key, d.id, d.source, d.release_batch, d.original_filename, d.size,
               d.page_count, d.source_url IS NOT NULL AS has_source_url, d.source_url, d.path
        FROM d JOIN m USING (doc_key)
        ORDER BY doc_key, release_batch
        """
    ).df()
    raw_multi = con.sql(
        "SELECT count(*) FROM (SELECT original_filename FROM documents GROUP BY 1 "
        "HAVING count(DISTINCT release_batch) > 1)"
    ).fetchall()[0][0]
    copies.attrs["raw_multi_filenames"] = raw_multi

    # Extracted text availability (and the text itself, for similarity).
    copies["shard"] = copies.release_batch.map(shard_for)
    ids_by_shard = copies.groupby("shard").id.apply(list).to_dict()
    texts = load_texts(con, ids_by_shard)
    texts = texts.dropna(subset=["extracted_text"]).drop_duplicates("id")
    tmap = dict(zip(texts.id, texts.extracted_text))
    copies["has_text"] = copies.id.map(lambda i: bool(tmap.get(i, "").strip()))
    copies["text_len"] = copies.id.map(lambda i: len(tmap.get(i, "") or ""))

    sh = {i: shingles(norm_words(t), k=3) for i, t in tmap.items()}
    rows = []
    for key, g in copies.groupby("doc_key", sort=False):
        recs = g.to_dict("records")
        for a, b in itertools.combinations(recs, 2):
            if a["release_batch"] == b["release_batch"]:
                continue
            if (a["release_batch"] or "") > (b["release_batch"] or ""):
                a, b = b, a
            both = a["has_text"] and b["has_text"]
            sim = jaccard(sh.get(a["id"], set()), sh.get(b["id"], set())) if both else None
            rows.append(
                dict(
                    doc_key=key,
                    original_filename=a["original_filename"],
                    batch_a=a["release_batch"], batch_b=b["release_batch"],
                    id_a=a["id"], id_b=b["id"],
                    size_a=a["size"], size_b=b["size"],
                    pages_a=a["page_count"], pages_b=b["page_count"],
                    url_a=a["has_source_url"], url_b=b["has_source_url"],
                    same_url=bool(a["source_url"]) and a["source_url"] == b["source_url"],
                    text_a=a["has_text"], text_b=b["has_text"], both_text=both,
                    same_size=a["size"] is not None and a["size"] == b["size"],
                    text_jaccard3=sim,
                )
            )
    pairs = pd.DataFrame(rows)

    # Thresholds calibrated on same-size pairs (almost surely the same PDF): their
    # 3-word-shingle Jaccard ranges 0.12-1.0 because the extracted text is a fresh
    # transcription per copy, while different documents sit below 0.05.
    def content(r):
        if not r.both_text:
            return "no_text"
        s = r.text_jaccard3
        return "same_content" if s >= 0.2 else "related" if s >= 0.05 else "different_content"

    pairs["content"] = pairs.apply(content, axis=1)
    return copies.drop(columns=["shard"]), pairs


def summarise(copies: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    pairs = pairs.copy()
    court = ~pairs.original_filename.str.upper().str.startswith("EFTA")
    pairs["pair"] = pairs.batch_a.where(~court, "court:" + pairs.batch_a.str[:12]) + "  <->  " + pairs.batch_b
    pairs.loc[court, "pair"] = "court records (any case) <-> DOJ-COURT etc."
    s = pairs.groupby("pair").agg(
        pairs=("doc_key", "size"),
        same_size=("same_size", "sum"),
        same_url=("same_url", "sum"),
        both_text=("both_text", "sum"),
        same_content=("content", lambda c: (c == "same_content").sum()),
        related=("content", lambda c: (c == "related").sum()),
        different_content=("content", lambda c: (c == "different_content").sum()),
    )
    return s.sort_values("pairs", ascending=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    copies, pairs = build()
    copies.to_parquet(OUT_DIR / "multi_release.parquet", index=False)
    pairs.to_parquet(OUT_DIR / "multi_release_pairs.parquet", index=False)
    pd.set_option("display.width", 200)
    print(f"original_filename values in >1 release_batch (raw): {copies.attrs['raw_multi_filenames']}")
    print(f"documents in >1 batch by identity key: {copies.doc_key.nunique()}  copies: {len(copies)}")
    print("copies per batch (with source_url / with text):")
    print(copies.groupby("release_batch").agg(n=("id", "size"), url=("has_source_url", "sum"),
                                               text=("has_text", "sum")).sort_values("n", ascending=False).head(12))
    print("\npairs by batch combination:")
    print(summarise(copies, pairs).to_string())
    print(f"\nwrote {OUT_DIR / 'multi_release.parquet'} and multi_release_pairs.parquet")


if __name__ == "__main__":
    main()
