"""Emails: the same message in two sources (roadmap 0.3 item 3), prototype.

jmail's emails.parquet holds emails parsed from the DOJ volumes (VOL00009-12) and
from independent sources (yahoo_2 = Yahoo/DDoSecrets mailbox, original = House
Oversight estate production, ehud_ddos_dropsite_1). The same message often occurs
in several sources, redacted differently.

Match key: normalised subject (re:/fw: stripped) + sent_at truncated to the minute,
in two different email_drop_ids; confirmed by body similarity. Then align
"From/To/Cc + body" of both sides with the same aligner as text_diff and count
messages where one side is redacted and the other is not.

Needs data/jmail/emails.parquet (320 MB, cached with corpus.jmail.ensure_cached).

Output: data/compare/email_pairs.parquet, data/compare/email_recoveries.parquet
Run:    uv run python -m compare.email_match [--per-combo 3000]
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from compare.common import OUT_DIR, classify_span, get_con, jaccard, norm_words, shingles
from compare.purpose import GATE_VERSION, STORABLE, VICTIM_LIKELY, classify, excluded_pair, forced_victim
from compare.text_diff import candidates, confidence, n_markers, tokenize

from corpus.jmail import ensure_cached

INDEPENDENT = {"yahoo_2", "original", "ehud_ddos_dropsite_1"}


def match_pairs(con, per_combo: int, seed: int = 0) -> pd.DataFrame:
    p = con.sql(
        r"""
        WITH a AS (
            SELECT id, email_drop_id d,
                   lower(trim(regexp_replace(regexp_replace(subject, '^\s*((re|fw|fwd)\s*:\s*)+', '', 'i'),
                                             '\s+', ' ', 'g'))) s,
                   date_trunc('minute', sent_at) t
            FROM emails_slim
            WHERE sent_at BETWEEN TIMESTAMP '1995-01-01' AND TIMESTAMP '2026-01-01'
              AND subject IS NOT NULL AND length(subject) > 3
        )
        SELECT x.id id_a, y.id id_b, x.d drop_a, y.d drop_b
        FROM a x JOIN a y ON x.s = y.s AND x.t = y.t AND x.d < y.d
        """
    ).df()
    p["combo"] = p.drop_a + " <-> " + p.drop_b
    indep = p.drop_a.isin(INDEPENDENT) | p.drop_b.isin(INDEPENDENT)
    sampled = p[~indep].sample(frac=1.0, random_state=seed).groupby("combo").head(per_combo)
    out = pd.concat([p[indep], sampled], ignore_index=True)
    totals = p.combo.value_counts()
    out["combo_total"] = out.combo.map(totals)
    return out


def _people(v) -> str:
    """JSON list of recipients -> plain comma list, dropping placeholders."""
    if not v:
        return ""
    try:
        items = json.loads(v)
        if not isinstance(items, list):
            items = [str(v)]
    except (ValueError, TypeError):
        items = [str(v)]
    return ", ".join(str(x) for x in items if str(x).strip().lower() not in {"", "unknown", "none"})


def email_text(r) -> str:
    return (
        f"From: {_people(r['sender'])}\nTo: {_people(r['to_recipients'])}\n"
        f"Cc: {_people(r['cc_recipients'])}\n\n"
        f"{r['content_markdown'] or ''}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-combo", type=int, default=3000, help="sample size per DOJ<->DOJ combination")
    args = ap.parse_args()
    con = get_con()
    path = ensure_cached("emails", "emails.parquet")
    pairs = match_pairs(con, args.per_combo)
    ids = pd.DataFrame({"id": pd.unique(pd.concat([pairs.id_a, pairs.id_b]))})
    con.register("_ids", ids)
    em = con.sql(
        f"""SELECT e.id, e.sender, e.to_recipients, e.cc_recipients, e.content_markdown
            FROM read_parquet('{path.as_posix()}') e JOIN _ids USING (id)"""
    ).df()
    texts = {r["id"]: email_text(r) for r in em.to_dict("records")}
    print(f"matched message pairs: {len(pairs)} (sampled from {pairs.combo_total.groupby(pairs.combo).first().sum()})")

    prow, rows = [], []
    for pr in pairs.to_dict("records"):
        if excluded_pair(pr["drop_a"], pr["drop_b"]):  # hard rule, see compare/purpose.py
            continue
        ta, tb = texts.get(pr["id_a"]), texts.get(pr["id_b"])
        if ta is None or tb is None:
            continue
        j = jaccard(shingles(norm_words(ta), k=3), shingles(norm_words(tb), k=3))
        ma, mb = n_markers(tokenize(ta)), n_markers(tokenize(tb))
        found = []
        if j >= 0.3:
            for c in candidates(ta, tb):
                span = c.pop("span")
                before, after = c.pop("before"), c.pop("after")
                red_text = ta if c["redacted_side"] == "a" else tb
                c["visible_elsewhere_in_redacted_copy"] = len(span) >= 4 and span.lower() in red_text.lower()
                conf, rule = confidence(c, {"same_size": False, "jaccard": j})
                purpose, prule = classify(span, before, after, doc_text=ta + "\n" + tb)
                if forced_victim(pr["drop_b"] if c["redacted_side"] == "a" else pr["drop_a"]):
                    purpose, prule = VICTIM_LIKELY, "hard_rule:withdrawn_vol8_original"
                keep = purpose in STORABLE
                found.append(conf)
                rows.append(dict(
                    combo=pr["combo"],
                    redacted_id=pr["id_a"] if c["redacted_side"] == "a" else pr["id_b"],
                    revealing_id=pr["id_b"] if c["redacted_side"] == "a" else pr["id_a"],
                    redacted_drop=pr["drop_a"] if c["redacted_side"] == "a" else pr["drop_b"],
                    revealing_drop=pr["drop_b"] if c["redacted_side"] == "a" else pr["drop_a"],
                    pair_jaccard=j, **c, span_chars=len(span), shape=classify_span(span),
                    confidence=conf, confidence_rule=rule, purpose=purpose, purpose_rule=prule,
                    gate_version=GATE_VERSION,
                    recovered_text=span if keep else None,
                    context_before=before if keep else None,
                    context_after=after if keep else None,
                ))
        prow.append(dict(**pr, jaccard=j, markers_a=ma, markers_b=mb,
                         confirmed=j >= 0.3,
                         one_side_only_redacted=(ma > 0) != (mb > 0),
                         n_candidates=len(found),
                         n_good=sum(f in ("high", "medium") for f in found)))
    ep = pd.DataFrame(prow)
    rec = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep.to_parquet(OUT_DIR / "email_pairs.parquet", index=False)
    rec.to_parquet(OUT_DIR / "email_recoveries.parquet", index=False)

    pd.set_option("display.width", 220)
    c = ep[ep.confirmed]
    print(f"confirmed by body similarity (jaccard3>=0.3): {len(c)} of {len(ep)}")
    s = c.groupby("combo").agg(
        all_matches=("combo_total", "first"), checked=("id_a", "size"),
        both_redacted=("markers_a", lambda m: ((m > 0) & (c.loc[m.index, "markers_b"] > 0)).sum()),
        one_side_redacted=("one_side_only_redacted", "sum"),
        with_candidates=("n_candidates", lambda n: (n > 0).sum()),
        with_high_or_medium=("n_good", lambda n: (n > 0).sum()),
    )
    s["pct_one_side"] = (100 * s.one_side_redacted / s.checked).round(1)
    s["pct_recoverable"] = (100 * s.with_high_or_medium / s.checked).round(1)
    print(s.sort_values("checked", ascending=False).to_string())
    if len(rec):
        print("\nemail candidates by confidence x purpose:")
        print(pd.crosstab(rec.confidence, rec.purpose, margins=True).to_string())
        nn = rec[rec.confidence.isin(["high", "medium"])]
        print("\nhigh/medium by shape:", nn["shape"].value_counts().to_dict())
        print("high/medium by direction:",
              nn.groupby(["redacted_drop", "revealing_drop"]).size().sort_values(ascending=False).head(10).to_dict())


if __name__ == "__main__":
    main()
