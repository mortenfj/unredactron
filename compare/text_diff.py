"""Text-level release comparison (roadmap 0.3 item 1 and 2, text side).

For pairs of copies of the same content (same file name in two release batches, or
same text under different names) align the extracted texts word by word and find
spans where one copy shows words and the other shows a redaction marker.

Extraction noise. The jmail extracted_text is a per-copy OCR / vision-model
transcription, so two extractions of one identical PDF already differ, and
sometimes one run writes "[Redacted]" where the other reads the words. We therefore
use pairs whose two copies have the *same byte size* (almost surely the same PDF) as a
negative control: every candidate found there is extraction noise, and the
candidate rate per confidence label in the control estimates the false-positive
rate of that label.

Victim protection. Every candidate gets a purpose label (compare/purpose.py). The
recovered text and context are stored only for non_victim_likely and staff_privacy;
for victim_likely and uncertain only location, length, shape and purpose are kept.

Output: data/compare/text_recoveries.parquet

Run:  uv run python -m compare.text_diff
"""

from __future__ import annotations

import difflib
import multiprocessing as mp
import os
import re
from dataclasses import dataclass

import pandas as pd

from compare.common import META_WORDS, MARKER_RE, OUT_DIR, classify_span, get_con, load_texts, shard_for
from compare.purpose import GATE_VERSION, STORABLE, VICTIM_LIKELY, classify, excluded_pair, forced_victim

TOKEN_RE = re.compile(rf"(?P<m>{MARKER_RE.pattern})|(?P<w>\S+)", re.IGNORECASE | re.VERBOSE)
_STRIP = re.compile(r"^[\W_]+|[\W_]+$")
R = "\u27eaR\u27eb"
MAX_TOKENS = 8000  # longer texts are truncated (alignment is quadratic)
HARD_MARKERS = {"empty", "block", "bracket", "foia"}


def marker_kind(s: str) -> str:
    s = s.lower()
    if s == "<empty>":
        return "empty"
    if s.startswith("(b)"):
        return "foia"
    if re.fullmatch(r"[\u2588\u25a0\u25ac\u2580\u2584\u258c\u2590]+", s):
        return "block"
    if s.startswith("x"):
        return "xxxx"
    if "[" in s or "(" in s:
        return "bracket"
    return "word"


@dataclass
class Tok:
    surf: str
    norm: str
    start: int
    end: int
    kind: str | None = None  # marker kind, None for words


def tokenize(text: str) -> list[Tok]:
    out: list[Tok] = []
    for m in TOKEN_RE.finditer(text or ""):
        if m.group("m"):
            k = marker_kind(m.group(0))
            if out and out[-1].norm == R:  # merge adjacent markers into one gap
                out[-1].end = m.end()
                continue
            out.append(Tok(m.group(0), R, m.start(), m.end(), k))
        else:
            w = m.group(0)
            n = _STRIP.sub("", w.lower()) or w
            # "[Redacted]" split oddly, e.g. "Redacted]" glued: treat as marker
            if n in {"redacted", "redaction"} and ("[" in w or "]" in w or "(" in w):
                if out and out[-1].norm == R:
                    out[-1].end = m.end()
                    continue
                out.append(Tok(w, R, m.start(), m.end(), "bracket"))
                continue
            out.append(Tok(w, n, m.start(), m.end()))
        if len(out) >= MAX_TOKENS:
            break
    return out


def n_markers(toks: list[Tok]) -> int:
    return sum(t.norm == R for t in toks)


def candidates(ta: str, tb: str, stats: dict | None = None):
    """Yield dicts for spans where one side is only marker(s) and the other has words.

    Each yielded dict says which side is redacted ('a' or 'b')."""
    A, B = tokenize(ta), tokenize(tb)
    na, nb = [t.norm for t in A], [t.norm for t in B]
    sm = difflib.SequenceMatcher(None, na, nb, autojunk=False)
    ops = sm.get_opcodes()
    stats = {} if stats is None else stats
    stats.setdefault("gap_only", 0)
    for k, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            continue
        before = ops[k - 1][2] - ops[k - 1][1] if k > 0 and ops[k - 1][0] == "equal" else 0
        after = ops[k + 1][2] - ops[k + 1][1] if k + 1 < len(ops) and ops[k + 1][0] == "equal" else 0
        sa, sb = na[i1:i2], nb[j1:j2]
        a_only_r = bool(sa) and all(x == R for x in sa)
        b_only_r = bool(sb) and all(x == R for x in sb)
        a_words = bool(sa) and R not in sa
        b_words = bool(sb) and R not in sb
        if a_only_r and b_words:
            red, red_toks, red_i, rev_toks, rev_text, rev_i = "a", A, (i1, i2), B, tb, (j1, j2)
        elif b_only_r and a_words:
            red, red_toks, red_i, rev_toks, rev_text, rev_i = "b", B, (j1, j2), A, ta, (i1, i2)
        else:
            if (not sa and sb and R not in sb) or (not sb and sa and R not in sa):
                stats["gap_only"] += 1
            continue
        s0, s1 = rev_toks[rev_i[0]].start, rev_toks[rev_i[1] - 1].end
        span = rev_text[s0:s1]
        mk = {red_toks[x].kind for x in range(*red_i)}
        yield dict(
            redacted_side=red,
            red_char_start=red_toks[red_i[0]].start,
            red_char_end=red_toks[red_i[1] - 1].end,
            red_token_index=red_i[0],
            marker_kinds=",".join(sorted(k for k in mk if k)),
            span=span,
            span_tokens=rev_i[1] - rev_i[0],
            anchors_before=before,
            anchors_after=after,
            before=" ".join(t.surf for t in rev_toks[max(0, rev_i[0] - 12) : rev_i[0]]),
            after=" ".join(t.surf for t in rev_toks[rev_i[1] : rev_i[1] + 12]),
            meta=any(_STRIP.sub("", w.lower()) in META_WORDS | {"unknown", "none", "null", "n/a"}
                     for w in span.split()),
            span_alnum=sum(ch.isalnum() for ch in span),
            span_has_marker_chars=bool(re.search(r"[\u2588\u25a0\u25ac\u2580\u2584\u258c\u2590]", span)),
            visible_elsewhere_in_redacted_copy=False,
            markers_red=n_markers(red_toks),
            markers_rev=n_markers(rev_toks),
        )


def confidence(c: dict, pair: dict) -> tuple[str, str]:
    """Label and the rule that produced it. Calibrated against same-size control pairs."""
    if pair["same_size"]:
        return "noise", "control:same_size_copies"
    if c["meta"]:
        return "noise", "span_contains_redaction_meta_word"
    if c.get("span_alnum", 1) < 2:
        return "noise", "span_has_<2_letters_or_digits"
    if c.get("span_has_marker_chars"):
        return "noise", "span_contains_bar_characters"
    if c["span_tokens"] > 12:
        return "noise", "span_longer_than_12_tokens"
    if c["visible_elsewhere_in_redacted_copy"]:
        return "low", "span_visible_elsewhere_in_redacted_copy"
    hard = bool(set(c["marker_kinds"].split(",")) & HARD_MARKERS)
    fewer = c["markers_rev"] <= 0.5 * c["markers_red"]
    if (c["anchors_before"] >= 3 and c["anchors_after"] >= 3 and c["span_tokens"] <= 6
            and pair["jaccard"] >= 0.3 and hard and fewer):
        return "high", "anchors>=3+3,len<=6,jac>=0.3,hard_marker,unredacted_copy_has<=half_markers"
    if c["anchors_before"] >= 2 and c["anchors_after"] >= 2 and c["span_tokens"] <= 10:
        return "medium", "anchors>=2+2,len<=10"
    return "low", "weak_alignment"


def compare_pair(pair: dict, texts: dict, descr: dict, stats: dict | None = None) -> list[dict]:
    if excluded_pair(pair["batch_a"], pair["batch_b"]):  # hard rule, see compare/purpose.py
        return []
    ta, tb = texts.get(pair["id_a"]), texts.get(pair["id_b"])
    if not isinstance(ta, str) or not isinstance(tb, str):
        return []
    out = []
    for c in candidates(ta, tb, stats):
        red_text = ta if c["redacted_side"] == "a" else tb
        span = c.pop("span")
        before, after = c.pop("before"), c.pop("after")
        # Does the redacted copy show the same words elsewhere? (then the bar hides nothing new)
        c["visible_elsewhere_in_redacted_copy"] = len(span) >= 4 and span.lower() in red_text.lower()
        conf, rule = confidence(c, pair)
        purpose, prule = classify(
            span, before, after,
            doc_text=ta + "\n" + tb,
            doc_description=f"{descr.get(pair['id_a']) or ''} {descr.get(pair['id_b']) or ''}",
        )
        rev_batch = pair["batch_b"] if c["redacted_side"] == "a" else pair["batch_a"]
        red_batch = pair["batch_a"] if c["redacted_side"] == "a" else pair["batch_b"]
        if forced_victim(rev_batch, red_batch):  # Volume 8 hard rule, see purpose.py
            purpose, prule = VICTIM_LIKELY, "hard_rule:withdrawn_vol8_original"
        keep = purpose in STORABLE
        red_id = pair["id_a"] if c["redacted_side"] == "a" else pair["id_b"]
        rev_id = pair["id_b"] if c["redacted_side"] == "a" else pair["id_a"]
        out.append(
            dict(
                pair_source=pair["pair_source"],
                redacted_id=red_id,
                revealing_id=rev_id,
                redacted_batch=pair["batch_a"] if c["redacted_side"] == "a" else pair["batch_b"],
                revealing_batch=pair["batch_b"] if c["redacted_side"] == "a" else pair["batch_a"],
                same_size=pair["same_size"],
                pair_jaccard=pair["jaccard"],
                **c,
                span_chars=len(span),
                shape=classify_span(span),
                confidence=conf,
                confidence_rule=rule,
                purpose=purpose,
                purpose_rule=prule,
                gate_version=GATE_VERSION,
                recovered_text=span if keep else None,
                context_before=before if keep else None,
                context_after=after if keep else None,
            )
        )
    return out


def load_pairs() -> pd.DataFrame:
    frames = []
    mr = OUT_DIR / "multi_release_pairs.parquet"
    if mr.exists():
        p = pd.read_parquet(mr)
        p = p[p.both_text & p.content.isin(["same_content", "related"]) & ~p.same_url]
        frames.append(
            p.assign(pair_source="same_filename", jaccard=p.text_jaccard3)[
                ["id_a", "id_b", "batch_a", "batch_b", "same_size", "jaccard", "pair_source"]
            ]
        )
    cp = OUT_DIR / "content_pairs.parquet"
    if cp.exists():
        p = pd.read_parquet(cp)
        # Many near-duplicates are templates (similar headers, similar photo
        # descriptions). Keep only mutual best matches: for each doc, its best partner
        # in the other batch, and vice versa.
        p = p.sort_values("jaccard", ascending=False)
        best_a = p.drop_duplicates(["id_a", "batch_b"])[["id_a", "id_b"]]
        best_b = p.drop_duplicates(["id_b", "batch_a"])[["id_a", "id_b"]]
        p = p.merge(best_a.merge(best_b), on=["id_a", "id_b"])
        src = p.same_filename.map({True: "same_filename", False: "diff_filename"})
        src = src.where(~p.same_batch, "duplicate_same_batch")
        frames.append(
            p.assign(pair_source=src)[
                ["id_a", "id_b", "batch_a", "batch_b", "same_size", "jaccard", "pair_source"]
            ]
        )
    pairs = pd.concat(frames, ignore_index=True)
    # Hard rule (compare/purpose.py): never compare Volume 8 originals with the replacement.
    excl = pairs.apply(lambda r: excluded_pair(r.batch_a, r.batch_b), axis=1)
    load_pairs.excluded = int(excl.sum())  # type: ignore[attr-defined]
    pairs = pairs[~excl]
    key = pairs[["id_a", "id_b"]].apply(lambda r: tuple(sorted(r)), axis=1)
    return pairs.loc[~key.duplicated()].reset_index(drop=True)


_TEXTS: dict = {}
_DESCR: dict = {}


def _work(pair: dict):
    st: dict = {}
    return compare_pair(pair, _TEXTS, _DESCR, st), st.get("gap_only", 0)


def main() -> None:
    import sys

    pairs = load_pairs()
    if "--report" in sys.argv:  # re-print the summary of the last run
        report(pd.read_parquet(OUT_DIR / "text_recoveries.parquet"), pairs, gaps=-1)
        return
    con = get_con()
    ids = pd.unique(pd.concat([pairs.id_a, pairs.id_b]))
    meta = con.sql("SELECT id, release_batch, document_description FROM documents").df()
    meta = meta[meta.id.isin(ids)]
    by_shard = meta.assign(s=meta.release_batch.map(shard_for)).groupby("s").id.apply(list).to_dict()
    tdf = load_texts(con, by_shard)
    texts = dict(zip(tdf.id, tdf.extracted_text))
    descr = dict(zip(meta.id, meta.document_description))
    print(f"excluded by hard rule (Volume 8 original vs replacement / within Volume 8 family): "
          f"{getattr(load_pairs, 'excluded', 0)} pairs")
    print(f"comparing {len(pairs)} pairs ({pairs.pair_source.value_counts().to_dict()})")
    global _TEXTS, _DESCR
    _TEXTS, _DESCR = texts, descr  # inherited by forked workers
    rows, gaps = [], 0
    with mp.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for k, (r, g) in enumerate(pool.imap_unordered(_work, pairs.to_dict("records"), chunksize=40)):
            rows.extend(r)
            gaps += g
            if k % 5000 == 0:
                print(f"  {k}/{len(pairs)} pairs", flush=True)
    rec = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rec.to_parquet(OUT_DIR / "text_recoveries.parquet", index=False)
    report(rec, pairs, gaps)


def report(rec: pd.DataFrame, pairs: pd.DataFrame, gaps: int) -> None:
    pd.set_option("display.width", 200)
    print(f"candidates: {len(rec)}   (plain missing-word gaps without a marker, not kept: {gaps})")
    ctrl = pairs.same_size.sum()
    test = len(pairs) - ctrl
    print(f"pairs: control(same size)={ctrl} test={test}")
    print("\ncandidates per pair, control vs test, by confidence (test labels; control = would-be label):")
    tmp = rec.copy()
    tmp["would_be"] = [
        confidence(r, {"same_size": False, "jaccard": r["pair_jaccard"]})[0] for r in tmp.to_dict("records")
    ]
    g = tmp.groupby(["same_size", "would_be"]).size().unstack(0, fill_value=0)
    g.columns = ["test" if not c else "control" for c in g.columns]
    if "control" in g:
        g["control_per_pair"] = (g["control"] / max(ctrl, 1)).round(4)
    if "test" in g:
        g["test_per_pair"] = (g["test"] / max(test, 1)).round(4)
    print(g.to_string())
    print("\nby confidence x purpose:")
    print(pd.crosstab(rec.confidence, rec.purpose, margins=True).to_string())
    print("\nby confidence x shape (non-noise):")
    nn = rec[rec.confidence != "noise"]
    print(pd.crosstab(nn["shape"], nn.confidence).to_string())
    print("\nby batch direction (redacted -> revealing), non-noise:")
    print(nn.groupby(["redacted_batch", "revealing_batch", "confidence"]).size().unstack(fill_value=0).to_string())
    print("\nmarker kinds on redacted side (non-noise):", nn.marker_kinds.value_counts().head(8).to_dict())
    print("\npairs by source x same_size:")
    print(pd.crosstab(pairs.pair_source, pairs.same_size).to_string())
    print("\ncandidates by pair source x confidence:")
    print(pd.crosstab(rec.pair_source, rec.confidence).to_string())


if __name__ == "__main__":
    main()
