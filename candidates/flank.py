"""Flank recurrence: the same passage, unredacted, in another corpus document.

For each gate-cleared bar (purpose = non_victim_likely) take up to 4 visible words before and after
it, search every corpus text for both flanks close together in ANOTHER document, and keep the text
between them. A revealed string becomes a candidate only when

- its shape matches the slot (an email slot needs an address, a phone slot a phone number, a name
  slot letters only, an address slot text with a digit or a street word), and
- it fits the bar's measured gap at the fitted font (candidates.generate checks this per bar).

Skipped as sources: Data Set 8 (documents_full_vol8.parquet and any VOL00008 batch; withdrawn because
it exposed victims) and any document matching the gate's strong victim rules.

    python -m candidates.flank            # writes data/candidates/flank_reveals.parquet, prints counts

Output rows: doc_sha256, page_no, idx, text, n_docs (other documents showing it). Text is kept only
for cleared bars and only in the gitignored data folder; the printed report is counts only.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "unredactron.db"
JMAIL = ROOT / "data" / "jmail"
OUT = ROOT / "data" / "candidates" / "flank_reveals.parquet"
EXCLUDED_FILES = ("documents_full_vol8.parquet",)
EXCLUDED_BATCH = "VOL00008"
N_FLANK = 4
MAX_MID = 120

MARK = re.compile(r"redact|\[[^\]]{0,30}\]|█|■|x{4,}|_{3,}|\*{3,}|</?[a-z]+[^>]*>", re.I)
EMAIL = re.compile(r"^<?([\w.+'-]+@[\w-]+(?:\.[\w-]+)+)>?$")
PHONE = re.compile(r"^\+?[\d(][\d()\-. /]{6,}\d$")
NAME = re.compile(r"^[A-Za-z][A-Za-z.'\- ]{1,60}$")
STREET = re.compile(r"\b(street|st|avenue|ave|road|rd|drive|dr|lane|ln|boulevard|blvd|place|pl|way|court|ct|"
                    r"suite|ste|floor|fl|box)\b\.?", re.I)
NOT_NAME = re.compile(r"\b(llp|l\.l\.p|inc|ltd|llc|n\.a|cc|to|from|subject|sent|date|re|fw|fwd)\b\.?", re.I)


def norm(s: str) -> str:
    return " ".join(s.split())


def shape_ok(slot: str, text: str) -> str | None:
    """The revealed text cleaned for the slot, or None when its shape does not match."""
    t = text.strip(" :;,")
    if slot.startswith("email"):
        m = EMAIL.match(t)
        if not m:
            return None
        addr = m.group(1)
        if slot == "email_local":
            return addr.split("@")[0]
        if slot == "email_domain":
            return addr.split("@")[1]
        return addr
    if slot == "phone":
        digits = re.sub(r"\D", "", t)
        return t if PHONE.match(t) and 7 <= len(digits) <= 15 else None
    if slot == "name":
        return t if NAME.match(t) and not NOT_NAME.search(t) and len(t.split()) <= 5 else None
    if slot == "address":
        return t if (re.search(r"\d", t) and (STREET.search(t) or re.search(r"\b\d{5}\b", t))) else None
    return None


def cleared_flanks(con) -> dict[tuple, tuple[str, str, str, str]]:
    """(sha, page, idx) -> (left flank, right flank, own filename, slot) for cleared bars with a slot."""
    rows = con.execute(
        "SELECT b.doc_sha256, b.page_no, b.idx, b.x, b.y, b.w, b.h, d.filename, c.slot "
        "FROM bars b JOIN bar_purpose p USING (doc_sha256, page_no, idx) "
        "JOIN documents d ON d.sha256 = b.doc_sha256 "
        "JOIN bar_candidates c USING (doc_sha256, page_no, idx) "
        "WHERE p.purpose = 'non_victim_likely'").fetchall()
    pages = collections.defaultdict(list)
    for r in rows:
        pages[(r[0], r[1])].append(r)
    out = {}
    for (sha, pg), bl in pages.items():
        ws = con.execute("SELECT text, x0, y0, x1, y1 FROM words WHERE doc_sha256=? AND page_no=?", (sha, pg)).fetchall()
        allbars = con.execute("SELECT x, y, w, h FROM bars WHERE doc_sha256=? AND page_no=?", (sha, pg)).fetchall()

        def inbar(w):
            cx, cy = (w[1] + w[3]) / 2, (w[2] + w[4]) / 2
            return any(x <= cx <= x + bw and y <= cy <= y + bh for x, y, bw, bh in allbars)
        ws = sorted((w for w in ws if w[0] and w[0].strip() and not inbar(w)), key=lambda w: ((w[2] + w[4]) / 2, w[1]))
        lines: list[list] = []
        for w in ws:
            cy = (w[2] + w[4]) / 2
            if lines and abs(lines[-1][0] - cy) < 6:
                lines[-1][1].append(w)
            else:
                lines.append([cy, [w]])
        for ln in lines:
            ln[1].sort(key=lambda w: w[1])
        for (_, _, idx, x, y, bw, bh, fn, slot) in bl:
            if slot.startswith("skip"):
                continue
            cy = y + bh / 2
            before, after = [], []
            for lcy, lw in lines:
                if lcy < cy - 6:
                    before += [w[0] for w in lw]
                elif lcy > cy + 6:
                    after += [w[0] for w in lw]
                else:
                    before += [w[0] for w in lw if w[3] <= x + 3]
                    after += [w[0] for w in lw if w[1] >= x + bw - 3]
            L, R = norm(" ".join(before[-N_FLANK:])).lower(), norm(" ".join(after[:N_FLANK])).lower()
            if len(L) >= 8 and len(R) >= 8 and len(L) + len(R) >= 22:
                out[(sha, pg, idx)] = (L, R, fn, slot)
    return out


def scan(flanks: dict, files: list[str]) -> tuple[dict, collections.Counter]:
    import ahocorasick
    from gate.rules import STRONG_VICTIM, VICTIM_DOC_TYPE

    A = ahocorasick.Automaton()
    keyidx: dict[str, list] = {}
    for k, (L, R, _, _) in flanks.items():
        keyidx.setdefault(L, []).append((k, "L"))
        keyidx.setdefault(R, []).append((k, "R"))
    for s, v in keyidx.items():
        A.add_word(s, (s, v))
    A.make_automaton()
    found: dict = collections.defaultdict(collections.Counter)
    stats = collections.Counter()
    for f in files:
        if Path(f).name in EXCLUDED_FILES:
            stats["skipped_file_vol8"] += 1
            continue
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000,
                                                columns=["original_filename", "release_batch", "extracted_text"]):
            for fn, rb, t in zip(*(b.column(i).to_pylist() for i in range(3))):
                if not t or len(t) < 30:
                    continue
                if EXCLUDED_BATCH in (rb or ""):
                    stats["skipped_doc_vol8"] += 1
                    continue
                keep = norm(t)
                low = keep.lower()
                if len(low) != len(keep):
                    continue
                hits: dict = collections.defaultdict(lambda: {"L": [], "R": []})
                for end, (s, v) in A.iter(low):
                    for k, side in v:
                        hits[k][side].append((end - len(s) + 1, end + 1))
                victim = None
                for k, h in hits.items():
                    if not h["L"] or not h["R"] or fn == flanks[k][2]:
                        continue
                    for _, le in h["L"]:
                        for rs, _ in h["R"]:
                            if not 0 < rs - le <= MAX_MID:
                                continue
                            mid = keep[le:rs].strip()
                            if not mid or MARK.search(mid):
                                continue
                            if victim is None:
                                victim = bool(STRONG_VICTIM.search(t) or VICTIM_DOC_TYPE.search(t))
                            if victim:
                                stats["skipped_victim_doc"] += 1
                                break
                            clean = shape_ok(flanks[k][3], mid)
                            if clean:
                                found[k][clean] += 1
                            else:
                                stats["mid_wrong_shape"] += 1
                        if victim:
                            break
    return found, stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True, timeout=120)
    flanks = cleared_flanks(con)
    files = sorted(glob.glob(str(JMAIL / "documents_full_*.parquet")))
    found, stats = scan(flanks, files)
    rows = [{"doc_sha256": k[0], "page_no": k[1], "idx": k[2], "text": txt, "n_docs": n}
            for k, c in found.items() for txt, n in c.items()]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["doc_sha256", "page_no", "idx", "text", "n_docs"]).to_parquet(a.out, index=False)
    print(json.dumps({"cleared_bars_with_flanks": len(flanks), "bars_with_reveal": len(found),
                      "reveal_strings": len(rows), **stats}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
