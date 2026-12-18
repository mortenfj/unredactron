"""Purpose gate CLI (ROADMAP Phase 2.5).

    uv run python -m gate [--doc EFTA00012345 ...] [--limit N] [--no-llm] [--dry-run]

Classifies every ingested bar and writes `bar_purpose` in data/unredactron.db
(idempotent: rows are replaced, except manual overrides with source='manual').
GLM calls go through llm.client (z.ai via headless Claude Code, cached).
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter

from .classify import PROMPT_VERSION, classify_docs, propagate, reasons_json
from .context import DEFAULT_DB, connect, jmail_descriptions, load_doc
from .evaluate import DEFAULT_LABELS
from .rules import RULE_VERSION, VICTIM_LIKELY

SCHEMA = """
CREATE TABLE IF NOT EXISTS bar_purpose (
    doc_sha256 TEXT NOT NULL REFERENCES documents(sha256) ON DELETE CASCADE,
    page_no INTEGER NOT NULL,
    idx INTEGER NOT NULL,
    purpose TEXT NOT NULL,       -- victim_likely | non_victim_likely | uncertain | staff_privacy
    reasons TEXT,                -- JSON {"reasons": [...], "llm": {...}}
    source TEXT,                 -- 'gate' | 'manual'
    rule_version TEXT,
    prompt_version TEXT,
    model TEXT,                  -- e.g. glm-5.4, or NULL for rules only
    bar_x INTEGER, bar_y INTEGER, bar_w INTEGER, bar_h INTEGER,  -- to detect re-ingest drift
    updated_at REAL,
    PRIMARY KEY (doc_sha256, page_no, idx)
);
"""


def ensure_schema(con) -> None:
    con.executescript(SCHEMA)


def stored_victims(con, exclude: set[str]) -> list[tuple]:
    rows = con.execute(
        "SELECT b.doc_sha256, b.w, b.h, b.left_word_text, b.right_word_text FROM bar_purpose p "
        "JOIN bars b USING (doc_sha256, page_no, idx) WHERE p.purpose=?", (VICTIM_LIKELY,)).fetchall()
    from .classify import _norm_word
    return [(r[0], r[1], r[2], _norm_word(r[3]), _norm_word(r[4])) for r in rows if r[0] not in exclude]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gate", description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--doc", action="append", default=[],
                    help="document filename stem or sha256 prefix (repeatable)")
    ap.add_argument("--limit", type=int, help="at most N documents")
    ap.add_argument("--no-llm", action="store_true", help="rules only")
    ap.add_argument("--workers", type=int, default=3, help="parallel GLM calls (max 3)")
    ap.add_argument("--dry-run", action="store_true", help="classify but do not write")
    ap.add_argument("--effort", choices=["low", "medium", "high"],
                    help="claude --effort for GLM calls (default: CLI default)")
    ap.add_argument("--labelled", metavar="CSV", nargs="?", const=str(DEFAULT_LABELS),
                    help="only the documents in the hand-label file (default data/gate_eval/labels.csv)")
    a = ap.parse_args(argv)

    con = connect(a.db)
    ensure_schema(con)
    docs = con.execute("SELECT DISTINCT d.sha256, d.filename FROM documents d "
                       "JOIN bars b ON b.doc_sha256=d.sha256 ORDER BY d.filename").fetchall()
    if a.labelled:
        import csv
        a.doc += sorted({r["doc_sha256"] for r in csv.DictReader(open(a.labelled))})
    if a.doc:
        want = [w.lower().removesuffix(".pdf") for w in a.doc]
        docs = [d for d in docs if any(d[1].lower().removesuffix(".pdf") == w or d[0].startswith(w)
                                       for w in want)]
    if a.limit:
        docs = docs[:a.limit]
    if not docs:
        print("no documents with bars matched", file=sys.stderr)
        return 1
    desc = jmail_descriptions([d[1] for d in docs])
    ctxs = [load_doc(con, sha, desc.get(fn, "")) for sha, fn in docs]
    nbars = sum(len(c.bars) for c in ctxs)

    client = None
    if not a.no_llm:
        from llm.client import ClaudeCodeZaiBackend, LLMClient
        client = LLMClient(ClaudeCodeZaiBackend(effort=a.effort))
    t0 = time.time()

    def progress(n, total):
        if n % 10 == 0 or n == total:
            s = client.stats
            print(f"  llm {n}/{total} (cached {s['cached']}, live {s['live']}, errors {s['errors']})",
                  file=sys.stderr, flush=True)

    print(f"gate: {len(ctxs)} documents, {nbars} bars, llm={'off' if client is None else client.model}",
          file=sys.stderr)
    decisions = classify_docs(ctxs, client, workers=a.workers, progress=progress)
    n_prop = propagate(decisions, stored_victims(con, {c.sha256 for c in ctxs}))

    counts = Counter(d.purpose for d in decisions)
    if not a.dry_run:
        now = time.time()
        model = client.model if client is not None else None
        if model and a.effort:
            model = f"{model}@{a.effort}"
        manual = {tuple(r) for r in con.execute(
            "SELECT doc_sha256, page_no, idx FROM bar_purpose WHERE source='manual'")}
        rows = [(d.bar.doc_sha256, d.bar.page_no, d.bar.idx, d.purpose, reasons_json(d), "gate",
                 RULE_VERSION, PROMPT_VERSION if model else None, model,
                 d.bar.x, d.bar.y, d.bar.w, d.bar.h, now)
                for d in decisions if d.bar.key not in manual]
        with con:
            con.executemany("INSERT OR REPLACE INTO bar_purpose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        print(f"wrote {len(rows)} rows (skipped {len(decisions) - len(rows)} manual)", file=sys.stderr)
    print(f"purpose counts: {dict(counts.most_common())}; propagated->uncertain: {n_prop}; "
          f"{time.time() - t0:.0f}s")
    if client is not None:
        print(f"llm calls: {client.stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
