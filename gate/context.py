"""Visible context for each bar, read from data/unredactron.db.

Only visible text is used. Text-layer words that lie under a bar (OCR leaks)
are dropped here, so neither the rules nor the LLM ever see hidden text.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT / "data" / "unredactron.db"
HIDDEN_OVERLAP = 0.25  # word-area fraction under a bar -> treat word as hidden


def connect(path: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=60)
    con.execute("PRAGMA busy_timeout = 60000")
    con.row_factory = sqlite3.Row
    return con


@dataclass
class BarCtx:
    doc_sha256: str
    page_no: int
    idx: int
    x: int
    y: int
    w: int
    h: int
    line_id: int | None
    tag: str = ""                 # e.g. "R3" (per-document id used in prompts)
    line_text: str = ""           # bar's own line, bar shown as [REDACTED ...]
    before: str = ""              # visible words left of the bar on its line
    after: str = ""               # visible words right of the bar on its line
    prev_lines: list[str] = field(default_factory=list)
    next_lines: list[str] = field(default_factory=list)
    field_role: str | None = None  # from/to/cc/bcc/subject/sent/date/... header field

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.doc_sha256, self.page_no, self.idx)

    @property
    def is_block(self) -> bool:
        return self.h >= 26  # taller than one text line at 96 DPI


@dataclass
class DocCtx:
    sha256: str
    filename: str
    description: str = ""
    n_pages: int = 0
    pages: dict[int, list[str]] = field(default_factory=dict)  # marked page text lines
    bars: list[BarCtx] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join("\n".join(v) for _, v in sorted(self.pages.items()))


def bar_marker(b: BarCtx) -> str:
    if b.is_block:
        return f"[{b.tag} REDACTED block {b.w}x{b.h}px]"
    return f"[{b.tag} REDACTED len≈{b.w}px]"


def _overlap_frac(w, b) -> float:
    ix = min(w["x1"], b["x"] + b["w"]) - max(w["x0"], b["x"])
    iy = min(w["y1"], b["y"] + b["h"]) - max(w["y0"], b["y"])
    if ix <= 0 or iy <= 0:
        return 0.0
    area = max((w["x1"] - w["x0"]) * (w["y1"] - w["y0"]), 1e-6)
    return ix * iy / area


_FIELDS = ("from", "to", "cc", "bcc", "subject", "sent", "date", "attachments",
           "importance", "reply-to")


def _field_role(tokens: list[tuple[str, str]]) -> str | None:
    """tokens: [(kind, text)] in reading order; header role of the line, if any."""
    words = [t for k, t in tokens if k == "w"]
    if not words:
        return None
    first = words[0].strip("*•:").lower()
    if first in _FIELDS and (words[0].rstrip("*•").endswith(":") or words[0].endswith("•")
                             or (len(words) > 1 and words[1] in (":", "•"))
                             or tokens[0][0] == "w"):
        return first
    return None


def load_doc(con: sqlite3.Connection, sha: str, description: str = "",
             context_lines: int = 4) -> DocCtx:
    d = con.execute("SELECT filename, n_pages FROM documents WHERE sha256=?", (sha,)).fetchone()
    doc = DocCtx(sha, d["filename"], description or "", d["n_pages"] or 0)
    n = 0
    for (pno,) in con.execute("SELECT page_no FROM pages WHERE doc_sha256=? ORDER BY page_no", (sha,)):
        bars = [dict(r) for r in con.execute(
            "SELECT idx,x,y,w,h,line_id FROM bars WHERE doc_sha256=? AND page_no=? ORDER BY idx",
            (sha, pno))]
        words = [dict(r) for r in con.execute(
            "SELECT idx,text,x0,y0,x1,y1,line_id FROM words WHERE doc_sha256=? AND page_no=?",
            (sha, pno))]
        lines = {r["line_id"]: dict(r) for r in con.execute(
            "SELECT line_id,x0,y0,x1,y1 FROM lines WHERE doc_sha256=? AND page_no=?", (sha, pno))}
        visible = [w for w in words
                   if not any(_overlap_frac(w, b) >= HIDDEN_OVERLAP for b in bars)]
        # rows: line_id -> [(x, kind, payload)], standalone bars become own rows
        rows: dict[object, dict] = {}
        for lid, ln in lines.items():
            rows[("l", lid)] = {"y": ln["y0"], "items": []}
        for w in visible:
            k = ("l", w["line_id"]) if w["line_id"] in lines else ("w", w["idx"])
            rows.setdefault(k, {"y": w["y0"], "items": []})["items"].append((w["x0"], "w", w["text"]))
        bctx = {}
        for b in bars:
            n += 1
            bc = BarCtx(sha, pno, b["idx"], b["x"], b["y"], b["w"], b["h"], b["line_id"], tag=f"R{n}")
            bctx[b["idx"]] = bc
            k = ("l", b["line_id"]) if b["line_id"] in lines else ("b", b["idx"])
            rows.setdefault(k, {"y": b["y"], "items": []})["items"].append((b["x"], "b", bc))
        ordered = sorted((r for r in rows.values() if r["items"]), key=lambda r: r["y"])
        texts: list[str] = []
        for r in ordered:
            r["items"].sort(key=lambda t: t[0])
            texts.append(" ".join(bar_marker(p) if k == "b" else p for _, k, p in r["items"]))
        for i, r in enumerate(ordered):
            toks = [(k, p) for _, k, p in r["items"]]
            role = _field_role(toks)
            for j, (k, p) in enumerate(toks):
                if k != "b":
                    continue
                p.line_text = texts[i]
                p.before = " ".join(t for kk, t in toks[:j] if kk == "w")
                p.after = " ".join(t for kk, t in toks[j + 1:] if kk == "w")
                p.prev_lines = texts[max(0, i - context_lines):i]
                p.next_lines = texts[i + 1:i + 1 + context_lines]
                p.field_role = role
        doc.pages[pno] = texts
        doc.bars.extend(bctx[i] for i in sorted(bctx))
    return doc


def jmail_descriptions(filenames: list[str]) -> dict[str, str]:
    """original_filename -> AI-written description (a search aid only). Empty on failure."""
    try:
        from corpus.jmail import connect as jconnect
        c = jconnect()
        rows = c.execute(
            "SELECT original_filename, any_value(document_description) FROM documents "
            "WHERE original_filename IN (SELECT unnest(?)) GROUP BY 1", [filenames]).fetchall()
        return {r[0]: r[1] or "" for r in rows}
    except Exception:  # noqa: BLE001 - metadata is optional
        return {}
