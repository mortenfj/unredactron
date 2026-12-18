"""Rebuild table rows of forensic device-extraction reports from OCR word boxes.

The jmail extracted text of many report pages is a "loose" dump where each table
column comes out as a separate block, so rows cannot be rebuilt from the text.
The original PDFs (fetched with corpus.fetch into corpus/pdfs/) hold the native
page raster plus an OCR text layer with word boxes. Mechanics:

  1. Words of all pages are put on one vertical "flow" axis (page offsets stacked,
     margins removed) so that rows split over a page break stay together.
     Redaction bars are detected on the native raster (filled black rectangles)
     and become pseudo-words '█'; OCR words mostly covered by a bar are dropped.
  2. Section headings 'Case Data: <Section> (a-b of N)' split the flow into
     sections; a heading directly followed by another heading is a table of
     contents/link line and is skipped.
  3. Table sections (Calendar Items, Calls): column headers are read from the
     header line(s) under the heading (or reused from the previous page of the
     same section). Column boundaries are the emptiest x positions (word-box
     coverage over the section) between adjacent header centres.
  4. Rows: the Date column cell is the anchor (one date per row). Its lines are
     grouped into cells starting at each line that begins with a year
     ('2018-07-', '2019-04-10'); runs that are twice the usual cell height are
     split. Report cells are vertically centred in their row, so each line of
     every other column goes to the adjacent row whose content then sits closest
     to that row's centre.
  5. Contacts sections are key/value blocks headed by a 'Contact' title line;
     labels sit left of a value column found per block.

Nothing under a redaction bar is guessed: a bar is only ever the marker '█'.

    uv run python -m context.sources.device_layout build [--limit N]   # cache rows
    uv run python -m context.sources.device_layout show EFTA00510056.pdf
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from corpus.jmail import ROOT

PDF_DIR = ROOT / "corpus" / "pdfs"
CACHE_PATH = ROOT / "data" / "context" / "device_layout_rows.parquet"
CACHE_VERSION = 8
BAR = "█"

HEADING_RE = re.compile(r"Case\s+Data:\s*(Calendar\s+Items|Calls|Contacts|Messages|Notes|Top\s+Contacts|User\s+Accounts)"
                        r"\s*\(?\s*(\d+)\s*-\s*(\d+)\s+of\s+(\d+)", re.I)
DEVICE_RE = re.compile(r"\b(NYC[O0o]\d{5})\.aff4", re.I)
YEAR_START_RE = re.compile(r"^[\[(]?(?:19|20|2)\d{1,2}\s*[-–.]\s*\d")
# Header vocabulary; the second word of known two-word headers joins the first.
HEADER_WORDS = {"date", "duration", "summary", "location", "time", "zone", "calendar", "url", "service",
                "direction", "type", "contacts", "(hh:mm:ss)", "status", "start", "end", "description",
                "organizer", "attendees", "source", "account", "deleted", "notes"}
HEADER_JOIN = {"zone": "time", "url": "calendar", "(hh:mm:ss)": "duration"}


@dataclass
class W:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    page: int
    fy: float = 0.0  # flow y of the box centre

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2


@dataclass
class Line:
    words: list[W]
    fy: float

    @property
    def text(self) -> str:
        return " ".join(w.text for w in sorted(self.words, key=lambda w: w.x0))


@dataclass
class Section:
    kind: str  # 'calendar items' | 'calls' | 'contacts' | ...
    a: int
    b: int
    n: int
    page: int
    lines: list[Line] = field(default_factory=list)
    header: list[Line] = field(default_factory=list)


# ---------------------------------------------------------------------------- pages


def detect_bars(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Filled black rectangles (redaction bars) as (x0, y0, x1, y1) pixel boxes."""
    import cv2

    n, lab, st, _ = cv2.connectedComponentsWithStats((gray < 60).astype(np.uint8))
    out = []
    for i, (x, y, w, h, a) in enumerate(st[1:], 1):
        if w < 10 or h < 8 or a < 150:
            continue
        if a / (w * h) >= 0.85:
            out.append((int(x), int(y), int(x + w), int(y + h)))
            continue
        # touching bars of different widths (a tall bar over two fields beside a
        # wider one): split into horizontal runs of rows with a stable extent
        m = lab[y:y + h, x:x + w] == i
        ext = []
        for r in m:
            xs = np.flatnonzero(r)
            ext.append((xs[0], xs[-1]) if len(xs) else None)
        r0 = 0
        while r0 < h:
            if ext[r0] is None:
                r0 += 1
                continue
            r1 = r0
            while r1 + 1 < h and ext[r1 + 1] is not None and abs(ext[r1 + 1][0] - ext[r0][0]) <= 3 \
                    and abs(ext[r1 + 1][1] - ext[r0][1]) <= 3:
                r1 += 1
            bx0 = min(e[0] for e in ext[r0:r1 + 1]); bx1 = max(e[1] for e in ext[r0:r1 + 1]) + 1
            blk = m[r0:r1 + 1, bx0:bx1]
            if r1 - r0 + 1 >= 8 and bx1 - bx0 >= 10 and blk.mean() >= 0.85:
                out.append((int(x + bx0), int(y + r0), int(x + bx1), int(y + r1 + 1)))
            r0 = r1 + 1
    return out


@dataclass
class PageImg:
    gray: np.ndarray
    top: float  # page y mapped to flow offset
    offset: float

    def to_page(self, fy: float) -> float:
        return fy - self.offset + self.top


def load_words(pdf_path: str | Path, pages: dict[int, PageImg] | None = None) -> list[W]:
    """All OCR words + bar pseudo-words of a PDF on one flow axis. If `pages` is a
    dict it is filled with each page's gray raster and flow mapping."""
    import pymupdf

    from ingest.pdf import load_page

    doc = pymupdf.open(str(pdf_path))
    out: list[W] = []
    offset = 0.0
    try:
        for pn in range(doc.page_count):
            try:
                p = load_page(doc, pn)
            except Exception:  # page without a raster: no OCR layer to use
                continue
            bars = detect_bars(p.gray)
            ws = []
            for w in p.words:
                area = max(1.0, (w.x1 - w.x0) * (w.y1 - w.y0))
                cov = 0.0
                for bx0, by0, bx1, by1 in bars:
                    ix = min(w.x1, bx1) - max(w.x0, bx0)
                    iy = min(w.y1, by1) - max(w.y0, by0)
                    if ix > 0 and iy > 0:
                        cov += ix * iy
                if cov / area < 0.6:
                    ws.append(W(w.text, w.x0, w.y0, w.x1, w.y1, pn))
            for bx0, by0, bx1, by1 in bars:
                ws.append(W(BAR, bx0, by0, bx1, by1, pn))
            if not ws:
                continue
            top = min(w.y0 for w in ws)
            bot = max(w.y1 for w in ws)
            for w in ws:
                w.fy = offset + ((w.y0 + w.y1) / 2 - top)
            if pages is not None:
                pages[pn] = PageImg(p.gray, top, offset)
            out.extend(ws)
            offset += (bot - top) + 2.0
    finally:
        doc.close()
    return out


# ---------------------------------------------------------------------------- glyph reader
# The report pages are clean renderings (one font, one size), so the Date column
# can be read glyph by glyph against templates learned from the same document:
# glyphs of lines whose OCR text is consistent (same glyph count, only date
# characters) label the templates; every line is then re-read from the pixels.
# This recovers day lines and times the OCR layer dropped or merged.

INK = 150
DATE_CHARS = set("0123456789-:()UTC")


def _bands(img: np.ndarray) -> list[tuple[int, int]]:
    prof = (img < INK).sum(axis=1) > 0
    out, start = [], None
    for y, v in enumerate(np.append(prof, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start >= 3:
                out.append((start, y))
            start = None
    return out


def _glyphs(band: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """-> [(x0, x1, tight crop)] left to right; components overlapping in x merge."""
    import cv2

    n, _, st, _ = cv2.connectedComponentsWithStats((band < INK).astype(np.uint8))
    boxes = sorted([list(s[:4]) for s in st[1:] if s[4] >= 2], key=lambda b: b[0])
    merged: list[list[int]] = []
    for x, y, w, h in boxes:
        if merged and x < merged[-1][0] + merged[-1][2]:  # x-overlap
            m = merged[-1]
            x0, y0 = min(m[0], x), min(m[1], y)
            x1, y1 = max(m[0] + m[2], x + w), max(m[1] + m[3], y + h)
            merged[-1] = [x0, y0, x1 - x0, y1 - y0]
        else:
            merged.append([x, y, w, h])
    out = []
    for x, y, w, h in merged:
        out.append((x, x + w, band[y:y + h, x:x + w].astype(np.float32) / 255.0))
    return out


def _is_bar(crop: np.ndarray) -> bool:
    h, w = crop.shape
    return h >= 8 and w >= 10 and (crop < 0.25).mean() >= 0.85


CANVAS = (16, 12)


def _vec(crop: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
    """Ink map of a tight glyph crop placed top-left (shifted by dx, dy) on a fixed canvas."""
    h, w = CANVAS
    v = np.zeros((h + 2, w + 2), np.float32)
    ch, cw = min(crop.shape[0], h), min(crop.shape[1], w)
    v[1 + dy:1 + dy + ch, 1 + dx:1 + dx + cw] = 1.0 - crop[:ch, :cw]
    return v.ravel()


class GlyphReader:
    """Nearest-neighbour glyph classifier over exemplars (with +-1 px shifts)."""

    def __init__(self):
        self.samples: dict[str, dict[bytes, np.ndarray]] = {}
        self.votes: dict[tuple, Counter] = {}
        self.E: np.ndarray | None = None
        self.labels: list[str] = []
        self.cache: dict[tuple, str] = {}

    @property
    def templates(self) -> set[str]:
        return set(self.labels)

    def learn(self, glyphs, text: str) -> None:
        t = text.replace(" ", "")
        if len(t) != len(glyphs) or not set(t) <= DATE_CHARS:
            return
        for (_, _, crop), ch in zip(glyphs, t):
            key = crop.shape[:2] + (crop.tobytes(),)
            self.votes.setdefault(key, Counter())[ch] += 1  # every occurrence votes
            d = self.samples.setdefault(ch, {})
            if len(d) < 40:
                d.setdefault(key, crop)

    def fit(self, min_votes: int = 1) -> None:
        # A glyph bitmap labelled differently by different lines keeps its majority label.
        votes = self.votes
        crops: dict[tuple, np.ndarray] = {}
        for ch, d in self.samples.items():
            for k, c in d.items():
                crops[k] = c
        vecs, labels = [], []
        for k, cnt in votes.items():
            ch, n = cnt.most_common(1)[0]
            if n < min_votes:
                continue
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    vecs.append(_vec(crops[k], dx, dy))
                    labels.append(ch)
        self.E = np.stack(vecs) if vecs else None
        self.En = (self.E ** 2).sum(1) if vecs else None
        self.labels = labels
        self.cache = {}

    def classify(self, crop: np.ndarray) -> str:
        key = crop.shape[:2] + (crop.tobytes(),)
        if key in self.cache:
            return self.cache[key]
        if _is_bar(crop):
            ch = BAR
        elif self.E is None or crop.shape[0] > CANVAS[0] + 1 or crop.shape[1] > CANVAS[1] + 1:
            ch = "?"
        else:
            v = _vec(crop)
            d = self.En - 2 * self.E @ v + (v ** 2).sum()
            order = np.argsort(d)
            best = order[0]
            ch = self.labels[best]
            other = next((d[i] for i in order[1:] if self.labels[i] != ch), None)
            ink = max(1.0, float((v ** 2).sum()))
            if d[best] / ink > 0.35 and (other is None or d[best] > 0.5 * other):
                ch = "?"
        self.cache[key] = ch
        return ch

    def read(self, glyphs) -> str:
        return "".join(self.classify(c) for _, _, c in glyphs)


def read_column(sec_lines: list["Line"], pages: dict[int, PageImg], lo: float, hi: float,
                reader: GlyphReader | None = None) -> list["Line"] | None:
    """Re-read one column of a section from the page rasters. Returns lines (one
    pseudo-word each) on the flow axis, or None when no templates could be learned."""
    if not sec_lines or not pages:
        return None
    f0, f1 = sec_lines[0].fy - 12, sec_lines[-1].fy + 12
    x0, x1 = int(max(0, lo + 1)), int(hi - 1)
    items = []  # (fy, glyphs, [(glyph-word, OCR word candidates)], page)
    pw = {}
    for ln in sec_lines:
        for w in ln.words:
            if lo <= w.cx < hi and w.text != BAR:
                pw.setdefault(w.page, []).append(w)
    for pn, pg in sorted(pages.items()):
        y0 = int(max(0, pg.to_page(f0)))
        y1 = int(min(pg.gray.shape[0], pg.to_page(f1)))
        if y1 - y0 < 5:
            continue
        col = pg.gray[y0:y1, x0:min(x1, pg.gray.shape[1])]
        for b0, b1 in _bands(col):
            gl = _glyphs(col[b0:b1])
            if not gl:
                continue
            fy = (y0 + (b0 + b1) / 2) - pg.top + pg.offset
            yc = y0 + (b0 + b1) / 2
            # glyph words (split at gaps >= 4 px) paired with OCR words covering them
            groups, cur = [], [gl[0]]
            for g in gl[1:]:
                if g[0] - cur[-1][1] >= 6:
                    groups.append(cur)
                    cur = [g]
                else:
                    cur.append(g)
            groups.append(cur)
            pairs = []
            for grp in groups:
                gx0, gx1 = x0 + grp[0][0], x0 + grp[-1][1]
                near = [(abs((w.y0 + w.y1) / 2 - yc), w.text) for w in pw.get(pn, []) if w.y0 - 2 <= yc <= w.y1 + 2
                        and min(w.x1, gx1) - max(w.x0, gx0) > 0.5 * (gx1 - gx0)]
                if near:
                    dmin = min(d for d, _ in near)
                    ok = [t for d, t in near if d <= dmin + 3 and len(t.replace(" ", "")) == len(grp)]
                    pairs.append((grp, ok if len(ok) == 1 else []))
            line_txt = " ".join(w.text for w in sorted(pw.get(pn, []), key=lambda w: w.x0)
                                if abs((w.y0 + w.y1) / 2 - yc) <= 5)
            pairs.append((gl, [line_txt]))
            items.append((fy, gl, pairs, pn))
    if reader is None:
        reader = GlyphReader()
        for _, _, pairs, _ in items:
            for grp, cands in pairs:
                for c in cands:
                    reader.learn(grp, c)
        reader.fit()
    if not {"0", "1", "2"} <= set(reader.templates):
        return None
    out = []
    for fy, gl, _, pn in items:
        txt = reader.read(gl)
        out.append(Line([W(txt, lo, fy, hi, fy, pn, fy)], fy))
    unread = sum(ln.text.count("?") for ln in out) / max(1, sum(len(ln.text) for ln in out))
    # Check the reading against OCR lines that are clean date/time strings of the same length.
    agree = [(txt, ocr.replace(" ", "")) for (_, gl, pairs, _), txt in zip(items, (ln.text for ln in out))
             for g, cands in pairs[-1:] for ocr in cands
             if g is gl and len(ocr.replace(" ", "")) == len(gl) and re.fullmatch(r"[\d\-:() UTC]+", ocr)]
    agree = [a == b for a, b in agree]
    if len(agree) >= 5 and sum(agree) / len(agree) < 0.9:
        return None  # templates disagree with clean OCR: use the OCR text instead
    return out if unread < 0.1 else None  # too many unknown glyphs: use the OCR text instead


def make_lines(words: list[W], tol: float = 8.0) -> list[Line]:
    """Cluster words into lines by flow-y centre."""
    lines: list[Line] = []
    for w in sorted(words, key=lambda w: w.fy):
        if lines and abs(w.fy - lines[-1].fy) <= tol:
            ln = lines[-1]
            ln.words.append(w)
            ln.fy = sum(x.fy for x in ln.words) / len(ln.words)
        else:
            lines.append(Line([w], w.fy))
    for ln in lines:
        ln.words.sort(key=lambda w: w.x0)
    return lines


def device_of(words: list[W]) -> str | None:
    c = Counter()
    for w in words:
        m = DEVICE_RE.search(w.text)
        if m:
            c["NYC" + m.group(1)[3:].upper().replace("O", "0")] += 1
    return c.most_common(1)[0][0] if c else None


def split_sections(lines: list[Line]) -> list[Section]:
    heads = []
    for i, ln in enumerate(lines):
        m = HEADING_RE.search(ln.text)
        if m:
            heads.append((i, m))
    secs = []
    for j, (i, m) in enumerate(heads):
        end = heads[j + 1][0] if j + 1 < len(heads) else len(lines)
        body = lines[i + 1:end]
        for k, ln in enumerate(body):  # the source footnotes ('Notes': '[1] Source Device ...') end the table
            nxt = body[k + 1].text if k + 1 < len(body) else ""
            if ln.text.strip() == "Notes" and (ln.words[0].x0 > 250 or "Source" in nxt):
                body = body[:k]
                break
        if not body:
            continue  # table of contents / link line
        kind = re.sub(r"\s+", " ", m.group(1)).lower()
        secs.append(Section(kind, int(m.group(2)), int(m.group(3)), int(m.group(4)),
                            ln_page(lines[i]), body))
    return secs


def ln_page(ln: Line) -> int:
    return ln.words[0].page


# ---------------------------------------------------------------------------- tables


def _norm_hdr(t: str) -> str:
    """Canonical header word; OCR variants ('Tim', 'Zonee') map by prefix."""
    t = t.lower().strip(".,:;")
    if t in HEADER_WORDS or len(t) < 3:
        return t
    for v in HEADER_WORDS:
        if len(v) >= 4 and (v.startswith(t) or t.startswith(v)):
            return v
    return t


def _is_header_line(ln: Line) -> bool:
    toks = [_norm_hdr(w.text) for w in ln.words if w.text != BAR]
    return bool(toks) and sum(t in HEADER_WORDS for t in toks) >= max(1, 0.6 * len(toks))


def take_header(sec: Section) -> None:
    while sec.lines and _is_header_line(sec.lines[0]) and len(sec.header) < 3:
        sec.header.append(sec.lines.pop(0))


def header_columns(header: list[Line]) -> list[tuple[str, float]]:
    """-> [(name, centre x)] sorted by x."""
    words = sorted((w for ln in header for w in ln.words if _norm_hdr(w.text) in HEADER_WORDS), key=lambda w: w.x0)
    cols: list[list] = []  # [name, [centres]]
    for w in words:
        t = _norm_hdr(w.text)
        if t in HEADER_JOIN:
            continue
        same = [c for c in cols if c[0] == t]
        if same and abs(np.mean(same[-1][1]) - w.cx) < 40:  # wrapped header repeated
            same[-1][1].append(w.cx)
            continue
        cols.append([t, [w.cx]])
    for w in words:  # second words of two-word headers ('Time Zone', 'Duration (HH:MM:SS)')
        t = _norm_hdr(w.text)
        if t not in HEADER_JOIN:
            continue
        host = [c for c in cols if c[0].split()[0] == HEADER_JOIN[t] and abs(np.mean(c[1]) - w.cx) < 90]
        if host:
            h = min(host, key=lambda c: abs(np.mean(c[1]) - w.cx))
            h[0] = HEADER_JOIN[t] + " " + t
            h[1].append(w.cx)
        else:
            cols.append([HEADER_JOIN[t] + " " + t, [w.cx]])
    out = [(n.replace(" (hh:mm:ss)", "").replace("calendar url", "url"), float(np.mean(c))) for n, c in cols]
    return sorted(out, key=lambda c: c[1])


def _coverage(words: list[W], width: int = 820) -> np.ndarray:
    cov = np.zeros(width, dtype=int)
    for w in words:
        cov[max(0, int(w.x0)):max(0, min(width, int(np.ceil(w.x1))))] += 1
    return cov


def _emptiest(cov: np.ndarray, lo: float, hi: float, words: list[W] | None = None,
              predicted: float | None = None) -> float:
    """Boundary between two columns: among the low-coverage runs in (lo, hi), the one
    whose right edge is where the most words start (cells are left-aligned)."""
    lo, hi = int(max(0, lo)), int(min(len(cov) - 1, hi))
    if hi <= lo:
        return (lo + hi) / 2
    seg = cov[lo:hi + 1]
    thr = seg.min() + 0.03 * seg.max()
    runs, start = [], None
    for i, v in enumerate(np.append(seg, thr + 1)):
        if v <= thr and start is None:
            start = i
        elif v > thr and start is not None:
            runs.append((lo + start, lo + i))
            start = None
    if not runs:
        return (lo + hi) / 2
    x0s = np.array([w.x0 for w in words]) if words else np.array([])

    def score(r):
        starts = int(((x0s >= r[1] - 1) & (x0s <= r[1] + 4)).sum()) if len(x0s) else 0
        return (starts, r[1] - r[0])

    top = max(score(r)[0] for r in runs)
    cands = [r for r in runs if score(r)[0] >= 0.3 * top] if top else runs
    if predicted is not None:
        best = min(cands, key=lambda r: abs(r[1] - predicted))
    else:
        best = min(cands, key=lambda r: r[1])
    if top == 0:
        best = max(runs, key=lambda r: r[1] - r[0])
        return (best[0] + best[1]) / 2
    return best[1] - 1.5


def column_bounds(cols: list[tuple[str, float]], words: list[W]) -> list[tuple[str, float, float]]:
    """-> [(name, x_lo, x_hi)] including a leading '#' index column when present.

    Headers are centred over left-aligned cells, so a column starting at s with
    header centre c ends near 2c - s; the boundary to the next column is the
    low-coverage run (followed by many word starts) closest to that end."""
    cov = _coverage(words)
    names = [c[0] for c in cols]
    centres = [c[1] for c in cols]
    out = []
    left = 0.0
    # index column ('[12]', '[1] [2]'): bracketed tokens left of the first header
    idx = [w for w in words if re.match(r"^[\[(]|.*\]$", w.text) and w.cx < centres[0] - 15 and w.x0 < 70]
    if len(idx) >= 3:
        edge = float(np.percentile([w.x1 for w in idx], 90)) + 2
        out.append(("#", 0.0, edge))
        left = edge
    starts = [w.x0 for w in words if left <= w.x0 < centres[0]]
    start = float(np.percentile(starts, 5)) if starts else left
    for i, n in enumerate(names):
        if i + 1 < len(names):
            hi = _emptiest(cov, centres[i], centres[i + 1], words, predicted=2 * centres[i] - start)
        else:
            hi = 1e9
        out.append((n, left, hi))
        left, start = hi, hi + 1.5
    return out


def _cells(lines: list[Line], lo: float, hi: float) -> list[Line]:
    """Sub-lines restricted to one column."""
    out = []
    for ln in lines:
        ws = [w for w in ln.words if lo <= w.cx < hi]
        if ws:
            out.append(Line(ws, sum(w.fy for w in ws) / len(ws)))
    return out


def date_cells(dlines: list[Line], pitch: float) -> list[list[Line]]:
    """Group date-column lines into one cell per row."""
    cells: list[list[Line]] = []
    for ln in dlines:
        t = ln.text.replace(" ", "")
        starts = bool(YEAR_START_RE.match(t))  # a bar line (redacted date) starts a cell only after '(UTC)'
        closed = bool(cells) and bool(re.search(r"UTC|\)$", cells[-1][-1].text))
        if cells and not starts and not closed and ln.fy - cells[-1][-1].fy < 1.7 * pitch:
            cells[-1].append(ln)
        else:
            cells.append([ln])
    if not cells:
        return cells
    k = Counter(len(c) for c in cells).most_common(1)[0][0]
    out = []
    for c in cells:
        if k >= 2 and len(c) >= 2 * k:  # a year line was lost: split into k-line cells
            parts = [c[j:j + k] for j in range(0, len(c), k)]
            if len(parts[-1]) < k:
                parts[-2] = parts[-2] + parts.pop()
            out.extend(parts)
        else:
            out.append(c)
    return out


def _pitch(lines: list[Line]) -> float:
    """Line spacing inside a cell (~18 px), from the OCR word-box height (~21 px)."""
    h = [w.y1 - w.y0 for ln in lines for w in ln.words if w.text != BAR]
    return float(np.clip(0.86 * np.median(h), 12, 30)) if h else 18.0


def table_rows(sec: Section, cols: list[tuple[str, float, float]], pages: dict[int, PageImg] | None = None) -> list[dict]:
    """Rebuild rows of a table section. -> [{col: text, '_fy': centre, '_page': p}]."""
    names = [c[0] for c in cols]
    if "date" not in names:
        return []
    pitch = _pitch(sec.lines)
    _, dlo, dhi = cols[names.index("date")]
    dlines = read_column(sec.lines, pages, dlo, dhi) if pages else None
    if not dlines:
        dlines = _cells(sec.lines, dlo, dhi)
    dcells = date_cells(dlines, pitch)
    anchors = [(c[0].fy, c[-1].fy, " ".join(ln.text for ln in c), c[0].words[0].page) for c in dcells]
    # Rows without a date (undated reminders) are anchored on the index or Duration cell.
    for extra in ("#", "duration"):
        if extra not in names:
            continue
        _, lo, hi = cols[names.index(extra)]
        stacks: list[list[Line]] = []
        for ln in _cells(sec.lines, lo, hi):
            if stacks and ln.fy - stacks[-1][-1].fy <= 1.1 * pitch:
                stacks[-1].append(ln)
            else:
                stacks.append([ln])
        for st in stacks:
            if not any(st[0].fy <= b + 0.6 * pitch and st[-1].fy >= t - 0.6 * pitch for t, b, _, _ in anchors):
                anchors.append((st[0].fy, st[-1].fy, "", st[0].words[0].page))
    if not anchors:
        return []
    anchors.sort(key=lambda a: a[0])
    tops = [a[0] for a in anchors]
    bots = [a[1] for a in anchors]
    centres = [(t + b) / 2 for t, b in zip(tops, bots)]
    rows = [{"date": a[2], "_fy": cen, "_page": a[3]} for a, cen in zip(anchors, centres)]
    n = len(rows)
    for name, lo, hi in cols + [("date_ocr", dlo, dhi)]:  # date_ocr: the OCR layer's date text (fallback)
        if name == "date":
            continue
        clines = _cells(sec.lines, lo, hi)
        assign: list[list[Line]] = [[] for _ in range(n)]
        # A bar taller than two lines covers that column in every row it spans.
        tall = [w for ln in clines for w in ln.words if w.text == BAR and w.y1 - w.y0 > 2 * pitch]
        for w in tall:
            half = (w.y1 - w.y0) / 2
            for i in range(n):
                if abs(centres[i] - w.fy) <= half:
                    assign[i].append(Line([W(BAR, w.x0, w.y0, w.x1, w.y1, w.page, centres[i])], centres[i]))
        if tall:
            clines = [Line([w for w in ln.words if not any(w is t for t in tall)], ln.fy) for ln in clines]
            clines = [ln for ln in clines if ln.words]
        gaps: dict[int, list[Line]] = {}  # gap g = between row g-1 and row g
        for ln in clines:
            hit = [i for i in range(n) if tops[i] - 4 <= ln.fy <= bots[i] + 4]
            if hit:
                assign[hit[0]].append(ln)
            else:
                g = int(np.searchsorted(np.array(tops), ln.fy))
                gaps.setdefault(g, []).append(ln)
        for g, gl in gaps.items():
            gl.sort(key=lambda ln: ln.fy)
            if g == 0:  # above the first row
                gl = [ln for ln in gl if centres[0] - ln.fy < 4 * pitch]
                assign[0] = gl + assign[0]
                continue
            if g >= n:
                gl = [ln for ln in gl if ln.fy - centres[-1] < 4 * pitch]
                assign[-1] = assign[-1] + gl
                continue
            best, bj = None, 0
            for j in range(len(gl) + 1):  # first j lines -> row g-1
                up = assign[g - 1] + gl[:j]
                dn = gl[j:] + assign[g]
                err = 0.0
                for part, cen in ((up, centres[g - 1]), (dn, centres[g])):
                    if part:
                        err += abs((min(x.fy for x in part) + max(x.fy for x in part)) / 2 - cen)
                if best is None or err < best:
                    best, bj = err, j
            assign[g - 1] = assign[g - 1] + gl[:bj]
            assign[g] = gl[bj:] + assign[g]
        for i in range(n):
            ws = [w for ln in assign[i] for w in ln.words]
            rows[i][name] = " ".join(ln.text for ln in make_lines(ws, tol=10.0))
    return rows


# ---------------------------------------------------------------------------- contacts

CONTACT_LABEL_RE = re.compile(r"^(source|device|path|sourcetype|first|last|middle|name|display|nickname|email|phone|"
                              r"number|creation|modification|date|id|company|organization|title|notes|address|"
                              r"skype|user|account|url|birthday|\(\w+\))$", re.I)


def contact_blocks(sec: Section) -> list[dict]:
    """Key/value blocks; each block -> {label: value} (labels lower-cased). Labels and
    values are vertically centred in their row, so every value line goes to the
    nearest label line; wrapped labels ('Phone Number' / '(Home)') are joined."""
    blocks: list[list[Line]] = [[]]
    for ln in sec.lines:
        if re.fullmatch(r"Contact", ln.text.strip()):
            blocks.append([])
        else:
            blocks[-1].append(ln)
    out = []
    for bi, bl in enumerate(blocks):
        if not bl:
            continue
        vx = _value_x(bl)
        if vx is None:
            continue
        labels: list[list] = []  # [text, fy, [value words]]
        values: list[tuple[float, list[W]]] = []
        for ln in bl:
            sub = make_lines(ln.words, tol=7.0)  # tall OCR boxes can merge two visual lines
            for sl in sub:
                lab = [w for w in sl.words if w.x1 <= vx - 1 and w.text != BAR]
                val = [w for w in sl.words if w not in lab]
                if lab:
                    t = " ".join(w.text for w in lab).lower()
                    if (labels and re.fullmatch(r"\(.*\)|number\)?|date|\w+\)", t)
                            and sl.fy - labels[-1][1] < 26):
                        labels[-1][0] += " " + t
                        labels[-1][1] = (labels[-1][1] + sl.fy) / 2
                    else:
                        labels.append([t, sl.fy, []])
                if val:
                    values.append((sl.fy, val))
        if not labels:
            continue
        for fy, val in values:
            for w in [w for w in val if w.text == BAR and w.y1 - w.y0 > 24]:  # one bar over several rows
                half = (w.y1 - w.y0) / 2 + 3
                for lab in labels:
                    if abs(lab[1] - w.fy) <= half:
                        lab[2].append((lab[1], [W(BAR, w.x0, w.y0, w.x1, w.y1, w.page, lab[1])]))
                val = [x for x in val if x is not w]
            if not val:
                continue
            j = min(range(len(labels)), key=lambda k: abs(labels[k][1] - fy))
            labels[j][2].append((fy, val))
        rec: dict[str, str] = {"_page": bl[0].words[0].page, "_fy": bl[0].fy}
        for t, _, vals in labels:
            ws = [w for _, v in vals for w in v]
            txt = " ".join(ln.text for ln in make_lines(ws, tol=7.0)) if ws else ""
            k, n = t, 2
            while k in rec:
                k, n = f"{t} #{n}", n + 1
            rec[k] = txt
        out.append(rec)
    return out


def _lbl(ln: Line) -> str:
    return _norm_hdr(ln.words[0].text)


def _value_x(bl: list[Line]) -> float | None:
    xs = []
    for ln in bl:
        ws = [w for w in ln.words]
        t = [_norm_hdr(w.text) for w in ws]
        if t[:2] == ["source", "device"] and len(ws) > 2:
            xs.append(ws[2].x0)
        elif t[:1] in (["sourcetype"], ["first"], ["last"], ["id"], ["path"]) and len(ws) > 1:
            xs.append(ws[1].x0)
        elif t[:2] in (["creation", "date"], ["modification", "date"]) and len(ws) > 2:
            xs.append(ws[2].x0)
    if not xs:
        return None
    return float(np.median(xs))


# ---------------------------------------------------------------------------- per document


def parse_pdf(pdf_path: str | Path) -> tuple[list[dict], list[dict]]:
    """-> (rows, section_stats). rows have kind 'calendar'|'call'|'contact' plus cell texts."""
    pages: dict[int, PageImg] = {}
    words = load_words(pdf_path, pages)
    if not words:
        return [], []
    lines = make_lines(words)
    device = device_of(words)
    rows, stats = [], []
    last_cols: dict[str, list] = {}
    for si, sec in enumerate(split_sections(lines)):
        key = f"{sec.kind}|{sec.a}-{sec.b}/{sec.n}"
        got = 0
        if sec.kind in ("calendar items", "calls"):
            take_header(sec)
            hdr = header_columns(sec.header) if sec.header else None
            if hdr and "date" in [h[0] for h in hdr]:
                cols = column_bounds(hdr, [w for ln in sec.lines for w in ln.words])
                last_cols[sec.kind] = cols
            else:
                cols = last_cols.get(sec.kind)
            if cols:
                for i, r in enumerate(table_rows(sec, cols, pages)):
                    r.update(kind="calendar" if sec.kind == "calendar items" else "call", section=key,
                             ordinal=i, device=device)
                    rows.append(r)
                    got += 1
        elif sec.kind == "contacts":
            for i, r in enumerate(contact_blocks(sec)):
                r = {"fields": r, "_page": r.pop("_page"), "_fy": r.pop("_fy")}
                r.update(kind="contact", section=key, ordinal=i, device=device)
                rows.append(r)
                got += 1
        stats.append(dict(section=key, kind=sec.kind, declared=sec.b - sec.a + 1, parsed=got, sec_index=si))
    return rows, stats


def pdf_path_for(original_filename: str, release_batch: str | None) -> Path | None:
    cands = [PDF_DIR / (release_batch or "") / original_filename] + sorted(PDF_DIR.glob(f"*/{original_filename}"))
    for c in cands:
        if c.is_file() and c.stat().st_size > 0:
            return c
    return None


def _parse_safe(path):
    try:
        return parse_pdf(path)
    except Exception as e:  # a broken PDF should not stop the build
        print(f"  {path}: {type(e).__name__}: {e}", file=sys.stderr)
        return [], []


def build_cache(docs: list[tuple[str, str, str]], limit: int | None = None, verbose: bool = True,
                workers: int = 6) -> pd.DataFrame:
    """docs: [(doc_id, original_filename, release_batch)]. Caches parsed rows of every
    doc with a local PDF into CACHE_PATH (one row per table row; cells JSON-encoded)."""
    import json

    old = pd.DataFrame()
    if CACHE_PATH.exists():
        old = pd.read_parquet(CACHE_PATH)
        if "cache_version" not in old or (old["cache_version"] != CACHE_VERSION).any():
            old = pd.DataFrame()
    done = set(old["doc_id"]) if len(old) else set()
    recs = []
    todo = [d for d in docs if d[0] not in done]
    if limit:
        todo = todo[:limit]
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(doc_id, pdf_path_for(fn, rb)) for doc_id, fn, rb in todo]
    jobs = [(d, p) for d, p in jobs if p is not None]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (doc_id, (rows, stats)) in enumerate(zip([d for d, _ in jobs], ex.map(_parse_safe, [p for _, p in jobs]))):
            for r in rows:
                recs.append(dict(doc_id=doc_id, kind=r.pop("kind"), section=r.pop("section"), ordinal=r.pop("ordinal"),
                                 device=r.pop("device"), page=int(r.pop("_page")), fy=float(r.pop("_fy")),
                                 cells=json.dumps(r.get("fields", r), ensure_ascii=False), stat=False))
            for s_ in stats:
                recs.append(dict(doc_id=doc_id, kind="_stat", section=s_["section"], ordinal=s_["parsed"],
                                 device=None, page=-1, fy=float(s_["declared"]), cells=s_["kind"], stat=True))
            if not rows and not stats:
                recs.append(dict(doc_id=doc_id, kind="_none", section="", ordinal=0, device=None, page=-1, fy=0.0,
                                 cells="", stat=True))
            if verbose and (k + 1) % 25 == 0:
                print(f"  layout {k + 1}/{len(jobs)}", file=sys.stderr)
    new = pd.DataFrame(recs)
    if len(new):
        new["cache_version"] = CACHE_VERSION
    out = pd.concat([old, new], ignore_index=True) if len(old) else new
    if len(out):
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(CACHE_PATH, index=False, compression="zstd")
    return out


def report_docs(con) -> list[tuple[str, str, str]]:
    from ._texts import connect_texts

    connect_texts(con)
    return con.execute("""SELECT id, original_filename, release_batch FROM source_texts
                          WHERE regexp_matches(extracted_text, '(?i)case data: (calendar items|calls|contacts)')
                          ORDER BY id""").fetchall()


def main(argv: list[str] | None = None) -> int:
    import duckdb

    ap = argparse.ArgumentParser(prog="context.sources.device_layout")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--limit", type=int)
    b.add_argument("--rebuild", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("filename")
    s.add_argument("--kind")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if a.rebuild and CACHE_PATH.exists():
            CACHE_PATH.unlink()
        df = build_cache(report_docs(duckdb.connect()), limit=a.limit)
        print(df[~df["stat"]].groupby("kind").size() if len(df) else "nothing parsed")
    else:
        p = pdf_path_for(a.filename, None)
        rows, stats = parse_pdf(p)
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 60)
        pd.set_option("display.max_rows", 500)
        print(pd.DataFrame(stats))
        df = pd.DataFrame([r for r in rows if not a.kind or r["kind"] == a.kind])
        print(df.drop(columns=[c for c in ("device",) if c in df]).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
