"""Synthetic email pages with known redactions (roadmap 0.4, synthetic ground truth).

    uv run python -m bench.synth --n 250 [--seed 7] [--out data/bench]

Each page is made the way the sample DOJ pages were made: a 612x792 pt PDF page with Times New
Roman 12 pt text (16 px at 96 dpi) placed glyph by glyph at the Phase 1 layout pens (1/1000 em
advances, HarfBuzz kerning), header labels in a Times-compatible bold, black vector rectangles
drawn over the hidden spans (the text stays underneath, as in the originals, so ink that pokes
out past a bar is real), rasterised by MuPDF at 96 dpi to an 816x1056 gray image. That image is
embedded losslessly in a new 612x810 pt PDF page with an invisible OCR-like text layer for the
visible words (and a Bates-like stamp below the raster), like the released files.

Outputs (all under --out, gitignored):
    pdfs/<doc>.pdf          the synthetic pages
    truth.parquet           one row per bar: geometry, hidden text, kind, bar style, gap truth
    runs.parquet            every text run on every page (text, origin, font, hidden ranges)
    dictionary.parquet      candidate lists per span kind (cast + distractors)
    split.json              held-out docs (about 20%, chosen by hash; never tune on them)

Coordinates are page-image pixels (96 dpi, origin top-left); pens are layout pens (unquantised).
All names, addresses and text are invented (bench/names.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

from bench import names as nm
from bench import widths as W
from render.engine import ENGINES, _mu_font

K = 0.75  # pt per px at 96 dpi
IMG_W, IMG_H = 816, 1056
PAGE_W_PT, RASTER_H_PT, PAGE_H_PT = 612.0, 792.0, 810.0
LEFT, RIGHT = 45.0, 760.0  # body text column (px)
LABEL_RIGHT, VALUE_X = 143.0, 147.0  # header: bold labels right-aligned, values left-aligned
HEADER_BASE0, HEADER_PITCH = 68, 22
LINE_PITCH, PARA_GAP = 18, 36
BOTTOM = 1000  # last usable baseline
ASC, DESC = 14.267, 3.384  # bar extent observed on the samples (font ascender/descender box)
KINDS = ("first", "last", "full", "email", "word", "phrase")
NAME_KINDS = ("first", "last", "full")
DEFAULT_OUT = Path("data/bench")


def is_held_out(doc: str) -> bool:
    """About 20% of docs, fixed by name hash: never used for tuning."""
    return int(hashlib.sha1(doc.encode()).hexdigest(), 16) % 5 == 0


# --------------------------------------------------------------------------- page model
@dataclass
class Run:
    text: str
    x0: float
    base: int
    bold: bool = False
    header: bool = False
    slots: list = field(default_factory=list)  # (start, end, kind)
    hidden: list = field(default_factory=list)  # (start, end, kind)

    @property
    def spec(self):
        return W.BOLD if self.bold else W.REGULAR

    def pens(self) -> list[float]:
        return W.pens(self.text, self.x0, self.spec)


def wrap(text: str, slots: list, x0: float, right: float) -> list[tuple[str, list, int]]:
    """Greedy wrap at spaces that are not inside a slot. Returns (line, slots, offset)."""
    inside = np.zeros(len(text), bool)
    for s, e, _ in slots:
        inside[s:e] = True
    breaks = [i for i, c in enumerate(text) if c == " " and not inside[i]]
    out, start = [], 0
    while start < len(text):
        if x0 + W.width(text[start:]) <= right:
            end = len(text)
        else:
            ok = [b for b in breaks if b > start and x0 + W.width(text[start:b]) <= right]
            end = ok[-1] if ok else next((b for b in breaks if b > start), len(text))
        line = text[start:end]
        ls = [(s - start, e - start, k) for s, e, k in slots if s >= start and e <= end]
        out.append((line, ls, start))
        start = end + 1
    return out


def compose(rng: random.Random, cast: list[nm.Person]) -> list[Run]:
    """Header block + greeting + paragraphs + sign-off (+ optional quoted reply)."""
    runs: list[Run] = []
    base = HEADER_BASE0

    def header(label: str, value: str, slots: list):
        nonlocal base
        lw = W.width(label, W.BOLD)
        runs.append(Run(label, LABEL_RIGHT - lw, base, bold=True, header=True))
        runs.append(Run(value, VALUE_X, base, header=True, slots=slots))
        base += HEADER_PITCH

    def person_value(ps: list[nm.Person], with_email: list[bool]) -> tuple[str, list]:
        text, slots = "", []
        for i, (p, we) in enumerate(zip(ps, with_email)):
            if i:
                text += "; "
            slots.append((len(text), len(text) + len(p.full), "full"))
            text += p.full
            if we:
                text += " <"
                slots.append((len(text), len(text) + len(p.email), "email"))
                text += p.email + ">"
        return text, slots

    sender, *rest = rng.sample(cast, 4)
    header("From:", *person_value([sender], [rng.random() < 0.6]))
    to = rest[:rng.choice([1, 1, 2])]
    header("To:", *person_value(to, [rng.random() < 0.4 for _ in to]))
    if rng.random() < 0.3:
        header("Cc:", *person_value([rest[2]], [rng.random() < 0.5]))
    subj, sslots = nm.fill(rng.choice(nm.SUBJECTS), rng, cast)
    header("Subject:", subj, sslots)
    header("Date:", nm.date_line(rng), [])
    base += PARA_GAP - HEADER_PITCH + 20

    def para(text: str, slots: list):
        nonlocal base
        for line, ls, _ in wrap(text, slots, LEFT, RIGHT):
            if base > BOTTOM:
                return
            runs.append(Run(line, LEFT, base, slots=ls))
            base += LINE_PITCH
        base += PARA_GAP - LINE_PITCH

    g = rng.choice(["Hi {first},", "{first},", "Dear {first},", "Dear Mr. {last},", "Hello {first},"])
    para(*nm.fill(g, rng, [to[0], sender]))
    for _ in range(rng.randint(2, 5)):
        sents = [nm.fill(rng.choice(nm.TEMPLATES), rng, cast) for _ in range(rng.randint(1, 4))]
        text, slots = "", []
        for s, ss in sents:
            if text:
                text += " "
            slots += [(a + len(text), b + len(text), k) for a, b, k in ss]
            text += s
        para(text, slots)
    if base <= BOTTOM - LINE_PITCH:
        para(rng.choice(nm.SIGNOFFS), [])
        base -= PARA_GAP - LINE_PITCH
        sig = rng.choice([sender.first, sender.full])
        para(sig, [(0, len(sig), "first" if sig == sender.first else "full")])
    if base <= BOTTOM - 3 * LINE_PITCH and rng.random() < 0.5:
        q = rng.choice(cast)
        d = nm.date_line(rng)
        lead = f'On {d}, "{q.full}" <{q.email}> wrote:'
        i = lead.index(q.full)
        j = lead.index(q.email)
        para(lead, [(i, i + len(q.full), "full"), (j, j + len(q.email), "email")])
        para(*nm.fill(rng.choice(nm.TEMPLATES), rng, cast))
    return [r for r in runs if r.base <= BOTTOM]


# --------------------------------------------------------------------------- span choice
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]|[A-Za-z]")


def span_options(run: Run, rng: random.Random) -> list[tuple[int, int, str]]:
    if run.bold:
        return []
    opts = []
    for s, e, k in run.slots:
        opts.append((s, e, k))
        if k == "full" and " " in run.text[s:e]:
            sp = run.text.index(" ", s)
            opts.append((s, sp, "first") if rng.random() < 0.5 else (sp + 1, e, "last"))
    inside = np.zeros(len(run.text) + 1, bool)
    for s, e, _ in run.slots:
        inside[max(0, s - 1):e + 1] = True
    words = [(m.start(), m.end()) for m in WORD_RE.finditer(run.text)
             if not inside[m.start():m.end()].any()]
    for i, (s, e) in enumerate(words):
        if e - s >= 3:
            opts.append((s, e, "word"))
        n = rng.randint(2, 4)
        if i + n <= len(words):
            seq = words[i:i + n]
            gaps_ok = all(run.text[a[1]:b[0]] == " " for a, b in zip(seq, seq[1:]))
            if gaps_ok:
                opts.append((seq[0][0], seq[-1][1], "phrase"))
    return opts


KIND_WEIGHT = {"first": 0.2, "last": 0.2, "full": 0.25, "email": 0.12, "word": 0.12, "phrase": 0.11}


# --------------------------------------------------------------------------- bar geometry
def ink_box(text: str, pen: float, base: int, spec) -> tuple[float, float, float, float] | None:
    r = ENGINES["freetype"].render_line(text, spec, (pen, base))
    ys, xs = np.nonzero(r.coverage > 0.02)
    if ys.size == 0:
        return None
    return (r.left + xs.min(), r.top + ys.min(), r.left + xs.max() + 1, r.top + ys.max() + 1)


def bar_style(rng: random.Random) -> dict:
    sym = rng.random() < 0.75
    pad = 0.0 if rng.random() < 0.45 else rng.uniform(0.25, 3.0)
    return {
        "h": rng.choices(["advance", "ink"], [0.7, 0.3])[0],
        "spaces": rng.choices(["none", "left", "right", "both"], [0.7, 0.1, 0.1, 0.1])[0],
        "pad_l": pad,
        "pad_r": pad if sym else (0.0 if rng.random() < 0.4 else rng.uniform(0.25, 3.0)),
        "v": rng.choices(["font", "line", "glyph"], [0.6, 0.2, 0.2])[0],
        "snap": rng.random() < 0.15,
    }


def bar_rect(run: Run, s: int, e: int, st: dict, pens: list[float],
             lim_l: float, lim_r: float) -> tuple[list[float], bool]:
    text, base = run.text, run.base
    ink = ink_box(text[s:e], pens[s], base, run.spec)
    if st["h"] == "ink" and ink:
        x0, x1 = float(ink[0]), float(ink[2])
    else:
        x0, x1 = pens[s], pens[e]
    if st["spaces"] in ("left", "both") and s > 0 and text[s - 1] == " ":
        x0 = min(x0, pens[s - 1])
    if st["spaces"] in ("right", "both") and e < len(text) and text[e] == " ":
        x1 = max(x1, pens[e + 1])
    x0 -= st["pad_l"]
    x1 += st["pad_r"]
    if st["v"] == "font":
        y0, y1 = base - ASC, base + DESC
    elif st["v"] == "line":
        y0, y1 = base - 14.6, base + 3.6
    else:  # tight to the glyphs, but at least cap height so lowercase bars stay detectable
        y0 = min(ink[1], base - 10.6) - 0.5 if ink else base - 11.1
        y1 = max(ink[3], base) + 0.5 if ink else base + 0.5
    if st["snap"]:
        x0, y0, x1, y1 = np.floor(x0), np.floor(y0), np.ceil(x1), np.ceil(y1)
    clamped = x0 < lim_l or x1 > lim_r
    x0, x1 = max(x0, lim_l), min(x1, lim_r)
    return [float(x0), float(y0), float(x1), float(y1)], bool(clamped)


# --------------------------------------------------------------------------- one page
def choose_bars(runs: list[Run], rng: random.Random, n_target: int) -> list[dict]:
    opts = []
    for ri, run in enumerate(runs):
        for s, e, k in span_options(run, rng):
            opts.append((ri, s, e, k))
    rng.shuffle(opts)
    chosen: list[dict] = []
    tries = 0
    while opts and len(chosen) < n_target and tries < 400:
        tries += 1
        # pick a kind first (so the many word/phrase options do not swamp names), then an option,
        # favouring line starts and ends, which are rarer
        kinds = sorted({o[3] for o in opts})
        kind = rng.choices(kinds, [KIND_WEIGHT[k] for k in kinds])[0]
        idx = [i for i, o in enumerate(opts) if o[3] == kind]
        pw = []
        for i in idx:
            ri_, s_, e_, _ = opts[i]
            t = runs[ri_].text
            edge = not t[:s_].strip() or not t[e_:].strip(" .,;:?!")
            pw.append(3.0 if edge else 1.0)
        i = rng.choices(idx, pw)[0]
        ri, s, e, kind = opts.pop(i)
        run = runs[ri]
        mine = [c for c in chosen if c["run"] == ri]
        # keep at least one visible non-space character between two bars on the same run
        if any(not run.text[min(e, c["e"]):max(s, c["s"])].strip() or (s < c["e"] and c["s"] < e)
               for c in mine):
            continue
        st = bar_style(rng)
        pens = run.pens()
        # bars never extend over visible neighbours' advance boxes
        vis = [j for j in range(len(run.text)) if run.text[j] != " " and not (s <= j < e)]
        lj = [j for j in vis if j < s]
        rj = [j for j in vis if j >= e]
        lim_l = pens[lj[-1] + 1] if lj else run.x0 - 6
        if not lj and run.header:  # the bold label is the left neighbour
            lab = runs[ri - 1]
            lim_l = lab.pens()[-1] + 0.5
        lim_r = pens[rj[0]] if rj else IMG_W - 10
        rect, clamped = bar_rect(run, s, e, st, pens, lim_l, lim_r)
        if rect[2] - rect[0] < 4:
            continue
        clash = False
        for c in chosen:
            r2 = c["rect"]
            hgap = max(r2[0] - rect[2], rect[0] - r2[2])
            vgap = max(r2[1] - rect[3], rect[1] - r2[3])
            if hgap < 3 and vgap < 3:
                clash = True
                break
        if clash:
            continue
        chosen.append({"run": ri, "s": s, "e": e, "kind": kind, "style": st, "rect": rect,
                       "clamped": clamped, "lim": (lim_l, lim_r)})
    return chosen


def _font_names(page: pymupdf.Page, fonts: list) -> list[str]:
    """Register fonts on the page through TextWriter and return their resource names."""
    tw = pymupdf.TextWriter(page.rect)
    for f in fonts:
        tw.append((0, 0), "a", font=f, fontsize=12)
        tw.write_text(page)
        tw = pymupdf.TextWriter(page.rect)
    found = re.findall(rb"/(\w+) [\d.]+ Tf", page.read_contents())
    names = list(dict.fromkeys(n.decode() for n in found))
    assert len(names) == len(fonts), names
    return names


def render_page(runs: list[Run], bars: list[dict]) -> np.ndarray:
    """Glyphs at their exact layout pens (one Tm per glyph), bars on top, rasterised by MuPDF.

    TextWriter is used only to embed the fonts: when several characters are appended on one line it
    rewrites them as a TJ array with its own widths, which drifts from the layout pens."""
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W_PT, height=RASTER_H_PT)
    fonts = [_mu_font(W.TIMES_PATH), _mu_font(W.BOLD_PATH)]
    fnames = _font_names(page, fonts)
    out = ["q", "BT", "0 Tr", "0 g"]
    for bold in (False, True):
        font = fonts[bold]
        out.append(f"/{fnames[bold]} {W.REGULAR.size_px * K:g} Tf")
        for run in runs:
            if run.bold != bold:
                continue
            y = RASTER_H_PT - run.base * K
            for ch, pen in zip(run.text, run.pens()):
                if ch.strip():
                    gid = font.has_glyph(ord(ch))
                    out.append(f"1 0 0 1 {pen * K:.6f} {y:.6f} Tm <{gid:04x}> Tj")
    out += ["ET", "Q"]
    xrefs = page.get_contents()
    doc.update_stream(xrefs[0], "\n".join(out).encode())
    for x in xrefs[1:]:
        doc.update_stream(x, b"")
    shape = page.new_shape()
    for b in bars:
        x0, y0, x1, y1 = b["rect"]
        shape.draw_rect(pymupdf.Rect(x0 * K, y0 * K, x1 * K, y1 * K))
        shape.finish(color=None, fill=(0, 0, 0), width=0)
    shape.commit()
    pix = page.get_pixmap(dpi=96, colorspace=pymupdf.csGRAY, alpha=False)
    assert (pix.width, pix.height) == (IMG_W, IMG_H), (pix.width, pix.height)
    return np.frombuffer(pix.samples, np.uint8).reshape(IMG_H, IMG_W).copy()


def visible_words(run: Run) -> list[tuple[str, float, float]]:
    """OCR-like words: maximal visible non-space pieces with their pen extents."""
    hidden = np.zeros(len(run.text), bool)
    for s, e, _ in run.hidden:
        hidden[s:e] = True
    pens = run.pens()
    out, i = [], 0
    while i < len(run.text):
        if run.text[i] == " " or hidden[i]:
            i += 1
            continue
        j = i
        while j < len(run.text) and run.text[j] != " " and not hidden[j]:
            j += 1
        out.append((run.text[i:j], pens[i], pens[j]))
        i = j
    return out


def write_pdf(path: Path, gray: np.ndarray, runs: list[Run], stamp: str, rng: random.Random) -> None:
    from PIL import Image
    import io

    buf = io.BytesIO()
    Image.fromarray(gray, "L").save(buf, format="PNG")
    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W_PT, height=PAGE_H_PT)
    page.insert_image(pymupdf.Rect(0, 0, PAGE_W_PT, RASTER_H_PT), stream=buf.getvalue())
    fs = 11.98
    for run in runs:
        for word, a, b in visible_words(run):
            x = (a + rng.uniform(-0.3, 0.3)) * K
            y = run.base * K
            natural = pymupdf.get_text_length(word, fontname="tiro", fontsize=fs)
            sx = ((b - a) * K) / natural if natural > 0 else 1.0
            page.insert_text((x, y), word, fontname="tiro", fontsize=fs, render_mode=3,
                             morph=(pymupdf.Point(x, y), pymupdf.Matrix(sx, 1)))
    page.insert_text((470, 804), stamp, fontname="helv", fontsize=8)
    doc.save(str(path), garbage=3, deflate=True)


# --------------------------------------------------------------------------- truth rows
def truth_row(doc: str, bar_id: int, runs: list[Run], b: dict) -> dict:
    run = runs[b["run"]]
    text, s, e = run.text, b["s"], b["e"]
    pens = run.pens()
    # the measurable gap: from the pen after the last visible non-space character before the bar
    # to the pen before the first visible non-space character after it (hidden spans of other bars
    # count as invisible too)
    hidden = np.zeros(len(text), bool)
    for hs, he, _ in run.hidden:
        hidden[hs:he] = True
    vis = [j for j in range(len(text)) if text[j] != " " and not hidden[j]]
    lj = [j for j in vis if j < s]
    rj = [j for j in vis if j >= e]
    l = lj[-1] + 1 if lj else 0
    r = rj[0] if rj else None
    prefix = text[l:s]
    suffix = text[e:r] if r is not None else ""
    right_char = text[r] if r is not None else None
    gap_right = pens[r] if r is not None else pens[e]
    has_text_left = bool(lj)
    position = ("whole" if not lj and r is None else "start" if not lj else "end" if r is None
                else "middle")
    st = b["style"]
    x0, y0, x1, y1 = b["rect"]
    return {
        "doc": doc, "page": 0, "bar_id": bar_id, "run_id": b["run"],
        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "hidden_text": text[s:e], "kind": b["kind"], "position": position,
        "field": "header" if run.header else "body",
        "bar_h": st["h"], "bar_spaces": st["spaces"], "bar_pad_l": st["pad_l"],
        "bar_pad_r": st["pad_r"], "bar_v": st["v"], "bar_snap": st["snap"],
        "bar_clamped": b["clamped"],
        "bar_style": (f"{st['h']}/sp={st['spaces']}/pad={st['pad_l']:.2f},{st['pad_r']:.2f}/"
                      f"{st['v']}" + ("/snap" if st["snap"] else "")),
        "line_text": text, "run_x0": run.x0, "baseline": run.base,
        "char_start": s, "char_end": e,
        "left_context": text[:s], "right_context": text[e:],
        "hidden_left_px": pens[s], "hidden_right_px": pens[e], "hidden_width_px": pens[e] - pens[s],
        "gap_prefix": prefix, "gap_suffix": suffix, "right_char": right_char,
        "left_char": text[l - 1] if l > 0 else None, "gap_left_is_text": has_text_left,
        "gap_closed_right": r is not None,
        "gap_left_px": pens[l], "gap_right_px": gap_right, "gap_px": gap_right - pens[l],
        "font": "times.ttf", "size_px": 16.0, "held_out": is_held_out(doc),
    }


# --------------------------------------------------------------------------- dictionary
def build_dictionary(cast: list[nm.Person], distract: list[nm.Person], phrases: set[str],
                     words: set[str] = frozenset()) -> pd.DataFrame:
    rows = []
    for src, ps in (("cast", cast), ("distractor", distract)):
        for p in ps:
            rows += [(p.first, "first", src), (p.last, "last", src), (p.full, "full", src),
                     (p.email, "email", src)]
    rows += [(w, "word", "vocabulary") for w in sorted(set(nm.vocabulary()) | words)]
    rows += [(p, "phrase", "ngrams") for p in sorted(phrases)]
    df = pd.DataFrame(rows, columns=["candidate", "kind", "source"])
    # a candidate is 'cast' if any person in the cast has it, else distractor
    df = df.sort_values("source").drop_duplicates(["candidate", "kind"], keep="first")
    return df.sort_values(["kind", "candidate"]).reset_index(drop=True)


def phrase_ngrams(rng: random.Random, cast: list[nm.Person], n_sent: int = 6000) -> set[str]:
    out = set()
    for _ in range(n_sent):
        text, slots = nm.fill(rng.choice(nm.TEMPLATES), rng, cast)
        run = Run(text, 0.0, 0, slots=slots)
        for s, e, k in span_options(run, random.Random(rng.random())):
            if k == "phrase":
                out.add(text[s:e])
        # every 2-4 word window, not only the sampled lengths
        inside = np.zeros(len(text) + 1, bool)
        for s, e, _ in slots:
            inside[max(0, s - 1):e + 1] = True
        words = [(m.start(), m.end()) for m in WORD_RE.finditer(text) if not inside[m.start():m.end()].any()]
        for n in (2, 3, 4):
            for i in range(len(words) - n + 1):
                seq = words[i:i + n]
                if all(text[a[1]:b[0]] == " " for a, b in zip(seq, seq[1:])):
                    out.add(text[seq[0][0]:seq[-1][1]])
    return out


# --------------------------------------------------------------------------- driver
def generate(n: int, seed: int, out: Path, n_cast: int = 300, n_distract: int = 5000) -> pd.DataFrame:
    rng = random.Random(seed)
    pdf_dir = out / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for old in pdf_dir.glob("*.pdf"):
        old.unlink()
    (out / "bench.db").unlink(missing_ok=True)  # derived from the old PDFs
    everyone = nm.people(n_cast + n_distract, seed)
    cast, distract = everyone[:n_cast], everyone[n_cast:]
    truth, run_rows = [], []
    for i in range(n):
        doc = f"SYN-{seed:02d}-{i:05d}"
        prng = random.Random(f"{seed}:{i}")
        runs = compose(prng, cast)
        bars = choose_bars(runs, prng, prng.randint(5, 12))
        bars.sort(key=lambda b: (b["rect"][1], b["rect"][0]))
        for b in bars:
            runs[b["run"]].hidden.append((b["s"], b["e"], b["kind"]))
        gray = render_page(runs, bars)
        write_pdf(pdf_dir / f"{doc}.pdf", gray, runs, f"SYN{seed:02d}{i:06d}", prng)
        for j, b in enumerate(bars):
            truth.append(truth_row(doc, j, runs, b))
        for ri, run in enumerate(runs):
            run_rows.append({"doc": doc, "page": 0, "run_id": ri, "text": run.text, "x0": run.x0,
                             "baseline": run.base, "bold": run.bold, "header": run.header,
                             "hidden": json.dumps(sorted(run.hidden))})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{n} pages, {len(truth)} bars", flush=True)
    df = pd.DataFrame(truth)
    df.to_parquet(out / "truth.parquet", index=False)
    pd.DataFrame(run_rows).to_parquet(out / "runs.parquet", index=False)
    phrases = phrase_ngrams(random.Random(seed + 1), cast) | set(df.loc[df.kind == "phrase", "hidden_text"])
    words = set(df.loc[df.kind == "word", "hidden_text"])  # all come from the generator's vocabulary
    build_dictionary(cast, distract, phrases, words).to_parquet(out / "dictionary.parquet", index=False)
    docs = sorted(df.doc.unique())
    (out / "split.json").write_text(json.dumps({
        "rule": "sha1(doc) % 5 == 0 -> held out; never tune on held-out docs",
        "held_out": [d for d in docs if is_held_out(d)],
        "dev": [d for d in docs if not is_held_out(d)]}, indent=1))
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.synth")
    ap.add_argument("--n", type=int, default=250, help="number of pages (one page per doc)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    df = generate(a.n, a.seed, Path(a.out))
    print(f"wrote {df.doc.nunique()} docs, {len(df)} bars to {a.out}")
    print(df.groupby(["kind", "position"]).size().unstack(fill_value=0).to_string())
    print("held out docs:", df[df.held_out].doc.nunique())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
