"""Fast, exact pool widths for candidate generation (replaces building bench.widths.Dictionary per size).

bench.widths.Dictionary shapes every pool entry with HarfBuzz for every (font, size): ~200 us per
word, 10-30 s per pool and size, and its unbounded lru_caches hold every word for every size.

Here the layout is split into a size-independent part, built once per (pool, font) and stored under
data/candidates/width_cache/, and a tiny size-dependent table:

* encoding (per pool): each entry as a sequence of character pairs (c, next char or end);
* validity (per pool and font): the entry is laid out pair-locally, i.e. HarfBuzz gives one glyph per
  character, in order, and every glyph's id and x_advance (font units, so independent of size) equal
  those of the same character shaped as the pair (c, next) or alone at the end. Entries that fail
  (ligatures, contextual positioning, right-to-left text) are laid out in full per size instead;
* per size: the engine advance of the first character of every pair, from FreeType + HarfBuzz
  exactly as render.engine computes it (one engine call per distinct pair, ~1-2k pairs).

The engine's advance of a glyph is a function of (glyph id, HarfBuzz x_advance, size) only, so the
advance of character i of a valid entry equals the pair-table advance, and summing those floats in
the same order as bench.widths.width (left to right from 0) gives bit-identical widths. The joins
(prefix, suffix, right-hand character) are computed by the unchanged Dictionary.gap_widths code.
"""
from __future__ import annotations

import collections
import hashlib
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from bench.widths import FT, Dictionary
from render.autofit import spec_for
from render.engine import FontSpec, _hb_font

from . import pool as P

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "candidates" / "width_cache"
VERSION = "pairs-v1"
END = ""            # pair partner of the last character
MAX_DICTS = 6       # built (slot, font, size) dictionaries kept in memory
MAX_TABLES = 64     # per-size pair tables kept in memory (each ~1-2k floats)
# bench.widths.width is float(sum(advances)); sum() of floats is compensated from CPython 3.12 on
_COMPENSATED_SUM = sum([0.1] * 10) == 1.0


def _hash_words(words: list[str]) -> str:
    h = hashlib.sha1()
    for w in words:
        h.update(w.encode("utf-8", "surrogatepass"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def _font_key(path: str) -> str:
    st = os.stat(path)
    return f"{Path(path).stem}-{st.st_size}-{int(st.st_mtime)}"


def _save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, path)   # atomic: concurrent shards never read a partial file


def _load(path: Path) -> np.ndarray | None:
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, ValueError):
        return None


class Encoding:
    """Size- and font-independent pair encoding of a word list."""

    def __init__(self, words: list[str], cache: Path | None = CACHE):
        self.words = words
        self.key = _hash_words(words)
        self.n = len(words)
        base = (cache / f"{self.key}-{VERSION}") if cache else None
        loaded = None
        if base is not None:
            parts = [_load(Path(f"{base}-{s}.npy")) for s in ("pairs", "pid", "off")]
            if all(p is not None for p in parts) and len(parts[2]) == self.n + 1:
                loaded = parts
        if loaded is None:
            loaded = self._build()
            if base is not None:
                for s, a in zip(("pairs", "pid", "off"), loaded):
                    _save(Path(f"{base}-{s}.npy"), a)
        pairs, self.pid, self.off = loaded
        self.pairs = pairs.tolist()
        self.lens = np.diff(self.off)
        # words by length, longest first: at character position j the active words are a prefix
        self.by_len = np.argsort(-self.lens, kind="stable")
        self.n_active = [int((self.lens > j).sum()) for j in range(int(self.lens.max(initial=0)))]
        self.cache = cache

    def _build(self):
        idx: dict[str, int] = {}
        pid = np.empty(sum(len(w) for w in self.words), np.int32)
        off = np.zeros(self.n + 1, np.int64)
        k = 0
        for i, w in enumerate(self.words):
            for j in range(len(w)):
                p = w[j] + (w[j + 1] if j + 1 < len(w) else END)
                pid[k] = idx.setdefault(p, len(idx))
                k += 1
            off[i + 1] = k
        pairs = np.array(list(idx) or [""], dtype="U2")[:len(idx)]
        return pairs, pid, off


def _shape_units(text: str, spec: FontSpec) -> list[tuple[int, int, int]]:
    """(glyph id, cluster, x_advance in font units) as render.engine.FreeTypeEngine.layout shapes it."""
    import uharfbuzz as hb

    font = _hb_font(spec.path)
    feats = {"kern": True}
    feats.update(dict(spec.features))
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, feats)
    return [(i.codepoint, i.cluster, p.x_advance) for i, p in zip(buf.glyph_infos, buf.glyph_positions)]


def _supported(spec: FontSpec) -> bool:
    return spec.engine == "freetype" and spec.kerning == "hb"


def validity(enc: Encoding, spec: FontSpec) -> np.ndarray:
    """Bool per word: the pair model reproduces the engine layout (size independent, per font)."""
    path = (enc.cache / f"{enc.key}-{_font_key(spec.path)}-{hashlib.sha1(repr(spec.features).encode()).hexdigest()[:6]}"
            f"-{VERSION}-valid.npy") if enc.cache else None
    if path is not None:
        v = _load(path)
        if v is not None and len(v) == enc.n:
            return v
    first: dict[str, tuple | None] = {}
    for p in enc.pairs:
        g = _shape_units(p, spec)
        ok = len(g) == len(p) and [c for _, c, _ in g] == list(range(len(p)))
        first[p] = (g[0][0], g[0][2]) if ok else None
    pid = enc.pid
    good_pair = np.array([first[p] is not None for p in enc.pairs], bool)
    v = np.zeros(enc.n, bool)
    for i, w in enumerate(enc.words):
        a, b = enc.off[i], enc.off[i + 1]
        if not good_pair[pid[a:b]].all():
            continue
        g = _shape_units(w, spec)
        if len(g) != len(w):
            continue
        ok = True
        for j, (gid, cl, xa) in enumerate(g):
            if cl != j or first[enc.pairs[pid[a + j]]] != (gid, xa):
                ok = False
                break
        v[i] = ok
    if path is not None:
        _save(path, v)
    return v


class _LRU(collections.OrderedDict):
    def __init__(self, cap: int):
        super().__init__()
        self.cap = cap

    def get_or(self, key, make):
        if key in self:
            self.move_to_end(key)
            return self[key]
        val = self[key] = make()
        if len(self) > self.cap:
            self.popitem(last=False)
        return val


_tables = _LRU(MAX_TABLES)


def pair_table(enc: Encoding, spec: FontSpec) -> np.ndarray:
    """Engine advance (px) of the first character of every pair at this exact spec."""
    # advances come from the FreeType glyph record; the MuPDF raster path returns the same record
    # (render.engine._glyph_mupdf: base[3], base[4]), so skip rasterising bitmaps nobody draws
    sp = replace(spec, raster="ft", composite="add") if spec.raster == "mupdf" else spec

    def make():
        return np.array([FT.advances(p, sp)[0] for p in enc.pairs], float)
    return _tables.get_or((enc.key, sp), make)


def iso_widths(enc: Encoding, valid: np.ndarray, spec: FontSpec) -> np.ndarray:
    """Isolated widths, bit-identical to [bench.widths.width(w, spec) for w in words]."""
    A = pair_table(enc, spec)
    vals = A[enc.pid] if len(enc.pid) else np.zeros(0)
    order = enc.by_len
    start = enc.off[:-1][order]
    s = np.zeros(enc.n)
    if _COMPENSATED_SUM:
        # CPython >= 3.12 sum() of floats: Neumaier compensated summation, replicated elementwise
        c = np.zeros(enc.n)
        for j, na in enumerate(enc.n_active):
            f, x = s[:na], vals[start[:na] + j]
            t = f + x
            c[:na] += np.where(np.abs(f) >= np.abs(x), (f - t) + x, (x - t) + f)
            s[:na] = t
        s = s + c
    else:
        for j, na in enumerate(enc.n_active):   # plain left-to-right sum
            s[:na] += vals[start[:na] + j]
    out = np.empty(enc.n)
    out[order] = s
    for i in np.flatnonzero(~valid):        # not pair-local: full layout (same as bench.widths.width)
        out[i] = float(sum(FT.advances(enc.words[i], spec)))
    return out


def fast_dictionary(words: list[str], spec: FontSpec, enc: Encoding | None = None) -> Dictionary:
    """A bench.widths.Dictionary with the same iso/first/last arrays, built from the pair tables.
    gap_widths() is Dictionary's own code. The word -> index map is not built (not needed here)."""
    if not _supported(spec):
        return Dictionary(words, spec)
    enc = enc or Encoding(words)
    d = Dictionary.__new__(Dictionary)
    d.words = enc.words
    d.spec = spec
    d.index = None
    d.iso = iso_widths(enc, validity(enc, spec), spec)
    d.first = np.array([w[0] for w in enc.words])
    d.last = np.array([w[-1] for w in enc.words])
    d._first_k, d._last_k = {}, {}
    return d


_encodings: dict = {}
_dicts = _LRU(MAX_DICTS)


def dictionary(slot: str, font: str, size: float) -> tuple[P.Pool, Dictionary]:
    """(pool, Dictionary) for a slot at a fitted font and size; replaces generate's unbounded cache."""
    def make():
        pl = P.pool(slot)
        enc = _encodings.get(slot)
        if enc is None or enc.words is not pl.words:
            enc = _encodings[slot] = Encoding(pl.words)
        return pl, fast_dictionary(pl.words, spec_for(font, size), enc)
    return _dicts.get_or((slot, font, round(size, 3)), make)
