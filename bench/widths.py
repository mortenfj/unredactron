"""Advance widths under the Phase 1 layout model, fast enough to score large dictionaries.

The layout (render.engine.FreeTypeEngine with render.fit.FT_SPEC) is: per-glyph linear advances
rounded to 1/1000 em, plus HarfBuzz pair kerning (also rounded to 1/1000 em) added to the left
glyph of each pair, with no ligatures in times.ttf. Pair kerning is local, so the width of a
concatenation is the sum of the isolated widths plus one kerning term at every join:

    W(a + b) = W(a) + kern(a[-1], b[0]) + W(b)

and the advance width of a span inside a line, measured from the pen before its first character
to the pen before the next character, is W(span) + kern(span[-1], next_char). That identity is
exact for this model (tests/test_bench.py checks it against full-line layouts).
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from render.engine import ENGINES, FontSpec
from render.fit import FT_SPEC
from render.page import REPO

FT = ENGINES["freetype"]
REGULAR = FT_SPEC
# fonts/fonts/ has no Times New Roman Bold; Liberation Serif Bold is metric-compatible with it.
BOLD_PATH = "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"
BOLD = replace(FT_SPEC, path=BOLD_PATH)
TIMES_PATH = str(REPO / "fonts/fonts/times.ttf")


@lru_cache(maxsize=None)
def advances(text: str, spec: FontSpec = REGULAR) -> tuple[float, ...]:
    return tuple(FT.advances(text, spec))


def pens(text: str, x0: float = 0.0, spec: FontSpec = REGULAR) -> list[float]:
    """Pen x before every character and after the last one (layout pens, unquantised)."""
    out = [x0]
    for a in advances(text, spec):
        out.append(out[-1] + a)
    return out


@lru_cache(maxsize=None)
def width(text: str, spec: FontSpec = REGULAR) -> float:
    return float(sum(advances(text, spec)))


@lru_cache(maxsize=None)
def kern(a: str, b: str, spec: FontSpec = REGULAR) -> float:
    """Kerning added to the advance of character a when followed by b."""
    if not a or not b:
        return 0.0
    return advances(a + b, spec)[0] - advances(a, spec)[0]


def span_width(text: str, right: str | None = None, spec: FontSpec = REGULAR) -> float:
    """Width of `text` in a line where `right` (a single character, or None) follows it."""
    if not text:
        return 0.0
    return width(text, spec) + (kern(text[-1], right, spec) if right else 0.0)


def concat_width(parts: list[str], right: str | None = None, spec: FontSpec = REGULAR) -> float:
    parts = [p for p in parts if p]
    w = sum(width(p, spec) for p in parts)
    for a, b in zip(parts, parts[1:]):
        w += kern(a[-1], b[0], spec)
    if parts and right:
        w += kern(parts[-1][-1], right, spec)
    return w


class Dictionary:
    """Vectorised widths of a candidate list, for scoring against many gaps."""

    def __init__(self, words: list[str], spec: FontSpec = REGULAR):
        self.words = list(words)
        self.spec = spec
        self.index = {w: i for i, w in enumerate(self.words)}
        self.iso = np.array([width(w, spec) for w in self.words])
        self.first = np.array([w[0] for w in self.words])
        self.last = np.array([w[-1] for w in self.words])
        self._first_k: dict = {}
        self._last_k: dict = {}

    def _kern_first(self, left: str) -> np.ndarray:
        """kern(left, word[0]) for every word."""
        v = self._first_k.get(left)
        if v is None:
            u = {c: kern(left, c, self.spec) for c in set(self.first.tolist())}
            v = self._first_k[left] = np.array([u[c] for c in self.first])
        return v

    def _kern_last(self, right: str) -> np.ndarray:
        """kern(word[-1], right) for every word."""
        v = self._last_k.get(right)
        if v is None:
            u = {c: kern(c, right, self.spec) for c in set(self.last.tolist())}
            v = self._last_k[right] = np.array([u[c] for c in self.last])
        return v

    def gap_widths(self, prefix: str, suffix: str, right: str | None) -> np.ndarray:
        """Width of prefix + word + suffix followed by `right`, for every word.

        prefix/suffix are the blank characters (usually spaces) between visible ink and the hidden
        text, which belong to the measured gap."""
        w = self.iso.copy()
        if prefix:
            w += width(prefix, self.spec) + self._kern_first(prefix[-1])
        if suffix:
            w += self._kern_last(suffix[0]) + width(suffix, self.spec)
            if right:
                w += kern(suffix[-1], right, self.spec)
        elif right:
            w += self._kern_last(right)
        return w
