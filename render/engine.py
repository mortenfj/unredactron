"""Text-line renderers used to reproduce the page images pixel-for-pixel.

Interface
---------
    renderer.render_line(text, font_spec, origin) -> Rendered

`origin` is (pen_x, baseline_y) in page-image pixels; pen_x may be fractional.
`Rendered.coverage` is float ink coverage in [0, 1] placed at integer offset
(`left`, `top`) in page coordinates; `Rendered.gray()` gives 8-bit page gray
(255 = paper). `Rendered.pens` holds the pen x position before every character
and after the last one, so word boundaries and advances can be read back.

Engines
-------
* FreeTypeEngine (freetype-py): full control. hinting = none|light|normal|mono|
  autohint; advance = linear (unhinted, fractional) | hinted (device advance,
  whole pixels, GDI-like) | rounded (linear advance rounded per glyph);
  subpixel = pen-position quantum (1 = whole pixel, 4 = quarter pixel like
  Skia/Chrome, 64 = FreeType's full 26.6 precision); kerning on/off; gamma
  applied to coverage.
* PillowEngine: Pillow's FreeType path (layout basic|raqm), as a baseline.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from functools import lru_cache

import freetype
import numpy as np
import uharfbuzz as hb
from PIL import Image, ImageDraw, ImageFont

HINT_FLAGS = {
    "none": freetype.FT_LOAD_NO_HINTING,
    "light": freetype.FT_LOAD_TARGET_LIGHT,
    "normal": freetype.FT_LOAD_TARGET_NORMAL,
    "mono": freetype.FT_LOAD_TARGET_MONO,
    "autohint": freetype.FT_LOAD_FORCE_AUTOHINT | freetype.FT_LOAD_TARGET_LIGHT,
}


@dataclass(frozen=True)
class FontSpec:
    path: str
    size_px: float  # em size in pixels (12 pt at 96 dpi = 16 px)
    engine: str = "freetype"  # freetype | pillow | mupdf
    hinting: str = "normal"
    advance: str = "linear"  # linear | hinted | rounded
    pen_arith: str = "f64"  # f64 | f32pt (float32 accumulation in PDF points)
    subpixel_y: int = 1  # baseline quantisation (1 = whole-pixel baselines, 4 = quarter pixel)
    subpixel: int = 64  # pen quantisation: 1, 2, 4, 16, 64 steps per pixel
    kerning: str = "none"  # none | ft (legacy 'kern' table) | hb (HarfBuzz, GPOS) | hbword (HarfBuzz per word)
    features: tuple = ()  # extra HarfBuzz features when kerning == "hb", e.g. (("liga", False),)
    gamma: float = 1.0  # out_cov = cov ** (1/gamma)
    layout: str = "basic"  # pillow only: basic | raqm
    tie: str = "up"  # pen quantisation tie rule at exactly half a step: up | down
    word_quantum: int = 0  # snap each word start (pen after a space) up to 1/word_quantum px; 0 = off
    raster: str = "ft"  # ft = FreeType exact-area AA | mupdf = glyph bitmaps from MuPDF | ssHxV e.g. ss17x15 = binary supersampling (MuPDF aa=8)
    composite: str = "add"  # how overlapping glyphs combine: add (clipped sum) | over (source-over)
    em_quantum: int = 0  # PDF-style: glyph widths and kerning rounded to 1/em_quantum em (1000 = /Widths, TJ)
    em_round: str = "round"  # round | floor | ceil for em_quantum
    adv_quantum: int = 0  # round each advance to 1/adv_quantum px (64 = 26.6 fixed point); 0 = float
    word_spacing: float = 0.0  # extra px added to each space advance
    letter_spacing: float = 0.0

    def short(self) -> str:
        name = self.path.rsplit("/", 1)[-1]
        if self.engine == "pillow":
            return f"pillow/{self.layout} {name} {self.size_px:g}px"
        return (f"ft {name} {self.size_px:g}px hint={self.hinting} adv={self.advance} "
                f"sub=1/{self.subpixel} kern={self.kerning} g={self.gamma:g}"
                + (f" emq=1/{self.em_quantum}" if self.em_quantum else "")
                + (f" raster={self.raster}" if self.raster != "ft" else "")
                + (f" comp={self.composite}" if self.composite != "add" else ""))


@dataclass
class Rendered:
    coverage: np.ndarray  # float32 HxW in [0,1]
    left: int
    top: int
    pens: list[float] = field(default_factory=list)  # pen x before each char + end
    boxes: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # (char_idx, x, y, w, h) per glyph

    def gray(self) -> np.ndarray:
        return np.clip(np.rint(255.0 * (1.0 - self.coverage)), 0, 255).astype(np.uint8)

    def paste_into(self, canvas_cov: np.ndarray) -> None:
        """Composite (max-free 'over') into a page-sized coverage canvas."""
        h, w = self.coverage.shape
        y0, x0 = self.top, self.left
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(canvas_cov.shape[0], y0 + h), min(canvas_cov.shape[1], x0 + w)
        if ye <= ys or xe <= xs:
            return
        src = self.coverage[ys - y0:ye - y0, xs - x0:xe - x0]
        dst = canvas_cov[ys:ye, xs:xe]
        canvas_cov[ys:ye, xs:xe] = 1.0 - (1.0 - dst) * (1.0 - src)


class Renderer:
    def render_line(self, text: str, spec: FontSpec, origin: tuple[float, float]) -> Rendered:
        raise NotImplementedError


@lru_cache(maxsize=64)
def _face(path: str) -> freetype.Face:
    return freetype.Face(path)


class FreeTypeEngine(Renderer):
    """Glyph-by-glyph FreeType rasteriser with explicit positioning model."""

    def __init__(self) -> None:
        self._cache: dict = {}

    def _glyph(self, spec: FontSpec, gid: int, phase64: int, yphase64: int = 0):
        key = (spec.path, spec.size_px, spec.hinting, spec.raster, gid, phase64, yphase64)
        g = self._cache.get(key)
        if g is not None:
            return g
        if spec.raster == "mupdf":
            g = self._glyph_mupdf(spec, gid, phase64, yphase64)
            self._cache[key] = g
            return g
        if spec.raster.startswith("ss"):
            g = self._glyph_ss(spec, gid, phase64)
            self._cache[key] = g
            return g
        face = _face(spec.path)
        face.set_char_size(int(round(spec.size_px * 64)), 0, 72, 72)
        flags = freetype.FT_LOAD_DEFAULT | HINT_FLAGS[spec.hinting]
        if spec.hinting != "mono":
            flags |= freetype.FT_LOAD_NO_BITMAP
        face.set_transform(freetype.Matrix(0x10000, 0, 0, 0x10000), freetype.Vector(phase64, yphase64))
        face.load_glyph(gid, flags)
        slot = face.glyph
        mode = freetype.FT_RENDER_MODE_MONO if spec.hinting == "mono" else freetype.FT_RENDER_MODE_NORMAL
        slot.render(mode)
        bm = slot.bitmap
        if bm.pixel_mode == freetype.FT_PIXEL_MODE_MONO:
            buf = np.array(bm.buffer, dtype=np.uint8).reshape(bm.rows, bm.pitch) if bm.rows else np.zeros((0, 0), np.uint8)
            arr = np.unpackbits(buf, axis=1)[:, : bm.width].astype(np.float32)
        else:
            arr = np.array(bm.buffer, dtype=np.float32).reshape(bm.rows, bm.pitch)[:, : bm.width] / 255.0
        g = (
            arr,
            slot.bitmap_left,
            slot.bitmap_top,
            slot.advance.x / 64.0,  # hinted (device) advance
            slot.linearHoriAdvance / 65536.0,  # unhinted advance in px
        )
        face.set_transform(freetype.Matrix(0x10000, 0, 0, 0x10000), freetype.Vector(0, 0))
        self._cache[key] = g
        return g

    def _glyph_mupdf(self, spec: FontSpec, gid: int, phase64: int, yphase64: int):
        """Glyph bitmap rasterised by MuPDF (the renderer the sample pages were made with):
        the glyph is put alone in a scratch PDF at pen (100 + phase) px, baseline 100 px."""
        import pymupdf

        base = self._glyph(replace(spec, raster="ft"), gid, 0)
        ch = _gid_to_char(spec.path).get(gid)
        if ch is None or not ch.strip():
            return (np.zeros((0, 0), np.float32), 0, 0, base[3], base[4])
        font = _mu_font(spec.path)
        k, o, pad = 0.75, 100, int(spec.size_px * 2)
        doc = pymupdf.open()
        page = doc.new_page(width=300, height=300)
        tw = pymupdf.TextWriter(page.rect)
        tw.append(((o + phase64 / 64.0) * k, (o - yphase64 / 64.0) * k), ch, font=font,
                  fontsize=spec.size_px * k)
        tw.write_text(page)
        pix = page.get_pixmap(dpi=96, colorspace=pymupdf.csGRAY, alpha=False,
                              clip=pymupdf.Rect((o - pad) * k, (o - pad) * k, (o + pad) * k, (o + pad) * k))
        g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        cov = (255.0 - g.astype(np.float32)) / 255.0
        ys, xs = np.nonzero(cov)
        if ys.size == 0:
            return (np.zeros((0, 0), np.float32), 0, 0, base[3], base[4])
        arr = cov[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        left = (o - pad + xs.min()) - o
        top = o - (o - pad + ys.min())
        return (np.ascontiguousarray(arr), int(left), int(top), base[3], base[4])

    def _glyph_ss(self, spec: FontSpec, gid: int, phase64: int):
        """Binary supersampled coverage: render mono at HxV scale and count samples per pixel."""
        hs, vs = (int(v) for v in spec.raster[2:].split("x"))
        base = self._glyph(replace(spec, raster="ft"), gid, 0)
        face = _face(spec.path)
        face.set_char_size(int(round(spec.size_px * 64)), 0, 72, 72)
        face.set_transform(freetype.Matrix(hs * 0x10000, 0, 0, vs * 0x10000), freetype.Vector(phase64 * hs, 0))
        face.load_glyph(gid, freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP | freetype.FT_LOAD_TARGET_MONO)
        slot = face.glyph
        slot.render(freetype.FT_RENDER_MODE_MONO)
        bm = slot.bitmap
        L, T = slot.bitmap_left, slot.bitmap_top
        face.set_transform(freetype.Matrix(0x10000, 0, 0, 0x10000), freetype.Vector(0, 0))
        if bm.rows == 0 or bm.width == 0:
            return (np.zeros((0, 0), np.float32), 0, 0, base[3], base[4])
        buf = np.array(bm.buffer, dtype=np.uint8).reshape(bm.rows, bm.pitch)
        sub = np.unpackbits(buf, axis=1)[:, : bm.width]
        px_left = math.floor(L / hs)
        padl = L - px_left * hs
        px_top_down = math.floor(-T / vs)
        padt = -T - px_top_down * vs
        H = padt + sub.shape[0]
        W = padl + sub.shape[1]
        H2, W2 = -(-H // vs) * vs, -(-W // hs) * hs
        big = np.zeros((H2, W2), np.uint16)
        big[padt:padt + sub.shape[0], padl:padl + sub.shape[1]] = sub
        cnt = big.reshape(H2 // vs, vs, W2 // hs, hs).sum(axis=(1, 3))
        arr = (cnt / float(hs * vs)).astype(np.float32)
        return (arr, px_left, -px_top_down, base[3], base[4])

    def layout(self, text: str, spec: FontSpec) -> tuple[list[int], list[float], list[int]]:
        """Return glyph ids, per-glyph advances (px) and the char index of each glyph."""
        face = _face(spec.path)
        if not text:
            return [], [], []
        if spec.kerning in ("hb", "hbword"):
            font = _hb_font(spec.path)
            feats = {"kern": True}
            feats.update(dict(spec.features))
            scale = spec.size_px / font.face.upem
            # "hb": shape the whole run; "hbword": shape words and spaces separately (no kerning across
            # spaces, like browsers' word-shape caches)
            pieces = [text] if spec.kerning == "hb" else re.findall(r" +|[^ ]+", text)
            gids, clusters, adv, off = [], [], [], 0
            for piece in pieces:
                buf = hb.Buffer()
                buf.add_str(piece)
                buf.guess_segment_properties()
                hb.shape(font, buf, feats)
                gids += [i.codepoint for i in buf.glyph_infos]
                clusters += [i.cluster + off for i in buf.glyph_infos]
                adv += [p.x_advance * scale for p in buf.glyph_positions]
                off += len(piece)
            # convert hb advance to engine advance mode, keeping the kerning delta
            out = []
            for g, a in zip(gids, adv):
                _, _, _, hadv, ladv = self._glyph(spec, g, 0)
                k = a - ladv
                if spec.em_quantum:
                    ladv, k = _emq(ladv, spec), _emq(k, spec)
                base = round(hadv) if spec.advance == "hinted" else round(ladv) if spec.advance == "rounded" else ladv
                out.append(base + (round(k) if spec.advance != "linear" else k))
            adv = out
        else:
            gids = [face.get_char_index(c) for c in text]
            clusters = list(range(len(text)))
            adv = []
            for i, g in enumerate(gids):
                _, _, _, hadv, ladv = self._glyph(spec, g, 0)
                a = round(hadv) if spec.advance == "hinted" else round(ladv) if spec.advance == "rounded" else ladv
                if spec.kerning == "ft" and i + 1 < len(gids):
                    face.set_char_size(int(round(spec.size_px * 64)), 0, 72, 72)
                    mode = freetype.FT_KERNING_UNFITTED if spec.advance == "linear" else freetype.FT_KERNING_DEFAULT
                    a += face.get_kerning(g, gids[i + 1], mode).x / 64.0
                adv.append(a)
        if spec.adv_quantum:
            q = spec.adv_quantum
            adv = [math.floor(a * q + 0.5) / q for a in adv]
        for i, c in enumerate(clusters):
            if text[c] == " ":
                adv[i] += spec.word_spacing
            adv[i] += spec.letter_spacing
        return gids, adv, clusters

    def advances(self, text: str, spec: FontSpec) -> list[float]:
        gids, adv, clusters = self.layout(text, spec)
        per_char = [0.0] * len(text)
        for a, c in zip(adv, clusters):
            per_char[c] += a
        return per_char

    def render_line(self, text: str, spec: FontSpec, origin: tuple[float, float]) -> Rendered:
        x0, base = origin
        gids, adv, clusters = self.layout(text, spec)
        gpens = [x0]
        for gi, a in enumerate(adv):
            nxt = gpens[-1] + a
            if spec.word_quantum and text[clusters[gi]] == " ":
                wq = spec.word_quantum
                nxt = math.ceil(nxt * wq - 1e-9) / wq
            gpens.append(nxt)
        if spec.pen_arith == "f32pt":
            # PDF-interpreter style: accumulate the text matrix in float32 points (1 pt = 4/3 px at
            # 96 dpi), then map to device pixels in float32; decides ties at quarter-pixel boundaries
            f32 = np.float32
            k = f32(72.0 / 96.0)
            pt = f32(f32(x0) * k)
            out = [float(f32(pt / k))]
            for a in adv:
                pt = f32(pt + f32(f32(a) * k))
                out.append(float(f32(pt / k)))
            gpens = out
        # per-character pens (pen before each char + end)
        pens = [None] * (len(text) + 1)
        for gi, c in enumerate(clusters):
            if pens[c] is None:
                pens[c] = gpens[gi]
        pens[len(text)] = gpens[-1]
        for i in range(len(text) - 1, -1, -1):
            if pens[i] is None:
                pens[i] = pens[i + 1]
        q = spec.subpixel
        # fractional baseline: glyphs are raised by yfrac above the integer row `ib`
        qy = spec.subpixel_y
        bq = math.floor(base * qy + 0.5) / qy
        ib = math.ceil(bq - 1e-9)
        yphase64 = int(round((ib - bq) * 64))
        placed = []
        for g, pen, c in zip(gids, gpens[:-1], clusters):
            pq = (math.floor(pen * q + 0.5) if spec.tie == "up" else math.ceil(pen * q - 0.5)) / q
            ip = math.floor(pq)
            phase64 = int(round((pq - ip) * 64))
            if phase64 == 64:
                ip, phase64 = ip + 1, 0
            arr, bl, bt, *_ = self._glyph(spec, g, phase64, yphase64)
            if arr.size == 0:
                continue
            placed.append((arr, ip + bl, ib - bt, c))
        if not placed:
            return Rendered(np.zeros((1, 1), np.float32), int(x0), int(base), pens)
        L = min(p[1] for p in placed)
        T = min(p[2] for p in placed)
        R = max(p[1] + p[0].shape[1] for p in placed)
        B = max(p[2] + p[0].shape[0] for p in placed)
        cov = np.zeros((B - T, R - L), np.float32)
        for arr, gx, gy, _ in placed:
            sl = cov[gy - T:gy - T + arr.shape[0], gx - L:gx - L + arr.shape[1]]
            if spec.composite == "over":  # 8-bit source-over, as MuPDF paints each glyph
                sl[:] = np.rint(255.0 - (255.0 - np.rint(sl * 255.0)) * (255.0 - np.rint(arr * 255.0)) / 255.0) / 255.0
            else:
                np.minimum(sl + arr, 1.0, out=sl)
        if spec.gamma != 1.0:
            cov = cov ** (1.0 / spec.gamma)
        boxes = [(c, gx, gy, a.shape[1], a.shape[0]) for a, gx, gy, c in placed]
        return Rendered(cov, L, T, pens, boxes)


def _emq(v: float, spec: FontSpec) -> float:
    """Round a px distance to 1/em_quantum em (as PDF /Widths and TJ numbers are)."""
    u = v / spec.size_px * spec.em_quantum
    f = {"round": lambda z: math.floor(z + 0.5), "floor": math.floor, "ceil": math.ceil}[spec.em_round]
    return f(u + 1e-9 if spec.em_round == "floor" else u - 1e-9 if spec.em_round == "ceil" else u) \
        * spec.size_px / spec.em_quantum


@lru_cache(maxsize=16)
def _gid_to_char(path: str) -> dict:
    out = {}
    for code, gid in _face(path).get_chars():
        out.setdefault(gid, chr(code))
    return out


@lru_cache(maxsize=16)
def _mu_font(path: str):
    import pymupdf

    return pymupdf.Font(fontfile=path)


@lru_cache(maxsize=64)
def _hb_font(path: str):
    return hb.Font(hb.Face(hb.Blob.from_file_path(path)))


class PillowEngine(Renderer):
    def render_line(self, text: str, spec: FontSpec, origin: tuple[float, float]) -> Rendered:
        layout = ImageFont.Layout.RAQM if spec.layout == "raqm" else ImageFont.Layout.BASIC
        font = ImageFont.truetype(spec.path, size=spec.size_px, layout_engine=layout)
        x0, base = origin
        pad = int(spec.size_px * 2)
        width = int(font.getlength(text)) + 2 * pad
        im = Image.new("L", (width, 3 * pad), 0)
        fx = x0 - math.floor(x0)
        ImageDraw.Draw(im).text((pad + fx, 2 * pad), text, fill=255, font=font, anchor="ls")
        cov = np.asarray(im, np.float32) / 255.0
        if spec.gamma != 1.0:
            cov = cov ** (1.0 / spec.gamma)
        pens = [x0]
        for i in range(len(text)):
            pens.append(x0 + font.getlength(text[: i + 1]))
        return Rendered(cov, math.floor(x0) - pad, int(round(base)) - 2 * pad, pens)


class MuPDFEngine(Renderer):
    """Lay out with FreeTypeEngine's model (HarfBuzz kerning, 1/1000 em widths), then place each
    glyph in a throw-away PDF at its pen position (in points) and rasterise that with MuPDF at
    96 dpi. MuPDF does its own sub-pixel quantisation and anti-aliasing, which is what the sample
    pages were produced with (99.6% of pixels identical on a test word)."""

    def __init__(self) -> None:
        self._fonts: dict = {}

    def render_line(self, text: str, spec: FontSpec, origin: tuple[float, float]) -> Rendered:
        import pymupdf

        ft = ENGINES["freetype"]
        x0, base = origin
        lay = ft.render_line(text, replace(spec, engine="freetype", subpixel=64), origin)
        font = self._fonts.get(spec.path)
        if font is None:
            font = self._fonts[spec.path] = pymupdf.Font(fontfile=spec.path)
        k = 0.75  # pt per px at 96 dpi
        pad = int(spec.size_px)
        L = math.floor(min(x0, lay.left)) - pad
        R = math.ceil(max(lay.pens[-1], lay.left + lay.coverage.shape[1])) + pad
        T = math.floor(base) - 2 * pad
        B = math.floor(base) + pad
        doc = pymupdf.open()
        page = doc.new_page(width=R * k + 10, height=B * k + 10)
        tw = pymupdf.TextWriter(page.rect)
        for i, ch in enumerate(text):
            if ch.strip():
                tw.append((lay.pens[i] * k, base * k), ch, font=font, fontsize=spec.size_px * k)
        tw.write_text(page)
        pix = page.get_pixmap(dpi=96, colorspace=pymupdf.csGRAY, alpha=False,
                              clip=pymupdf.Rect(L * k, T * k, R * k, B * k))
        g = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        cov = (255.0 - g.astype(np.float32)) / 255.0
        return Rendered(cov, L, T, lay.pens, lay.boxes)


ENGINES: dict[str, Renderer] = {"freetype": FreeTypeEngine(), "pillow": PillowEngine(), "mupdf": MuPDFEngine()}


def render_line(text: str, spec: FontSpec, origin: tuple[float, float]) -> Rendered:
    return ENGINES[spec.engine].render_line(text, spec, origin)


def with_(spec: FontSpec, **kw) -> FontSpec:
    return replace(spec, **kw)
