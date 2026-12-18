"""PDF -> per-page native image + text layer in image pixel coordinates.

Each page of the DOJ releases is a single embedded raster (816x1056, 96 DPI)
plus an invisible OCR text layer. We extract the raster exactly as stored
(no rendering/resampling) and map text-layer boxes into its pixel grid using
the image placement matrix from the page content stream.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field

import numpy as np
import pymupdf
from PIL import Image


@dataclass
class Word:
    idx: int
    text: str
    x0: float  # image pixel coords (float, sub-pixel)
    y0: float
    x1: float
    y1: float
    block: int
    line: int
    wordno: int
    line_id: int = -1  # geometric line (see group_lines)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Line:
    line_id: int
    word_idxs: list[int]
    x0: float
    y0: float
    x1: float
    y1: float
    text: str


@dataclass
class PageData:
    page_no: int  # 0-based
    page_w: float  # points (page.rect)
    page_h: float
    img_xref: int
    img_w: int
    img_h: int
    colorspace: str  # as stored: DeviceGray / Indexed(...) / DeviceRGB ...
    is_gray_native: bool  # True if stored pixels are already single-channel gray
    img_bytes: bytes  # bytes returned by extract_image (lossless decode, PNG)
    img_ext: str
    gray: np.ndarray  # uint8 HxW; exact if is_gray_native, else luma of RGB
    native: np.ndarray  # the stored pixels (HxW gray or HxWx3 RGB)
    img_to_page: tuple  # 6-tuple fitz matrix: unit image square -> page points
    n_images: int
    words: list[Word] = field(default_factory=list)
    lines: list[Line] = field(default_factory=list)

    @property
    def img_sha256(self) -> str:
        return hashlib.sha256(self.native.tobytes()).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode(img: dict) -> tuple[np.ndarray, bool]:
    im = Image.open(io.BytesIO(img["image"]))
    if im.mode == "L":
        return np.array(im), True
    if im.mode == "P":
        im = im.convert("RGB")
    elif im.mode not in ("RGB",):
        im = im.convert("RGB")
    arr = np.array(im)
    if (arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all():
        return arr[..., 0].copy(), True  # gray stored in an RGB/indexed container
    return arr, False


def to_gray(native: np.ndarray) -> np.ndarray:
    if native.ndim == 2:
        return native
    # ITU-R BT.601 luma, same as PIL "L"
    return np.array(Image.fromarray(native).convert("L"))


class PageTransform:
    """Maps page points <-> image pixels for one placed image."""

    def __init__(self, m: pymupdf.Matrix, img_w: int, img_h: int):
        self.m = pymupdf.Matrix(m)
        self.inv = ~self.m
        self.w = img_w
        self.h = img_h

    def page_to_px(self, x: float, y: float) -> tuple[float, float]:
        p = pymupdf.Point(x, y) * self.inv
        return p.x * self.w, p.y * self.h

    def px_to_page(self, u: float, v: float) -> tuple[float, float]:
        p = pymupdf.Point(u / self.w, v / self.h) * self.m
        return p.x, p.y

    def rect_to_px(self, x0, y0, x1, y1) -> tuple[float, float, float, float]:
        a = self.page_to_px(x0, y0)
        b = self.page_to_px(x1, y1)
        return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def group_lines(words: list[Word], min_vov: float = 0.5) -> list[Line]:
    """Group words into geometric text lines by vertical overlap.

    Words are sorted by vertical centre; a word joins the current line if its
    vertical overlap with the line's running y-range is >= min_vov of the
    smaller height.
    """
    order = sorted(range(len(words)), key=lambda i: (words[i].cy, words[i].x0))
    groups: list[list[int]] = []
    ranges: list[list[float]] = []
    for i in order:
        w = words[i]
        placed = False
        for g, r in zip(reversed(groups), reversed(ranges)):
            ov = min(r[1], w.y1) - max(r[0], w.y0)
            if ov >= min_vov * min(r[1] - r[0], w.y1 - w.y0):
                g.append(i)
                r[0] = min(r[0], w.y0)
                r[1] = max(r[1], w.y1)
                placed = True
                break
            if r[1] < w.y0 - 50:  # far above, stop searching
                break
        if not placed:
            groups.append([i])
            ranges.append([w.y0, w.y1])
    lines = []
    groups.sort(key=lambda g: min(words[i].cy for i in g))
    for lid, g in enumerate(groups):
        g.sort(key=lambda i: words[i].x0)
        for i in g:
            words[i].line_id = lid
        lines.append(Line(
            line_id=lid, word_idxs=g,
            x0=min(words[i].x0 for i in g), y0=min(words[i].y0 for i in g),
            x1=max(words[i].x1 for i in g), y1=max(words[i].y1 for i in g),
            text=" ".join(words[i].text for i in g),
        ))
    return lines


def load_page(doc: pymupdf.Document, page_no: int) -> PageData:
    page = doc[page_no]
    infos = [i for i in page.get_image_info(xrefs=True) if i.get("xref")]
    if not infos:
        raise ValueError(f"page {page_no}: no embedded image")
    # the page raster is the largest placed image
    info = max(infos, key=lambda i: i["width"] * i["height"])
    xref = info["xref"]
    img = doc.extract_image(xref)
    native, is_gray = _decode(img)
    h, w = native.shape[:2]
    assert (w, h) == (info["width"], info["height"]), (w, h, info)
    tf = PageTransform(pymupdf.Matrix(info["transform"]), w, h)

    words = []
    for (x0, y0, x1, y1, txt, b, l, n) in page.get_text("words"):
        px = tf.rect_to_px(x0, y0, x1, y1)
        cx, cy = (px[0] + px[2]) / 2, (px[1] + px[3]) / 2
        if not (0 <= cx < w and 0 <= cy < h):
            continue  # e.g. the Bates stamp printed in the margin outside the raster
        words.append(Word(len(words), txt, *px, block=b, line=l, wordno=n))
    lines = group_lines(words)

    cs = doc.xref_get_key(xref, "ColorSpace")
    cs_name = img.get("cs-name") or cs[1]
    return PageData(
        page_no=page_no, page_w=page.rect.width, page_h=page.rect.height,
        img_xref=xref, img_w=w, img_h=h, colorspace=cs_name,
        is_gray_native=is_gray, img_bytes=img["image"], img_ext=img["ext"],
        gray=to_gray(native), native=native,
        img_to_page=tuple(tf.m), n_images=len(infos), words=words, lines=lines,
    )


def load_pdf(path: str):
    """Yield PageData for each page."""
    doc = pymupdf.open(path)
    try:
        for i in range(doc.page_count):
            yield load_page(doc, i)
    finally:
        doc.close()
