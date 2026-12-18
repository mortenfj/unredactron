"""Minimal native-resolution page extraction (temporary until ingest/ lands).

Extracts the embedded page image losslessly (no rasterization) and maps the
invisible OCR word boxes into image pixel coordinates.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

REPO = Path(__file__).resolve().parent.parent


@dataclass
class Word:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    block: int
    line: int
    wno: int


@dataclass
class Page:
    doc: str
    pno: int
    gray: np.ndarray  # uint8 HxW
    words: list[Word]

    def lines(self) -> list[list[Word]]:
        """OCR words grouped by (block, line), sorted top-to-bottom."""
        groups: dict[tuple[int, int], list[Word]] = {}
        for w in self.words:
            groups.setdefault((w.block, w.line), []).append(w)
        out = [sorted(g, key=lambda w: w.x0) for g in groups.values()]
        return sorted(out, key=lambda g: (round(np.median([w.y1 for w in g])), g[0].x0))


def doc_path(doc: str) -> Path:
    p = Path(doc)
    if p.exists():
        return p
    return REPO / "files" / f"{doc}.pdf"


def load_page(doc: str, pno: int = 0) -> Page:
    path = doc_path(doc)
    pdf = pymupdf.open(path)
    page = pdf[pno]
    imgs = page.get_images(full=True)
    if len(imgs) != 1:
        raise ValueError(f"{path} p{pno}: expected 1 image, found {len(imgs)}")
    xref = imgs[0][0]
    raw = pdf.extract_image(xref)
    im = Image.open(io.BytesIO(raw["image"]))
    if im.mode == "P":  # indexed palette: gray-valued palette on some pages
        im = im.convert("RGB")
    arr = np.asarray(im)
    if arr.ndim == 3:
        if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2])):
            raise ValueError("colour page image; gray expected")
        arr = arr[..., 0]
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = arr.shape
    rect = page.get_image_rects(xref)[0]
    sx, sy = w / rect.width, h / rect.height
    words = [
        Word(t, (x0 - rect.x0) * sx, (y0 - rect.y0) * sy, (x1 - rect.x0) * sx, (y1 - rect.y0) * sy, b, l, n)
        for (x0, y0, x1, y1, t, b, l, n) in page.get_text("words")
    ]
    return Page(path.stem, pno, arr, words)
