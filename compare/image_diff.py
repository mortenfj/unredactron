"""Image-level release comparison (roadmap 0.3 item 1, image side).

Given two PDFs of the same document from different releases:
  1. take each page's native embedded image byte-for-byte (PyMuPDF extract_image,
     no rasterising, no resampling of the source);
  2. register copy B onto copy A (similarity transform: scale, rotation, shift),
     ORB features + RANSAC, refined with ECC;
  3. detect solid redaction bars in both;
  4. report bars present in only one copy, with how dark the other copy is there.

A bar in only one copy means the other copy shows what is under it. By default no
crops are written (victim-protection policy: purpose must be classified first); use
--crops DIR to save the revealed regions for review.

Run:  uv run python -m compare.image_diff A.pdf B.pdf [--crops DIR]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf


# ----------------------------------------------------------------------------- images

def page_images(pdf: str | Path) -> list[np.ndarray]:
    """Largest embedded image of each page, decoded to 8-bit gray, no resampling."""
    doc = pymupdf.open(str(pdf))
    out = []
    for page in doc:
        imgs = page.get_images(full=True)
        if not imgs:
            out.append(None)
            continue
        xref = max(imgs, key=lambda t: t[2] * t[3])[0]
        info = doc.extract_image(xref)
        arr = cv2.imdecode(np.frombuffer(info["image"], np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:  # e.g. JBIG2 / raw: fall back to pixmap of the image xref (still native size)
            pix = pymupdf.Pixmap(doc, xref)
            if pix.n - pix.alpha > 1:
                pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
            arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[..., 0]
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY if arr.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
        if arr.dtype != np.uint8:
            arr = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        out.append(arr)
    return out


# ----------------------------------------------------------------------------- bars

@dataclass
class Bar:
    x: int
    y: int
    w: int
    h: int
    fill: float

    def box(self):
        return self.x, self.y, self.x + self.w, self.y + self.h


def detect_bars(img: np.ndarray, dark: int = 60, min_h: int = 6, min_w: int = 12,
                min_fill: float = 0.85, max_h_frac: float = 0.25) -> list[Bar]:
    """Solid dark rectangles. Sizes in native pixels (corpus pages are 96 DPI)."""
    mask = (img < dark).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    bars = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < min_h or w < min_w or h > max_h_frac * img.shape[0]:
            continue
        fill = area / float(w * h)
        if fill < min_fill:
            continue
        if w < 1.2 * h and area < 400:  # small squares: bullets, dots
            continue
        bars.append(Bar(int(x), int(y), int(w), int(h), round(fill, 3)))
    return bars


# ----------------------------------------------------------------------------- registration

def register(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2x3 matrix M mapping B pixel coords into A's frame (similarity transform)."""
    orb = cv2.ORB_create(6000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    M = None
    if da is not None and db is not None and len(ka) > 10 and len(kb) > 10:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        m = sorted(matcher.match(db, da), key=lambda x: x.distance)[:2000]
        if len(m) >= 10:
            src = np.float32([kb[x.queryIdx].pt for x in m])
            dst = np.float32([ka[x.trainIdx].pt for x in m])
            M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                                 maxIters=5000, confidence=0.999)
    if M is None:  # fall back to plain size ratio
        s = a.shape[1] / b.shape[1]
        M = np.float32([[s, 0, 0], [0, s, 0]])
    # ECC refinement (on inverted images so text, not background, drives it)
    try:
        warp = cv2.invertAffineTransform(M).astype(np.float32)  # ECC wants A->B for warping B
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
        ia = cv2.GaussianBlur(255 - a, (5, 5), 0).astype(np.float32)
        ib = cv2.GaussianBlur(255 - b, (5, 5), 0).astype(np.float32)
        _, warp = cv2.findTransformECC(ia, ib, warp, cv2.MOTION_AFFINE, crit, None, 5)
        M = cv2.invertAffineTransform(warp)
    except cv2.error:
        pass
    return M.astype(np.float32)


def warp_to(a: np.ndarray, b: np.ndarray, M: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(b, M, (a.shape[1], a.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


# ----------------------------------------------------------------------------- diff

def _dark_frac(img: np.ndarray, box, dark: int = 60) -> float:
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    roi = img[y0:y1, x0:x1]
    return float((roi < dark).mean()) if roi.size else 1.0


def _new_bar_regions(img: np.ndarray, other: np.ndarray, dark: int = 60, min_h: int = 6, min_w: int = 12):
    """Parts of img's bars where the other copy is not solid black.

    Working on masks rather than whole bars matters: a new bar that touches a bar
    present in both copies merges with it into one component."""
    mask = np.zeros(img.shape, np.uint8)
    for bar in detect_bars(img, dark=dark):
        x0, y0, x1, y1 = bar.box()
        mask[y0:y1, x0:x1] = 1
    solid_other = cv2.morphologyEx((other < dark).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    new = mask & (1 - solid_other)
    new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # misregistration slivers
    n, _, stats, _ = cv2.connectedComponentsWithStats(new, 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w >= min_w and h >= min_h and area >= 0.5 * w * h:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return boxes


def diff_pages(a: np.ndarray, b: np.ndarray, M: np.ndarray | None = None, max_other_dark: float = 0.5):
    """Bars present in only one copy. Boxes are in A's pixel frame."""
    M = register(a, b) if M is None else M
    bw = warp_to(a, b, M)
    found = []
    for side, img, other in (("a", a, bw), ("b", bw, a)):
        for box in _new_bar_regions(img, other):
            f = _dark_frac(other, box)
            if f < max_other_dark:
                found.append(dict(only_in=side, box=box, other_dark_frac=round(f, 3)))
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    return found, dict(scale=round(scale, 5), tx=round(float(M[0, 2]), 2), ty=round(float(M[1, 2]), 2)), bw


def diff_pdfs(pa: str | Path, pb: str | Path, crops: Path | None = None) -> list[dict]:
    ia, ib = page_images(pa), page_images(pb)
    out = []
    for i, (a, b) in enumerate(zip(ia, ib)):
        if a is None or b is None:
            continue
        found, reg, bw = diff_pages(a, b)
        for k, f in enumerate(found):
            f.update(page=i, **reg)
            if crops:
                crops.mkdir(parents=True, exist_ok=True)
                src = bw if f["only_in"] == "a" else a  # the copy WITHOUT the bar
                x0, y0, x1, y1 = f["box"]
                pad = 4
                cv2.imwrite(str(crops / f"p{i:03d}_{k:02d}_only_{f['only_in']}.png"),
                            src[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad])
            out.append(f)
    if len(ia) != len(ib):
        out.append(dict(note=f"page count differs: {len(ia)} vs {len(ib)}; compared first {min(len(ia), len(ib))}"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--crops", type=Path, default=None)
    args = ap.parse_args()
    for f in diff_pdfs(args.a, args.b, args.crops):
        print(json.dumps(f))


if __name__ == "__main__":
    main()
