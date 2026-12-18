"""Tests for compare/: image-level bar diff on a synthetic pair, text aligner, purpose rules."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from compare.image_diff import detect_bars, diff_pages, diff_pdfs, page_images
from compare.purpose import NON_VICTIM_LIKELY, STAFF_PRIVACY, UNCERTAIN, VICTIM_LIKELY, classify
from compare.text_diff import candidates

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "files" / "EFTA00037366.pdf"


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / float((ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter)


@pytest.fixture(scope="module")
def page():
    if not SAMPLE.exists():
        pytest.skip("sample PDF missing")
    img = page_images(SAMPLE)[0]
    assert img.shape == (1056, 816)
    return img


def _text_rows(img):
    """y-ranges of text lines (rows with ink) to put synthetic bars over real text."""
    ink = (img < 128).sum(axis=1)
    rows, start = [], None
    for y, v in enumerate(ink):
        if v > 3 and start is None:
            start = y
        elif v <= 3 and start is not None:
            if y - start >= 8:
                rows.append((start, y))
            start = None
    return rows


def _synthetic(img, scale=1.06, shift=(14, -9), n=3):
    """B = A with n extra bars over text lines, then scaled and shifted.
    Returns B and the true bar boxes in A's frame."""
    b = img.copy()
    rows = _text_rows(img)
    assert len(rows) >= 6
    existing = [bar.box() for bar in detect_bars(img)]
    truth = []
    for k, (y0, y1) in enumerate(rows[2::2]):
        if len(truth) == n:
            break
        x0, x1 = 120 + 40 * len(truth), 260 + 40 * len(truth)
        # keep synthetic bars off the release's own bars (those are in both copies)
        if any(not (ex1 < x0 - 3 or ex0 > x1 + 3 or ey1 < y0 - 4 or ey0 > y1 + 4) for ex0, ey0, ex1, ey1 in existing):
            continue
        cv2.rectangle(b, (x0, y0 - 1), (x1, y1 + 1), 0, -1)
        truth.append((x0, y0 - 1, x1 + 1, y1 + 2))
    h, w = b.shape
    M = np.float32([[scale, 0, shift[0]], [0, scale, shift[1]]])
    bs = cv2.warpAffine(b, M, (int(w * scale) + 20, int(h * scale) + 20),
                        flags=cv2.INTER_LINEAR, borderValue=255)
    return bs, truth


def test_bars_only_in_one_copy_found_after_scale_and_shift(page):
    existing = detect_bars(page)  # real bars already in the release: present in both copies
    b, truth = _synthetic(page)
    found, reg, _ = diff_pages(page, b)
    assert abs(reg["scale"] - 1 / 1.06) < 0.01, reg
    only_b = [f for f in found if f["only_in"] == "b"]
    for t in truth:
        assert any(_iou(t, f["box"]) > 0.6 for f in only_b), (t, only_b)
    # no false positives: nothing reported only in A, and no extra B-only bars
    assert not [f for f in found if f["only_in"] == "a"], found
    assert len(only_b) == len(truth), (only_b, existing)


def test_bars_in_both_copies_are_not_reported(page):
    a = page.copy()
    cv2.rectangle(a, (300, 500), (420, 514), 0, -1)
    b = a.copy()
    found, _, _ = diff_pages(a, b)
    assert found == []


def test_bar_only_in_a(page, tmp_path):
    a = page.copy()
    rows = _text_rows(page)
    y0, y1 = rows[4]
    cv2.rectangle(a, (100, y0 - 1), (300, y1 + 1), 0, -1)
    b = cv2.resize(page, None, fx=0.9, fy=0.9, interpolation=cv2.INTER_AREA)
    found, _, _ = diff_pages(a, b)
    assert len([f for f in found if f["only_in"] == "a"]) == 1
    assert not [f for f in found if f["only_in"] == "b"]


def test_diff_pdfs_roundtrip(page, tmp_path):
    b, truth = _synthetic(page, scale=1.0, shift=(5, 3), n=2)
    pdfs = []
    for name, img in (("a", page), ("b", b)):
        ok, png = cv2.imencode(".png", img)
        doc = pymupdf.open()
        p = doc.new_page(width=612, height=792)
        p.insert_image(p.rect, stream=png.tobytes())
        path = tmp_path / f"{name}.pdf"
        doc.save(path)
        pdfs.append(path)
    res = [r for r in diff_pdfs(*pdfs) if "box" in r]
    assert len([r for r in res if r["only_in"] == "b"]) == 2


def test_text_candidates_marker_vs_words():
    a = "Meeting with <empty> on Tuesday at the office about the contract renewal terms."
    b = "Meeting with John Smith on Tuesday at the office about the contract renewal terms."
    c = list(candidates(a, b))
    assert len(c) == 1 and c[0]["redacted_side"] == "a" and c[0]["span"] == "John Smith"
    assert c[0]["anchors_before"] == 2 and c[0]["anchors_after"] >= 3


def test_purpose_rules():
    # one structural signal alone is not enough
    assert classify("x", "From:", "Sent: Monday", "Subject: board meeting invoice")[0] == UNCERTAIN
    # a nearby business word alone is not enough
    assert classify("x", "the invoice for", "was paid", "")[0] == UNCERTAIN
    # header role in business correspondence + title/organisation
    assert classify("x", "From:", "Managing Director, Example Capital LLC", "Subject: board meeting invoice")[0] == NON_VICTIM_LIKELY
    assert classify("x", "spoke with the victim", "yesterday", "")[0] == VICTIM_LIKELY
    assert classify("x", "From:", "", "interview of Jane Doe 3, age 15")[0] == VICTIM_LIKELY
    assert classify("a.b@fbi.gov", "Cc:", "", "status update")[0] == STAFF_PRIVACY
    assert classify("x", "Special Agent", "FBI New York", "status update")[0] == STAFF_PRIVACY


def test_vol8_hard_rule():
    from compare.purpose import excluded_pair, forced_victim
    from compare.text_diff import compare_pair

    assert excluded_pair("VOL00008-2", "VOL00008-OFFICIAL-DOJ-LATEST")
    assert excluded_pair("VOL00008", "VOL00008-OFFICIAL-DOJ-LATEST")
    assert not excluded_pair("VOL00009", "original")
    assert forced_victim("VOL00008-2") and not forced_victim("VOL00009")
    assert forced_victim("DOJ-COURT", "VOL00008-OFFICIAL-DOJ-LATEST")
    pair = dict(id_a="x", id_b="y", batch_a="VOL00008-2", batch_b="VOL00008-OFFICIAL-DOJ-LATEST",
                same_size=False, jaccard=0.9, pair_source="t")
    texts = {"x": "Meeting with John Smith on Tuesday at the office", "y": "Meeting with <empty> on Tuesday at the office"}
    assert compare_pair(pair, texts, {}) == []
