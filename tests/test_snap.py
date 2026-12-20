import numpy as np
from PIL import Image, ImageDraw

from viewer import overlay, snap


def _page(text, font, pen, base, bar, ss=4):
    """Unhinted page render (like a PDF rasteriser): draw at ss x, box-downsample."""
    big = font.font_variant(size=font.size * ss)
    im = Image.new("L", (300 * ss, 80 * ss), 255)
    ImageDraw.Draw(im).text((pen * ss, base * ss), text, font=big, fill=0, anchor="ls")
    g = np.asarray(im, np.float64).reshape(80, ss, 300, ss).mean(axis=(1, 3)).round().astype(np.uint8)
    x, y, w, h = bar
    g[y:y + h, x:x + w] = 0                     # the bar hides all but the glyph tips outside it
    return g


def test_snap_recovers_true_offset_from_edge_ink(monkeypatch):
    font = overlay._font("times", 20.0)
    if font is None:
        return
    text = "Sample (Qjy)"
    true_pen, base = 61.5, 50.0
    l, t, r, b = font.getbbox(text, anchor="ls")
    bar = (int(true_pen + l) + 1, int(base + t) + 2, int(r - l) - 1, int(b - t) - 4)   # tips stick out
    g = _page(text, font, true_pen, base, bar)
    monkeypatch.setattr(snap.data, "_gray", lambda con, sha, p: g)
    monkeypatch.setattr(snap.data, "_bar_rows", lambda con, sha, p: [])
    bard = {"x": bar[0], "y": bar[1], "w": bar[2], "h": bar[3], "bg": 255.0}
    out = snap.snap(None, "s", 0, bard, font, text, true_pen - 1.25, base + 0.75, slack=2.0)
    assert out["edge_ink"] > snap.MIN_EDGE_INK
    assert abs(out["dx"] - 1.25) <= 0.25 and abs(out["dy"] + 0.75) <= 0.25
    assert out["sse_after"] < out["sse_before"]


def test_snap_reports_nothing_without_edge_ink(monkeypatch):
    font = overlay._font("times", 20.0)
    if font is None:
        return
    g = np.full((80, 300), 255, np.uint8)
    g[30:55, 60:200] = 0
    monkeypatch.setattr(snap.data, "_gray", lambda con, sha, p: g)
    monkeypatch.setattr(snap.data, "_bar_rows", lambda con, sha, p: [])
    out = snap.snap(None, "s", 0, {"x": 60, "y": 30, "w": 140, "h": 25, "bg": 255.0}, font, "Sample", 62, 50, 0.75)
    assert out["dx"] == 0 and out["dy"] == 0 and "no edge ink" in out["note"]
