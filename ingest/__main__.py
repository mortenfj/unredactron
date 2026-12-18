"""CLI: uv run python -m ingest files/*.pdf [--force] [--db PATH] [--no-debug]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import db as dbm
from .bars import Bar, page_bars
from .leaks import leak_report, write_report
from .pdf import PageData, load_pdf, sha256_file


def overlay(page: PageData, bars: list[Bar], out: Path) -> None:
    """Native image (no resampling) with words (blue), lines (green), bars (red/orange)."""
    img = cv2.cvtColor(page.gray, cv2.COLOR_GRAY2BGR)
    # tint bars instead of outlining over their AA edges
    for b in bars:
        color = (0, 0, 255) if b.line_id is not None else (0, 140, 255)
        sub = img[b.y:b.y + b.h, b.x:b.x + b.w]
        sub[:] = (0.4 * sub + 0.6 * np.array(color)).astype(np.uint8)
        cv2.putText(img, str(b.idx), (b.x + 2, b.y + b.h - 3), cv2.FONT_HERSHEY_PLAIN, 0.8,
                    (255, 255, 255), 1)
    for ln in page.lines:
        cv2.rectangle(img, (int(ln.x0) - 2, int(ln.y0)), (int(ln.x1) + 2, int(ln.y1)), (0, 160, 0), 1)
    for w in page.words:
        cv2.rectangle(img, (int(round(w.x0)), int(round(w.y0))), (int(round(w.x1)), int(round(w.y1))),
                      (255, 120, 0), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def ingest_file(con, path: str, force: bool = False, debug: bool = True,
                data_dir: Path = Path("data")) -> dict:
    sha = sha256_file(path)
    name = Path(path).stem
    if not force and dbm.is_current(con, sha):
        return {"file": path, "skipped": True}
    pages = list(load_pdf(path))
    bars = [page_bars(p) for p in pages]
    dbm.store(con, sha, path, Path(path).stat().st_size, pages, bars)
    rep = leak_report(path, sha, pages, bars)
    write_report(rep, data_dir / "reports", name)
    if debug:
        for p, bs in zip(pages, bars):
            overlay(p, bs, data_dir / "debug" / f"{name}_p{p.page_no + 1}.png")
    nb = sum(len(b) for b in bars)
    on_line = sum(1 for bs in bars for b in bs if b.line_id is not None)
    return {"file": path, "pages": len(pages), "bars": nb, "on_line": on_line,
            "standalone": nb - on_line, "leaks": rep["summary"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ingest")
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--db", default=str(dbm.DEFAULT_DB))
    ap.add_argument("--force", action="store_true", help="re-ingest even if up to date")
    ap.add_argument("--no-debug", action="store_true", help="skip debug overlays")
    a = ap.parse_args(argv)
    con = dbm.connect(a.db)
    for p in a.pdfs:
        try:
            r = ingest_file(con, p, force=a.force, debug=not a.no_debug)
        except Exception as ex:  # noqa: BLE001
            print(f"{p}: ERROR {ex}", file=sys.stderr)
            continue
        if r.get("skipped"):
            print(f"{p}: up to date, skipped")
        else:
            s = r["leaks"]
            print(f"{p}: {r['pages']} pages, {r['bars']} bars "
                  f"({r['on_line']} on text lines, {r['standalone']} standalone); "
                  f"OCR words in bars: {s['ocr_text_in_bar']} text-like / {s['ocr_bar_artifact']} bar-artifact / {s['ocr_noise_in_bar']} noise; "
                  f"revisions: {s['revisions']} (earlier w/ page diffs: "
                  f"{s['earlier_revisions_with_page_diffs']})")
    con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
