"""Leak check (roadmap 0.3, first bullet).

For one PDF, look for redacted content that is still present somewhere:

* ocr_in_bar        text-layer words whose box lies (mostly) inside a bar
* visible_text      text drawn in a visible render mode (not just the OCR layer)
* vector_overlay    vector drawings / extra images on top of the page raster
                    (an overlay redaction can simply be removed)
* annotations       annots / links / form widgets
* metadata          Info dict, XMP, embedded files, outlines, JavaScript
* orphan_objects    image / content streams not referenced by any page
* revisions         earlier incremental-save revisions whose page content
                    differs from the final one (pixels under bars changed)

The report contains leaked text verbatim. It is written under data/ (gitignored)
and must not be shared: some redactions protect victims.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pymupdf

from .bars import Bar
from .pdf import PageData, _decode, to_gray

WORD_IN_BAR_HFRAC = 0.5  # >= half of the word's width inside the bar's x-range
WORD_IN_BAR_VFRAC = 0.6  # and vertically overlapping (of the smaller height)


BAR_OCR_GLYPHS = set("IMNWHmnwil1|!=-_~<>aeE.,:;'\"")


def _classify(text: str) -> str:
    alnum = sum(ch.isalnum() for ch in text)
    if alnum < 2:
        return "ocr_noise_in_bar"
    if sum(ch in BAR_OCR_GLYPHS for ch in text) >= 0.8 * len(text):
        return "ocr_bar_artifact"  # OCR reading the black bar itself (e.g. 'IMINIa')
    return "ocr_text_in_bar"  # needs manual review


def ocr_words_in_bars(page: PageData, bars: list[Bar]) -> list[dict]:
    """Text-layer words lying inside a bar's dark rectangles (not just its bbox)."""
    out = []
    for w in page.words:
        ww, wh = max(w.x1 - w.x0, 1e-6), max(w.y1 - w.y0, 1e-6)
        for b in bars:
            best = (0.0, 0.0)
            for (px0, px1, py0, py1) in (b.parts or [[b.x, b.x + b.w, b.y, b.y + b.h]]):
                hx = min(w.x1, px1) - max(w.x0, px0)
                vy = min(w.y1, py1) - max(w.y0, py0)
                if hx > 0 and vy > 0:
                    # vertical: fraction of the smaller of word / part height
                    vf = vy / min(wh, py1 - py0)
                    if vf >= WORD_IN_BAR_VFRAC:
                        best = (best[0] + hx / ww, max(best[1], vf))
            hf, vf = best
            if hf >= WORD_IN_BAR_HFRAC:
                out.append({
                    "page": page.page_no, "bar": b.idx, "word_idx": w.idx,
                    "text": w.text, "kind": _classify(w.text),
                    "h_frac": round(min(hf, 1.0), 3), "v_frac": round(vf, 3),
                    "word_px": [round(v, 2) for v in (w.x0, w.y0, w.x1, w.y1)],
                })
    return out


def _page_structure(doc: pymupdf.Document, pno: int) -> dict:
    page = doc[pno]
    visible = 0
    invisible = 0
    bates = []
    for span in page.get_texttrace():
        n = len(span.get("chars", ()))
        if span.get("type") == 3:
            invisible += n
            continue
        t = "".join(chr(c[0]) for c in span.get("chars", ()))
        if re.fullmatch(r"\s*EFTA\d{8}\s*", t):
            bates.append(t.strip())  # Bates stamp added in the release revision
        else:
            visible += n
    drawings = page.get_drawings()
    imgs = page.get_images(full=True)
    return {
        "page": pno,
        "visible_text_chars": visible,  # excluding Bates stamp
        "bates": bates,
        "invisible_text_chars": invisible,
        "n_drawings": len(drawings),
        "white_fill_only": all(d.get("fill") == (1.0, 1.0, 1.0) and d.get("color") is None
                               for d in drawings),
        "drawing_rects": [list(map(lambda v: round(v, 2), d["rect"])) for d in drawings[:50]],
        "n_images": len(imgs),
        "annots": [{"type": a.type[1], "rect": list(a.rect), "content": a.info.get("content", "")}
                   for a in page.annots()],
        "links": len(page.get_links()),
        "widgets": len(list(page.widgets())),
    }


def _doc_metadata(doc: pymupdf.Document) -> dict:
    meta = {k: v for k, v in (doc.metadata or {}).items() if v and k not in ("format",)}
    xmp = doc.get_xml_metadata() or ""
    js = []
    for x in range(1, doc.xref_length()):
        try:
            obj = doc.xref_object(x, compressed=True)
        except Exception:
            continue
        if "/JavaScript" in obj or "/JS" in obj:
            js.append(x)
    return {
        "info": meta,
        "xmp_len": len(xmp),
        "xmp": xmp[:4000],
        "embedded_files": doc.embfile_names(),
        "toc": doc.get_toc(),
        "javascript_xrefs": js,
    }


def _orphans(doc: pymupdf.Document) -> list[dict]:
    """Stream objects that nothing references (dead content left in the file)."""
    referenced = set()
    for x in range(1, doc.xref_length()):
        try:
            obj = doc.xref_object(x, compressed=True)
        except Exception:
            continue
        referenced.update(int(m) for m in re.findall(r"(\d+) 0 R", obj))
    try:
        referenced.update(int(m) for m in re.findall(r"(\d+) 0 R", doc.pdf_trailer(compressed=True)))
    except Exception:
        pass
    out = []
    for x in range(1, doc.xref_length()):
        try:
            if not doc.xref_is_stream(x) or x in referenced:
                continue
            obj = doc.xref_object(x, compressed=True)
        except Exception:
            continue
        typ = doc.xref_get_key(x, "Type")[1]
        if typ in ("/XRef", "/ObjStm"):
            continue
        sub = doc.xref_get_key(x, "Subtype")[1]
        try:
            data = doc.xref_stream(x) or b""
        except Exception:
            data = b""
        entry = {"xref": x, "type": typ, "subtype": sub, "obj": obj[:200], "len": len(data)}
        if "/Width" in obj and "/Height" in obj:
            w = int(doc.xref_get_key(x, "Width")[1] or 0)
            h = int(doc.xref_get_key(x, "Height")[1] or 0)
            entry["size"] = [w, h]
            entry["kind"] = "orphan_image" if w * h > 16 else "orphan_tiny_image"
        elif b"BT" in data and b"ET" in data:
            entry["kind"] = "orphan_text_stream"
        else:
            entry["kind"] = "orphan_stream"
        out.append(entry)
    return out


def _revision_prefixes(raw: bytes) -> list[int]:
    ends = []
    for m in re.finditer(rb"%%EOF", raw):
        e = m.end()
        while e < len(raw) and raw[e:e + 1] in b"\r\n":
            e += 1
        ends.append(e)
    return ends


def _page_fingerprints(doc: pymupdf.Document) -> list[dict]:
    fps = []
    for p in doc:
        imgs = p.get_images(full=True)
        h_img = None
        if imgs:
            try:
                h_img = hashlib.sha256(doc.xref_stream_raw(imgs[0][0])).hexdigest()
            except Exception:
                h_img = "unreadable"
        txt = p.get_text("text")
        fps.append({"img": h_img, "img_xref": imgs[0][0] if imgs else None,
                    "text_sha": hashlib.sha256(txt.encode()).hexdigest(),
                    "text_len": len(txt)})
    return fps


def _objects(doc: pymupdf.Document) -> dict[int, str]:
    objs = {}
    for x in range(1, doc.xref_length()):
        try:
            o = doc.xref_object(x, compressed=True)
            s = doc.xref_stream_raw(x) if doc.xref_is_stream(x) else b""
        except Exception:
            continue
        objs[x] = hashlib.sha256(o.encode() + (s or b"")).hexdigest()
    return objs


def check_revisions(path: str, final_pages: list[PageData], final_bars: list[list[Bar]]) -> dict:
    raw = Path(path).read_bytes()
    ends = _revision_prefixes(raw)
    out = {"n_eof_markers": len(ends), "revisions": []}
    final = pymupdf.open(path)
    final_fp = _page_fingerprints(final)
    final_objs = _objects(final)
    prev_objs = None
    for r, e in enumerate(ends):
        rev = {"rev": r, "byte_end": e, "is_final": e >= len(raw.rstrip(b"\r\n"))}
        try:
            d = pymupdf.open(stream=raw[:e], filetype="pdf")
            rev["opens"] = True
            rev["repaired"] = bool(getattr(d, "is_repaired", False))
            rev["page_count"] = d.page_count
        except Exception as ex:  # noqa: BLE001
            rev["opens"] = False
            rev["error"] = str(ex)[:200]
            out["revisions"].append(rev)
            continue
        objs = _objects(d)
        base = prev_objs if prev_objs is not None else {}
        rev["objects_added"] = sorted(set(objs) - set(base))[:200] if prev_objs is not None else None
        rev["objects_changed"] = sorted(x for x in objs if x in base and base[x] != objs[x])[:200]
        rev["n_objects"] = len(objs)
        prev_objs = objs
        fp = _page_fingerprints(d)
        diffs = []
        for pno, (a, b) in enumerate(zip(fp, final_fp)):
            if a == b:
                continue
            dd = {"page": pno, "img_differs": a["img"] != b["img"],
                  "text_differs": a["text_sha"] != b["text_sha"],
                  "text_len_rev": a["text_len"], "text_len_final": b["text_len"]}
            if a["img"] != b["img"] and a["img_xref"]:
                try:
                    old = to_gray(_decode(d.extract_image(a["img_xref"]))[0])
                    new = final_pages[pno].gray
                    if old.shape == new.shape:
                        changed = np.abs(old.astype(int) - new.astype(int)) > 30
                        dd["changed_px"] = int(changed.sum())
                        dd["bars_with_changed_px"] = [
                            bb.idx for bb in final_bars[pno]
                            if changed[bb.y:bb.y + bb.h, bb.x:bb.x + bb.w].any()]
                    else:
                        dd["shape_rev"] = list(old.shape)
                except Exception as ex:  # noqa: BLE001
                    dd["error"] = str(ex)[:200]
            diffs.append(dd)
        rev["page_diffs_vs_final"] = diffs
        if len(fp) != len(final_fp):
            rev["page_count_differs"] = True
        d.close()
        out["revisions"].append(rev)
    out["final_objects"] = len(final_objs)
    final.close()
    return out


def leak_report(path: str, doc_sha: str, pages: list[PageData], bars: list[list[Bar]]) -> dict:
    doc = pymupdf.open(path)
    rep = {
        "file": str(path), "sha256": doc_sha,
        "WARNING": "may contain text protecting victims; do not share",
        "ocr_words_in_bars": [],
        "pages": [],
    }
    for pg, bs in zip(pages, bars):
        rep["ocr_words_in_bars"].extend(ocr_words_in_bars(pg, bs))
        rep["pages"].append(_page_structure(doc, pg.page_no))
    rep["metadata"] = _doc_metadata(doc)
    rep["orphan_objects"] = _orphans(doc)
    doc.close()
    rep["revisions"] = check_revisions(path, pages, bars)

    # summary (counts only)
    s = {
        "n_bars": sum(len(b) for b in bars),
        "ocr_text_in_bar": sum(1 for w in rep["ocr_words_in_bars"] if w["kind"] == "ocr_text_in_bar"),
        "ocr_noise_in_bar": sum(1 for w in rep["ocr_words_in_bars"] if w["kind"] == "ocr_noise_in_bar"),
        "ocr_bar_artifact": sum(1 for w in rep["ocr_words_in_bars"] if w["kind"] == "ocr_bar_artifact"),
        "bars_with_ocr_text": len({(w["page"], w["bar"]) for w in rep["ocr_words_in_bars"]
                                   if w["kind"] == "ocr_text_in_bar"}),
        "pages_with_visible_text": sum(1 for p in rep["pages"] if p["visible_text_chars"]),
        "pages_with_drawings": sum(1 for p in rep["pages"] if p["n_drawings"]),
        "pages_with_nonwhite_drawings": sum(1 for p in rep["pages"]
                                            if p["n_drawings"] and not p["white_fill_only"]),
        "pages_with_extra_images": sum(1 for p in rep["pages"] if p["n_images"] > 1),
        "annotations": sum(len(p["annots"]) for p in rep["pages"]),
        "links": sum(p["links"] for p in rep["pages"]),
        "widgets": sum(p["widgets"] for p in rep["pages"]),
        "metadata_fields": len(rep["metadata"]["info"]),
        "xmp_len": rep["metadata"]["xmp_len"],
        "embedded_files": len(rep["metadata"]["embedded_files"]),
        "javascript": len(rep["metadata"]["javascript_xrefs"]),
        "orphan_images": sum(1 for o in rep["orphan_objects"] if o["kind"] == "orphan_image"),
        "orphan_text_streams": sum(1 for o in rep["orphan_objects"] if o["kind"] == "orphan_text_stream"),
        "orphan_tiny_images": sum(1 for o in rep["orphan_objects"] if o["kind"] == "orphan_tiny_image"),
        "orphan_other": sum(1 for o in rep["orphan_objects"] if o["kind"] == "orphan_stream"),
        "revisions": len(rep["revisions"]["revisions"]),
        "earlier_revisions_with_page_diffs": sum(
            1 for r in rep["revisions"]["revisions"]
            if not r.get("is_final") and r.get("page_diffs_vs_final")),
        "earlier_revision_bars_changed": sorted({
            (d["page"], b) for r in rep["revisions"]["revisions"] if not r.get("is_final")
            for d in r.get("page_diffs_vs_final", []) for b in d.get("bars_with_changed_px", [])}),
    }
    rep["summary"] = s
    return rep


def write_report(rep: dict, out_dir: str | Path, docname: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"leaks_{docname}.json"
    p.write_text(json.dumps(rep, indent=1, default=str))
    return p
