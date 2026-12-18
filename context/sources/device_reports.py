"""Calendar items, call logs and contacts from forensic device-extraction reports in
the corpus (reports with a "Case Data" menu: Calendar Items, Calls, Contacts, Messages,
Notes, Top Contacts, User Accounts; e.g. EFTA00513855). reliability=ocr_parsed.

Two parsers:
  * layout (preferred): rows rebuilt from the PDF's OCR word boxes and page raster
    (context.sources.device_layout; needs the PDF in corpus/pdfs/, cached in
    data/context/device_layout_rows.parquet). Covers all three jmail text layouts,
    including the "loose OCR" pages, and reads contacts.
  * text (fallback for reports whose PDF is not available): the jmail extracted_text
    comes as 1. markdown tables, 2. HTML tables, 3. loose OCR dumps where each column
    is a separate block. Layouts 1 and 2 are parsed; 3 is skipped.

Each "Case Data: <section> (a-b of N)" report page is taken from one document only
(the same page is re-released in several documents), preferring the layout parse.

Calendar rows: ts = Date (UTC), title = Summary, place = Location. People come only
from name mentions in the summary (known multi-token person keys passed in by the
caller), role 'mentioned'; a redaction bar in the summary is a redacted mention.
Call rows: ts = Date (UTC), people = Contacts cell name (the number in brackets is
dropped), title = service/direction/type/status/duration.
Contact rows (kind 'contact'): one per address-book/Skype/recents entry; person =
First/Middle/Last (or Name); ts is None (precision 'none'), the record's creation
and modification dates are kept in ts_raw. Redacted names are redacted markers.
Subscribed holiday calendars (Easter, Ramadan, ...) are dropped.
"""

from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd

from ._names import name_key, parse_participant
from ._schema import finalize
from ._texts import connect_texts

SECTION_RE = re.compile(r"Case Data:\s*(Calendar Items|Calls|Contacts|Messages|Notes|Top Contacts|User Accounts)"
                        r"(?:\s*\((\d+)\s*-\s*(\d+)\s*of\s*(\d+)\))?", re.I)
MD_ROW_RE = re.compile(r"^\|(.*)\|\s*$", re.M)
HTML_ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.S | re.I)
HTML_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
DATE_RE = re.compile(r"((?:19|20)\d\d-[01]\d-[0-3]\d)(?:\s+([0-2]\d:[0-5]\d(?::[0-5]\d)?))?")
DEVICE_RE = re.compile(r"\b(NYC[O0]\d{5})\.aff4", re.I)
TAG_RE = re.compile(r"<[^>]+>")
DURATION_RE = re.compile(r"\b\d+\s*(minutes?|hours?|days?|weeks?)\b", re.I)
TIME_RE = re.compile(r"[0-2]\d:[0-5]\d(:[0-5]\d)?(\s*\(UTC\))?")
TZ_RE = re.compile(r"[A-Za-z]+/[A-Za-z_ ]+(/[A-Za-z_ ]+)?|GMT|UTC")
HOLIDAYS = re.compile(
    r"^(hanukkah|chanukah|lunar new year|holi|.*ramadan|palm sunday|good friday|tax day|passover|easter|"
    r"orthodox easter|eid al-(fitr|adha)|mother's day|father's day|memorial day|labor day|columbus day|"
    r"halloween|daylight saving time.*|election day|veterans day|thanksgiving|christmas.*|new year's.*|"
    r"martin luther king.*|presidents' day|valentine's day|st\.? patrick's day|independence day|"
    r"rosh hashanah|yom kippur|diwali|kwanzaa|juneteenth|groundhog day|earth day|cinco de mayo|"
    r"alarm notification|easter sunday|ashura|.*\bday$|flag day|ash wednesday|boxing day|indigenous peoples' day|.*\(observed\)|first day of .*|"
    r"beginning of .*|end of .*|.*equinox|.*solstice|new event)$", re.I)


def _sec_key(m) -> str | None:
    """'calendar items|9901-10000/12882' (same key as device_layout sections)."""
    if not m.group(2):
        return None
    return f"{m.group(1).lower()}|{m.group(2)}-{m.group(3)}/{m.group(4)}"


def _clean(cell: str) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", cell)).strip()


def _rows(text: str):
    """Yield (pos, section, cells) for every table row, in document order."""
    sections = [(m.start(), m.group(1).lower(), _sec_key(m)) for m in SECTION_RE.finditer(text)]
    rows = [(m.start(), [c.strip() for c in m.group(1).split("|")]) for m in MD_ROW_RE.finditer(text)]
    rows += [(m.start(), [_clean(c) for c in HTML_CELL_RE.findall(m.group(1))]) for m in HTML_ROW_RE.finditer(text)]
    rows.sort(key=lambda r: r[0])
    si = -1
    for pos, cells in rows:
        while si + 1 < len(sections) and sections[si + 1][0] <= pos:
            si += 1
        yield pos, (sections[si][1] if si >= 0 else None), cells, (sections[si][2] if si >= 0 else None)


def _date_idx(cells):
    for i, c in enumerate(cells):
        m = DATE_RE.search(c)
        if m:
            return i, m
    return None, None


def parse_report(doc_id: str, text: str, release_batch: str | None = None):
    """-> list of dicts (kind calendar/call) parsed from one report text."""
    dev = DEVICE_RE.search(text)
    device = ("NYC" + dev.group(1)[3:].upper().replace("O", "0")) if dev else None
    out = []
    for pos, section, cells, skey in _rows(text):
        if section not in ("calendar items", "calls"):
            continue
        cells = [c for c in cells if not re.fullmatch(r":?-{3,}:?", c)]
        i, m = _date_idx(cells)
        if i is None:
            continue
        day, tm = m.group(1), m.group(2)
        try:
            ts = pd.Timestamp(f"{day} {tm or '00:00:00'}")
        except ValueError:  # OCR'd impossible dates (2015-02-30)
            continue
        after = [c for c in cells[i + 1:]]
        before = [re.sub(r"^\[?\d+\]\s*", "", c) for c in cells[:i]]
        before = [c for c in before if c and not re.fullmatch(r"\[?\d+\]?", c)]
        if section == "calendar items":
            date_cell = cells[i]
            dur_m = DURATION_RE.search(date_cell)
            duration = dur_m.group(0) if dur_m else ""
            rest = []
            for c in after:
                if not duration and DURATION_RE.fullmatch(c):
                    duration = c
                elif TIME_RE.fullmatch(c):
                    if tm is None:
                        tm = c[:8].strip()
                        ts = pd.Timestamp(f"{day} {tm}")
                elif c and not TZ_RE.fullmatch(c) and not re.fullmatch(r"\(?UTC\)?|minutes?|hours?|days?|\[?\d+\]?", c, re.I):
                    rest.append(c)
            summary = rest[0] if rest else ""
            location = rest[1] if len(rest) > 1 else ""
            if not summary or HOLIDAYS.match(summary.strip()):
                continue
            place = location or None
            all_day = (tm in (None, "00:00:00", "00:00")) and "day" in duration.lower()
            out.append(dict(kind="calendar", ts=ts, ts_precision="day" if all_day else "exact",
                            ts_raw=_clean(cells[i]), title=summary, place=place, device=device,
                            contacts=[], duration=duration, section=skey))
        else:
            contacts = after[0] if after else ""
            duration = after[1] if len(after) > 1 else ""
            status = after[2] if len(after) > 2 else ""
            title = " ".join(x for x in before + [status, duration] if x)
            out.append(dict(kind="call", ts=ts, ts_precision="exact", ts_raw=_clean(cells[i]),
                            title=title, place=None, device=device,
                            contacts=[c.strip() for c in re.split(r"[;\n]", contacts) if c.strip()],
                            duration=duration, section=skey))
    for r in out:
        r["source_doc"], r["release_batch"] = doc_id, release_batch
    return out


def mention_people(text: str, vocab: set[str], max_n: int = 3) -> list[str]:
    """Known multi-token person keys occurring as whole-token n-grams in text."""
    k = name_key(text) or ""
    toks = k.replace("-", " ").split()
    found = []
    for n in range(max_n, 1, -1):
        for j in range(len(toks) - n + 1):
            g = " ".join(toks[j:j + n])
            if g in vocab and not any(g in f for f in found):
                found.append(g)
    return found


def coverage(con, with_layout: bool = False) -> pd.DataFrame:
    """Per document and section: rows declared by the '(a-b of N)' headers vs rows
    parsed by the text parser ('parsed'). With with_layout, adds the layout parse of
    the document's PDF ('layout', NaN without a PDF), contacts sections, and 'after'
    = layout where available, else text (what load() uses before page dedupe)."""
    base = _coverage_text(con)
    if not with_layout:
        return base
    from . import device_layout

    if not device_layout.CACHE_PATH.exists():
        return base
    cache = pd.read_parquet(device_layout.CACHE_PATH)
    st = cache[cache["kind"] == "_stat"].copy()
    st["section"] = st["cells"]
    lay = st.groupby(["doc_id", "section"]).agg(l_declared=("fy", "sum"), layout=("ordinal", "sum")).reset_index()
    lay = lay.rename(columns={"doc_id": "doc"})
    lay = lay[lay["section"].isin(["calendar items", "calls", "contacts"])]
    out = base.merge(lay, on=["doc", "section"], how="outer")
    out["declared"] = out["declared"].fillna(out["l_declared"]).astype(int)
    out["parsed"] = out["parsed"].fillna(0).astype(int)
    has_pdf = out["doc"].isin(set(cache["doc_id"]))
    out.loc[has_pdf, "layout"] = out.loc[has_pdf, "layout"].fillna(0)
    out["after"] = out["layout"].where(has_pdf, out["parsed"]).astype(int)
    return out.drop(columns=["l_declared"])


def _coverage_text(con) -> pd.DataFrame:
    """Per section page: rows declared by the '(a-b of N)' header vs rows parsed."""
    connect_texts(con)
    docs = con.execute("""SELECT id, extracted_text FROM source_texts
                          WHERE regexp_matches(extracted_text, '(?i)case data: (calendar items|calls) \\(')""").fetchall()
    recs = []
    for doc_id, text in docs:
        # Skip table-of-contents links ('<u>Case Data: Calls (1-100 of N)</u>').
        heads = [(m.start(), m) for m in SECTION_RE.finditer(text)
                 if m.group(2) and not text[max(0, m.start() - 12):m.start()].endswith("<u>")]
        parsed = defaultdict(int)
        for pos, section, cells, _ in _rows(text):
            if section in ("calendar items", "calls") and _date_idx(cells)[0] is not None:
                parsed[section] += 1
        declared = defaultdict(int)
        seen = set()
        for _, m in heads:
            key = (m.group(1).lower(), m.group(2))
            if key in seen or m.group(1).lower() not in ("calendar items", "calls"):
                continue
            seen.add(key)
            declared[key[0]] += int(m.group(3)) - int(m.group(2)) + 1
        for sec in declared:
            recs.append(dict(doc=doc_id, section=sec, declared=declared[sec], parsed=parsed[sec]))
    return pd.DataFrame(recs)


# ---------------------------------------------------------------------------- layout rows

LDATE_RE = re.compile(r"((?:19|20)\d\d)-([01]\d)-([0-3]\d)")
LTIME_RE = re.compile(r"([0-2]\d):([0-5]\d):([0-5]\d)")
OCR_DIGITS = str.maketrans({"O": "0", "o": "0", "D": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8", "°": ""})
ENCRYPTED_RE = re.compile(r"<?\s*Encr\s*y?\s*pted\s*Bl\s*ob\s*>?|<Encr|ypted|Blob>|mob>|tob>", re.I)
BAR = "█"


def parse_layout_date(cell: str) -> tuple[pd.Timestamp | None, str]:
    """Date cell text ('2018-07- 03 09:00:00 (UTC)') -> (ts, precision)."""
    t = re.sub(r"\s+", "", cell or "").translate(OCR_DIGITS)
    t = t.replace("(UTC)", " ").replace("UTC", " ")
    if BAR in t[:6]:  # the date itself is redacted
        return None, "none"
    m = LDATE_RE.search(t)
    if not m:
        return None, "none"
    day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    tm = LTIME_RE.search(t, m.end())
    try:
        if tm:
            return pd.Timestamp(f"{day} {tm.group(0)}"), "exact"
        return pd.Timestamp(day), "day"
    except ValueError:  # impossible dates (2015-02-30)
        return None, "none"


def _participant(cell: str) -> tuple[str, bool] | None:
    """Calls 'Contacts' cell -> (raw name, redacted) or None when no person is named
    ('Unknown', encrypted blobs, bare numbers). The number in brackets is dropped."""
    c = re.sub(r"\s+", " ", cell or "").strip()
    if not c:
        return None
    name, _, num = c.partition("(")
    name = name.strip()
    if BAR in name:
        return BAR, True
    if not name and BAR in num:  # no name, number redacted: identity hidden
        return BAR, True
    if ENCRYPTED_RE.search(name) or re.fullmatch(r"(?i)unknown|[+\d\s().-]*", name):
        return None
    return name, False


def layout_events(cache: pd.DataFrame, doc_meta: dict[str, str | None]) -> list[dict]:
    """Cached layout rows -> event dicts (same fields as parse_report, plus kind contact)."""
    import json

    out = []
    for r in cache.itertuples(index=False):
        c = json.loads(r.cells)
        base = dict(source_doc=r.doc_id, release_batch=doc_meta.get(r.doc_id), device=r.device,
                    section=r.section, ordinal=r.ordinal, place=None, contacts=[], mentions_redacted=0)
        if r.kind in ("calendar", "call"):
            ts, prec = parse_layout_date(c.get("date", ""))
            if ts is None and c.get("date_ocr") and BAR not in c.get("date", ""):
                ts, prec = parse_layout_date(c["date_ocr"])  # glyph reading failed: OCR layer
        if r.kind == "calendar":
            summary = re.sub(r"\s+", " ", c.get("summary", "")).strip()
            duration = c.get("duration", "").strip()
            if not summary or HOLIDAYS.match(summary.replace(BAR, "").strip(" -'")) and BAR not in summary:
                continue
            if prec == "exact" and ts is not None and ts.strftime("%H:%M:%S") == "00:00:00" and "day" in duration.lower():
                prec = "day"
            out.append(dict(base, kind="calendar", ts=ts, ts_precision=prec, ts_raw=c.get("date", ""),
                            title=summary, place=(c.get("location") or "").strip() or None, duration=duration,
                            mentions_redacted=summary.count(BAR) and 1))
        elif r.kind == "call":
            service = re.sub(r"^\s*(\[\S*\s*)+", "", c.get("service", "")).strip()
            # group calls list several 'Name (number), Name (number)' entries
            parts = [x for x in re.split(r"\)\s*[,;]\s*", c.get("contacts", "")) if x.strip()]
            ps = [p for p in (_participant(x) for x in parts) if p]
            title = " ".join(x for x in (service, c.get("direction", ""), c.get("type", ""), c.get("status", ""),
                                         c.get("duration", "")) if x and x.strip())
            out.append(dict(base, kind="call", ts=ts, ts_precision=prec, ts_raw=c.get("date", ""), title=title,
                            contacts=ps, duration=c.get("duration", "")))
        elif r.kind == "contact":
            name_parts, red = [], False
            for k in ("first", "middle", "last", "name", "display name", "nickname"):
                v = (c.get(k) or "").strip()
                if not v:
                    continue
                if BAR in v:
                    red = True
                    v = v.replace(BAR, "").strip()
                if v and k in ("name", "display name", "nickname") and name_parts:
                    continue  # First/Last already give the name
                if v:
                    name_parts.append(v)
            emails = [v for k, v in c.items() if k.startswith("email") and v and "@" in v and BAR not in v]
            if any(k.startswith("email") and BAR in (v or "") for k, v in c.items()):
                pass  # a redacted address is not a participant by itself
            stype = (c.get("sourcetype") or "").strip()
            created = c.get("creation date", "")
            modified = c.get("modification date", "")
            raw_ts = "; ".join(x for x in (f"created {created}" if created else "",
                                           f"modified {modified}" if modified else "") if x)
            contacts = []
            if name_parts:
                contacts.append((" ".join(name_parts) + (f" <{emails[0]}>" if emails else ""), red))
            elif red:
                contacts.append((BAR, True))
            elif emails:
                contacts.append((emails[0], False))
            out.append(dict(base, kind="contact", ts=None, ts_precision="none", ts_raw=raw_ts,
                            title=f"contact ({stype})" if stype else "contact", contacts=contacts, duration=""))
    return out


def _layout_cache(con, docs) -> pd.DataFrame:
    """Rows of the layout cache for `docs`; parses PDFs that are present but not cached yet."""
    from . import device_layout

    have = [d for d in docs if device_layout.pdf_path_for(d[1], d[2]) is not None]
    cache = device_layout.build_cache(have, verbose=False) if have else pd.DataFrame()
    if not len(cache):
        return pd.DataFrame(columns=["doc_id", "kind", "section", "ordinal", "device", "page", "fy", "cells", "stat"])
    return cache[cache["doc_id"].isin({d[0] for d in docs})]


def _best_docs(stats: pd.DataFrame) -> dict[tuple, str]:
    """(device, section) -> the one document whose parse of that report page is most complete."""
    st = stats.assign(gap=(stats["parsed"] - stats["declared"]).abs())
    st = st.sort_values(["gap", "parsed", "doc_id"], ascending=[True, False, True])
    return {k: g["doc_id"].iloc[0] for k, g in st.groupby(["device", "section"], dropna=False)}


def load(con, vocab: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    connect_texts(con)
    docs = con.execute("""SELECT id, original_filename, release_batch, extracted_text FROM source_texts
                          WHERE regexp_matches(extracted_text, '(?i)case data: (calendar items|calls|contacts)')
                          ORDER BY id""").fetchall()
    meta = {d[0]: d[2] for d in docs}
    cache = _layout_cache(con, [(d[0], d[1], d[2]) for d in docs])
    rows = cache[~cache["stat"]] if len(cache) else cache
    laid_out = set(cache["doc_id"]) if len(cache) else set()

    # One document per (device, report page): pick the most complete layout parse.
    recs = []
    if len(rows):
        dev = rows.groupby("doc_id")["device"].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else None)
        st = cache[cache["kind"] == "_stat"].assign(declared=lambda d: d["fy"], parsed=lambda d: d["ordinal"])
        st["device"] = st["doc_id"].map(dev)
        best = _best_docs(st)
        keep = rows.apply(lambda r: best.get((r["device"], r["section"])) == r["doc_id"], axis=1)
        recs = layout_events(rows[keep], meta)
    covered = {(r["device"], r["section"]) for r in recs}
    n_layout = len(recs)

    # Text fallback for documents without a usable PDF parse; skip report pages the
    # layout parse already covers.
    for doc_id, _, rb, text in docs:
        for r in parse_report(doc_id, text, rb):
            if (r["device"], r["section"]) in covered or (doc_id in laid_out and r["section"] is None):
                continue
            r["_text"] = True
            recs.append(r)
    if not recs:
        return finalize(pd.DataFrame(columns=["event_id"]), pd.DataFrame(columns=["event_id"]))
    df = pd.DataFrame(recs)
    df["_text"] = df.get("_text", False)
    df["_text"] = df["_text"].fillna(False).astype(bool)
    # Text-parsed pages re-released in several documents: dedupe text rows on content.
    ck = df["contacts"].map(lambda cs: "|".join(c if isinstance(c, str) else c[0] for c in cs))
    as_txt = df[["kind", "device", "ts", "title"]].apply(lambda s: s.map(lambda v: "" if v is None or v != v else str(v)))
    df["_k"] = as_txt.agg("|".join, axis=1) + "|" + ck
    df = pd.concat([df[~df["_text"]], df[df["_text"]].drop_duplicates("_k")], ignore_index=True)
    df["event_id"] = df["kind"] + ":" + df["source_doc"] + "#" + df.groupby(["kind", "source_doc"]).cumcount().astype(str)
    df["title"] = df["device"].fillna("?") + " | " + df["title"]
    people_rows = []
    for eid, kind, contacts, title, mred in zip(df["event_id"], df["kind"], df["contacts"], df["title"],
                                               df.get("mentions_redacted", pd.Series(0, index=df.index)).fillna(0)):
        for c in contacts:
            if isinstance(c, tuple):  # layout participant: (raw, redacted)
                raw, red = c
                if red and not raw.replace(BAR, "").strip():
                    people_rows.append((eid, "contact", BAR, None, None, True))
                    continue
                n, e, _ = parse_participant(raw)
                people_rows.append((eid, "contact", raw, n, e, bool(red)))
                continue
            if re.fullmatch(r"[()\s]*", c):  # '( )': name and number both redacted
                people_rows.append((eid, "contact", c, None, None, True))
                continue
            n, e, r = parse_participant(c)
            people_rows.append((eid, "contact", c, n, e, r))
        if kind == "calendar":
            if mred:
                people_rows.append((eid, "mentioned", BAR, None, None, True))
            if vocab:
                for g in mention_people(title.split(" | ", 1)[1], vocab):
                    people_rows.append((eid, "mentioned", g, g, None, False))
    people = pd.DataFrame(people_rows, columns=["event_id", "role", "raw", "name_key", "email_key", "redacted"])
    df["source_dataset"] = df["_text"].map({True: "documents_full:device_report",
                                            False: "corpus_pdf:device_report_layout"})
    df["reliability"] = "ocr_parsed"
    df.attrs["n_layout"] = n_layout
    return finalize(df, people)
