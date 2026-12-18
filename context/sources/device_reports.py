"""Calendar items and call logs from forensic device-extraction reports in the
corpus (reports with a "Case Data" menu: Calendar Items, Calls, Contacts, Messages,
Notes, Top Contacts, User Accounts; e.g. EFTA00513855). reliability=ocr_parsed.

The jmail extracted_text of these reports comes in three layouts:
  1. markdown tables  (| Date | Duration | Summary | Location | Time Zone |)
  2. HTML tables      (<tr><td>[1]</td><td>2021-11-29 00:00:00 (UTC)</td>...)
  3. loose OCR dumps where each column is printed as a separate block.
Layouts 1 and 2 are parsed; 3 is skipped (counted in coverage()).

Calendar rows: ts = Date (UTC), title = Summary, place = Location.
People come only from name mentions in the summary (match against a vocabulary of
known multi-token person keys passed in by the caller), role 'mentioned'.
Call rows: ts = Date (UTC), people = Contacts cell, title = service/direction/status.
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


def _clean(cell: str) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", cell)).strip()


def _rows(text: str):
    """Yield (pos, section, cells) for every table row, in document order."""
    sections = [(m.start(), m.group(1).lower()) for m in SECTION_RE.finditer(text)]
    rows = [(m.start(), [c.strip() for c in m.group(1).split("|")]) for m in MD_ROW_RE.finditer(text)]
    rows += [(m.start(), [_clean(c) for c in HTML_CELL_RE.findall(m.group(1))]) for m in HTML_ROW_RE.finditer(text)]
    rows.sort(key=lambda r: r[0])
    si = -1
    for pos, cells in rows:
        while si + 1 < len(sections) and sections[si + 1][0] <= pos:
            si += 1
        yield pos, (sections[si][1] if si >= 0 else None), cells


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
    for pos, section, cells in _rows(text):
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
                            contacts=[], duration=duration))
        else:
            contacts = after[0] if after else ""
            duration = after[1] if len(after) > 1 else ""
            status = after[2] if len(after) > 2 else ""
            title = " ".join(x for x in before + [status, duration] if x)
            out.append(dict(kind="call", ts=ts, ts_precision="exact", ts_raw=_clean(cells[i]),
                            title=title, place=None, device=device,
                            contacts=[c.strip() for c in re.split(r"[;\n]", contacts) if c.strip()],
                            duration=duration))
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


def coverage(con) -> pd.DataFrame:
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
        for pos, section, cells in _rows(text):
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


def load(con, vocab: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    connect_texts(con)
    docs = con.execute("""SELECT id, release_batch, extracted_text FROM source_texts
                          WHERE regexp_matches(extracted_text, '(?i)case data: (calendar items|calls)')""").fetchall()
    recs = []
    for doc_id, rb, text in docs:
        recs.extend(parse_report(doc_id, text, rb))
    if not recs:
        return finalize(pd.DataFrame(columns=["event_id"]), pd.DataFrame(columns=["event_id"]))
    df = pd.DataFrame(recs)
    # The same report pages are re-released in several batches: dedupe on content.
    df["_k"] = df[["kind", "device", "ts", "title"]].astype(str).fillna("").agg("|".join, axis=1) + "|" + df["contacts"].map("|".join)
    df = df.drop_duplicates("_k").reset_index(drop=True)
    df["event_id"] = df["kind"] + ":" + df["source_doc"] + "#" + df.groupby("source_doc").cumcount().astype(str)
    df["title"] = df["device"].fillna("?") + " | " + df["title"]
    rows = []
    for eid, kind, contacts, title in zip(df["event_id"], df["kind"], df["contacts"], df["title"]):
        for c in contacts:
            if re.fullmatch(r"[()\s]*", c):  # '( )': name and number both redacted
                rows.append((eid, "contact", c, None, None, True))
                continue
            n, e, r = parse_participant(c)
            rows.append((eid, "contact", c, n, e, r))
        if kind == "calendar" and vocab:
            for g in mention_people(title.split(" | ", 1)[1], vocab):
                rows.append((eid, "mentioned", g, g, None, False))
    people = pd.DataFrame(rows, columns=["event_id", "role", "raw", "name_key", "email_key", "redacted"])
    df["source_dataset"] = "documents_full:device_report"
    df["reliability"] = "ocr_parsed"
    return finalize(df, people)
