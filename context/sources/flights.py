"""Flight events parsed from source documents in the corpus. reliability=ocr_parsed.

Two prototype parsers (selection by text regex, never by AI descriptions):

1. Passenger manifests (JEGE, Inc. / Hyperion Air forms, aircraft N908JE, N909JE,
   ...). The jmail text of these forms comes as key/value lines, markdown
   key/value tables or numbered passenger lists. We cut the text at each manifest
   date field and, per segment, read the tail number, FROM/TO airports, crew
   (Pilots / Flight Engineer / Crew lines, role 'crew') and passengers
   (role 'passenger'; redacted passenger lines are counted in n_redacted).
   ts precision = day.
2. FlightAware alert emails ("N120JE has departed KTEB for KISP"): aircraft
   movements with the alert's Sent timestamp (precision exact; mailbox timezone).
   No people; place = "FROM->TO". Useful as "where was the plane".

Pilot logbooks (handwritten tables with initials such as "JE, GM") are not parsed.
"""

from __future__ import annotations

import re

import pandas as pd

from ._names import is_redacted, parse_participant
from ._schema import finalize
from ._texts import connect_texts

TAIL_RE = re.compile(r"\bN\s?[0-9O&]{2,3}[A-Z]{1,2}\b")
DATE_FIELD_RE = re.compile(
    r"(?im)^[#\s|*]*date\s*[:|.]?\s*\|?\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.,]\s*,?\s*((?:19|20)?\d{2})\b")
FROM_RE = re.compile(r"(?m)^[\s|]*(?:FROM|From|Depart(?:\s+Airport)?)\s*[:|]?\s*\|?\s*[█\s]*([A-Z][A-Z0-9]{2,3})\b")
TO_RE = re.compile(r"(?m)^[\s|]*(?:TO|To|Arrive(?:\s+Airport)?)\s*[:|]?\s*\|?\s*([A-Z][A-Z0-9]{2,3})\b")
JUNK_RE = re.compile(r"(?i)identifier|maintenance|relocation|repair|beach|change>|\bfemale\b|\bmale\b|\bimc\b|"
                     r"confidential|miles|pounds|altitude|\btime\b|country|trip number|\bno\b\.?$|port code|detention|custody|officer|remarks|seal|property|contact|information")
PAX_RES = [
    re.compile(r"(?m)^\s*(\d{1,2})\.\s+(\S.*?)\s*$"),
    re.compile(r"(?im)^[\s|]*(\d{1,2})(?:st|nd|rd|th)?\s*passenger\s*[:|]?\s*(.*?)\s*\|?\s*$"),
]
CREW_RE = re.compile(r"(?im)^[\s|#]*(?:pilots?|flight engineer|crew)\s*[:|]?\s*(.+?)\s*\|?\s*$")
EMPTY_RE = re.compile(r"^(<empty>|empty|n/?a|-+|\.|\[\s*\]|none)?$", re.I)
FA_SUBJ_RE = re.compile(r"(N\w{2,5}) has (departed|arrived at) ([A-Z]{3,4}(?:/[A-Z]{3})?)(?: for ([A-Z]{3,4}(?:/[A-Z]{3})?))?")
FA_SENT_RE = re.compile(r"Sent\W{0,6}(?:\w{3,9},?\s+)?(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2}(?::\d{2})?\s*[AP]M)", re.I)


def _norm_tail(t: str) -> str:
    t = t.replace(" ", "").replace("O", "0").replace("&", "8")
    return t


def _clean_name(s: str) -> str | None:
    s = re.sub(r"<[^>]+>|\*\*|~~|\|", " ", s)
    s = re.sub(r"^\s*\d{1,2}\.\s*", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .:-")
    if EMPTY_RE.match(s):
        return None
    if re.search(r"(?i)passenger|nautical|gallons|night|approach|flight|airframe|city|state", s) or JUNK_RE.search(s):
        return None
    if re.search(r"\d", s) or all(len(t) <= 2 for t in re.findall(r"[A-Za-z]+", s)):  # crew initials 'LV DR NM'
        return None
    return s


def parse_manifests(doc_id: str, text: str) -> list[dict]:
    out = []
    dates = list(DATE_FIELD_RE.finditer(text))
    for k, m in enumerate(dates):
        mo, dy, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if yr < 100:
            yr += 2000 if yr < 50 else 1900
        if not (1 <= mo <= 12 and 1 <= dy <= 31 and 1990 <= yr <= 2019):
            continue
        try:
            ts = pd.Timestamp(year=yr, month=mo, day=dy)
        except ValueError:
            continue
        start = dates[k - 1].end() if k else max(0, m.start() - 600)
        start = max(start, m.start() - 600)
        end = dates[k + 1].start() if k + 1 < len(dates) else min(len(text), m.end() + 4000)
        pre, seg = text[start:m.start()], text[m.start():end]
        tails = TAIL_RE.findall(seg) or TAIL_RE.findall(pre)
        tail = _norm_tail(tails[0]) if tails else None
        fr = FROM_RE.search(seg)
        to = TO_RE.search(seg)
        pax, red = [], 0
        for rx in PAX_RES:
            for pm in rx.finditer(seg):
                raw = pm.group(2)
                if is_redacted(raw):
                    red += 1
                    continue
                name = _clean_name(raw)
                if name and re.search(r"[A-Za-z]{2}", name) and len(name) <= 40:
                    pax.append(name)
        crew = []
        for cm in CREW_RE.finditer(pre[-300:] + seg):
            for c in re.split(r",|/|&| and ", cm.group(1)):
                c = _clean_name(c)
                if c and not is_redacted(c) and len(c) <= 40 and re.search(r"[A-Za-z]{2}", c):
                    crew.append(c)
        if (not pax and not red) or not tail:
            continue  # a date field that is not a manifest
        out.append(dict(
            kind="flight", ts=ts, ts_precision="day", ts_raw=m.group(0).strip(),
            place=f"{fr.group(1) if fr else '?'}->{to.group(1) if to else '?'}",
            title=f"{tail or '?'} manifest", source_doc=doc_id,
            pax=list(dict.fromkeys(pax)), crew=list(dict.fromkeys(crew)), n_red=red, tail=tail))
    return out


def parse_flightaware(doc_id: str, text: str) -> list[dict]:
    out = []
    s, d = FA_SUBJ_RE.search(text), FA_SENT_RE.search(text)
    if not s or not d:
        return out
    try:
        ts = pd.to_datetime(f"{d.group(1)} {d.group(2)}", format="%m/%d/%Y %I:%M:%S %p")
    except ValueError:
        ts = pd.to_datetime(f"{d.group(1)} {d.group(2)}", errors="coerce")
    tail = _norm_tail(s.group(1))
    tail = re.sub(r"^[A-Za-z]{1,2}(?=\d)", "N", tail)  # 'Ik1908JE' OCR -> N1908JE (best effort)
    place = f"{s.group(3)}->{s.group(4) or '?'}" if s.group(2) == "departed" else f"?->{s.group(3)}"
    out.append(dict(kind="flight", ts=ts, ts_precision="exact", ts_raw=d.group(0),
                    place=place, title=f"{tail} {s.group(2)} (FlightAware alert)", source_doc=doc_id,
                    pax=[], crew=[], n_red=0, tail=tail))
    return out


def load(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    connect_texts(con)
    recs = []
    for doc_id, text in con.execute("""SELECT id, extracted_text FROM source_texts
            WHERE regexp_matches(extracted_text, '(?i)passenger manifest')""").fetchall():
        recs.extend(parse_manifests(doc_id, text))
    for doc_id, text in con.execute("""SELECT id, extracted_text FROM source_texts
            WHERE regexp_matches(extracted_text, 'has (departed|arrived)')""").fetchall():
        recs.extend(parse_flightaware(doc_id, text))
    df = pd.DataFrame(recs)
    if df.empty:
        return finalize(pd.DataFrame(columns=["event_id"]), pd.DataFrame(columns=["event_id"]))
    # Same manifest re-released in several batches (and OCR'd differently): dedupe on
    # date + route + normalized passenger keys (tail numbers are OCR-fragile).
    df["_k"] = (df["ts"].astype(str) + "|" + df["place"] + "|"
                + df["pax"].map(lambda p: "|".join(sorted({parse_participant(x)[0] or "" for x in p}))))
    df = df.drop_duplicates("_k").reset_index(drop=True)
    df["event_id"] = "flight:" + df["source_doc"] + "#" + df.groupby("source_doc").cumcount().astype(str)
    rows = []
    for eid, pax, crew, nred in zip(df["event_id"], df["pax"], df["crew"], df["n_red"]):
        for role, names in (("passenger", pax), ("crew", crew)):
            for raw in names:
                n, e, r = parse_participant(raw)
                rows.append((eid, role, raw, n, e, r))
        for _ in range(int(nred)):
            rows.append((eid, "passenger", None, None, None, True))
    people = pd.DataFrame(rows, columns=["event_id", "role", "raw", "name_key", "email_key", "redacted"])
    df["source_dataset"] = "documents_full:flight"
    df["reliability"] = "ocr_parsed"
    return finalize(df, people)
