"""Pilot logbook rows (PROTOTYPE). reliability=ocr_parsed.

Handwritten pilot logbooks in the corpus (columns: Date, Aircraft Make and Model,
Aircraft Identification Mark, Points of Departure & Arrival From/To, [Miles Flown],
[Flight No.], Remarks..., Number of Landings, ...) come out of jmail's extracted
text as HTML tables (sometimes markdown tables). Selection is by text regex
('Identification Mark' / 'Points of Departure'), never by AI descriptions.

Per table row:
  * From/To = the first two adjacent cells that look like airport codes
    (3-4 capitals; Cyrillic/Greek look-alikes folded to Latin).
  * Date: the year comes from the table's 'Date' header cell (e.g. 'Date 19 2003'),
    the month from a month name in the date cell (carried down the page), the day
    from the first number. ts precision 'day' ('month' without a day).
  * Model / tail number: cells between the date and From. Ditto marks (and their
    usual OCR forms '"', '11', 'K', ...) or blanks repeat the row above.
  * Remarks: first cell after To with letters; a leading number is the flight no.
    The passenger initials ('JE, GM, SK') are kept as RAW strings (role
    'passenger_initials', name_key None): initials are never resolved to people here.
    '[ ]' / '█' in the remarks counts as one redacted participant.
  * Cells holding several stacked lines with the same line count in From and To
    are split into one row per line.

Known limits: handwriting OCR is noisy (codes like 'PBE' for PBI, 'тев' for TEB);
the year is wrong when a page's header year is missing or mis-read; ditto marks
read as letters may be taken as a model name.

    uv run python -m context.sources.logbooks [--show N]
"""

from __future__ import annotations

import argparse
import re
import sys

import pandas as pd

from ._schema import finalize
from ._texts import connect_texts

SELECT_SQL = r"(?i)(identification\s+mark|points\s+of\s+departure)"
TABLE_RE = re.compile(r"<table>(.*?)</table>", re.S | re.I)
ROW_RE = re.compile(r"<tr>(.*?)</tr>", re.S | re.I)
CELL_RE = re.compile(r"<(t[dh])[^>]*>(.*?)</t[dh]>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")
MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
                                           "NOV", "DEC"])}
MONTH_RE = re.compile(r"\b(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\b\.?", re.I)
YEAR_RE = re.compile(r"\b(19[6-9]\d|20[0-2]\d)\b")
AIRPORT_RE = re.compile(r"^[A-Z][A-Z0-9]{2,3}$")
TAIL_RE = re.compile(r"N\s?\d{1,5}[A-Z]{0,2}")
MODEL_RE = re.compile(r"^(B|G|GLF|GIV|GV|DC|C|BE|LJ|HS|CL|FA)?[- ]?\d{2,4}[-\w ]*$|GULF|BOEING|LEAR|GIII|GIV|GLS|GIIB", re.I)
DITTO_RE = re.compile(r'^\s*(["“”\'`]{1,2}|11|1\(|"\(|K|k|\\|i|I|l|\+|\(|\.|-|।)\s*$')
LOOKALIKE = str.maketrans({"т": "T", "е": "E", "в": "B", "М": "M", "Μ": "M", "Ι": "I", "Α": "A", "К": "K",
                           "Т": "T", "Е": "E", "В": "B", "А": "A", "Р": "P", "С": "C", "О": "O", "Н": "H",
                           "Х": "X", "о": "O", "с": "C", "р": "P", "а": "A", "Ν": "N", "Β": "B", "Ε": "E"})
REDACTED_RE = re.compile(r"\[\s*\]|█")
SKIP_ROW_RE = re.compile(r"(?i)page total|amount forward|total to date|i certify|pilot'?s signature")


def _clean(c: str) -> str:
    c = TAG_RE.sub(" ", c)
    return "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in c.split("\n") if ln.strip())


def _airport(c: str) -> str | None:
    t = c.split("\n")[0].translate(LOOKALIKE).upper().strip(" .,'\"")
    return t if AIRPORT_RE.match(t) and not t.isdigit() else None


def _tables(text: str):
    """Yield (header_text, rows) for HTML and markdown tables."""
    for m in TABLE_RE.finditer(text):
        head, rows = [], []
        for r in ROW_RE.findall(m.group(1)):
            cells = CELL_RE.findall(r)
            if cells and all(t.lower() == "th" for t, _ in cells):
                head.extend(_clean(c) for _, c in cells)
            else:
                rows.append([_clean(c) for _, c in cells])
                if any(t.lower() == "th" for t, _ in cells):  # header row with a th date cell
                    head.extend(_clean(c) for t, c in cells if t.lower() == "th")
        yield " ".join(head), rows
    # markdown tables: blocks of '|' lines
    for block in re.findall(r"((?:^\|.*\|\s*$\n?)+)", text, re.M):
        lines = [ln.strip() for ln in block.strip().split("\n")]
        rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines if not re.fullmatch(r"[|\s:-]+", ln)]
        if rows:
            yield " ".join(rows[0]), rows[1:]


def _split_stacked(cells: list[str], i: int) -> list[list[str]]:
    """One row per stacked line when From and To hold the same number (>1) of lines."""
    f, t = cells[i].split("\n"), cells[i + 1].split("\n")
    n = len(f)
    if n < 2 or len(t) != n:
        return [cells]
    out = []
    for k in range(n):
        row = []
        for c in cells:
            ls = c.split("\n") if c else [""]
            row.append(ls[k] if len(ls) == n else (c if k == 0 else ""))
        out.append(row)
    return out


def parse_logbook(doc_id: str, text: str, release_batch: str | None = None) -> list[dict]:
    out = []
    year, month = None, None  # both carry over to the next page
    for ti, (head, rows) in enumerate(_tables(text)):
        if re.search(r"(?i)\bdate\b", head):
            ys = YEAR_RE.findall(head)
            if ys:
                year = int(ys[-1])
            dcell = re.search(r"(?is)\bdate\b(.{0,40}?)(aircraft|$)", head)
            ms = MONTH_RE.findall(dcell.group(1)) if dcell else []  # 'Date 19 2003 OCT': month in the date header
            if ms:
                month = MONTHS[ms[-1][:3].upper()]
        if not rows:
            continue
        prev = {"model": "", "tail": ""}
        last_day = 0
        for raw in rows:
            if SKIP_ROW_RE.search(" ".join(raw)):
                continue
            i = next((k for k in range(1, len(raw) - 1) if _airport(raw[k]) and _airport(raw[k + 1])), None)
            if i is None:
                mm = MONTH_RE.search(raw[0]) if raw else None
                if mm:
                    month = MONTHS[mm.group(1).upper()]
                    last_day = 0
                continue
            for cells in _split_stacked(raw, i):
                d = cells[0]
                mm = MONTH_RE.search(d)
                if mm:
                    month = MONTHS[mm.group(1).upper()]
                dm = re.search(r"\b([0-3]?\d)\b", MONTH_RE.sub(" ", d))
                day = int(dm.group(1)) if dm and 1 <= int(dm.group(1)) <= 31 else None
                # Entries are chronological: a day well below the previous one without a
                # readable month name means the next month began.
                if not mm and day and last_day and month and day < last_day - 3:
                    month += 1
                    if month > 12 and year:
                        month, year = 1, year + 1
                if day:
                    last_day = day
                elif mm:
                    last_day = 0
                mids = " ".join(cells[1:i]).replace("\n", " ")
                tail_m = TAIL_RE.search(mids.replace("O", "0"))
                tail = tail_m.group(0).replace(" ", "") if tail_m else None
                model_txt = TAIL_RE.sub(" ", mids.replace("O", "0")).strip() if tail_m else mids.strip()
                model = model_txt if model_txt and MODEL_RE.search(model_txt) else None
                if not tail:  # ditto mark, blank or unreadable: same aircraft as the row above
                    tail = prev["tail"] or None
                if not model:
                    model = prev["model"] or None
                prev = {"model": model or "", "tail": tail or ""}
                rest = [c.replace("\n", " ").strip() for c in cells[i + 2:]]
                remarks = next((c for c in rest if re.search(r"[A-Za-z]{2}", c)), "")
                fl = re.match(r"^\s*(\d{2,4})\s*[/.]?\s*", remarks)
                flight_no = fl.group(1) if fl else next((c for c in rest if re.fullmatch(r"\d{2,4}", c)), None)
                remarks = remarks[fl.end():] if fl else remarks
                ts, prec = None, "none"
                if year and month:
                    try:
                        ts = pd.Timestamp(year, month, day or 1)
                        prec = "day" if day else "month"
                    except ValueError:
                        ts, prec = None, "none"
                initials = [t for t in re.split(r"[,;/\s.]+", REDACTED_RE.sub(" ", remarks)) if t]
                out.append(dict(
                    kind="flight", ts=ts, ts_precision=prec,
                    ts_raw=f"{year or '?'} | {d.strip()}", place=f"{_airport(cells[i])}->{_airport(cells[i + 1])}",
                    title=f"logbook {tail or '?'} {model or '?'} flt {flight_no or '?'} | {remarks}".strip(),
                    tail=tail, model=model, remarks=remarks, initials=initials,
                    n_red=len(REDACTED_RE.findall(remarks)) and 1, table=ti,
                    source_doc=doc_id, release_batch=release_batch))
    return out


def load(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    connect_texts(con)
    docs = con.execute(f"""SELECT id, release_batch, extracted_text FROM source_texts
                           WHERE regexp_matches(extracted_text, '{SELECT_SQL}') ORDER BY id""").fetchall()
    recs = [r for doc_id, rb, text in docs for r in parse_logbook(doc_id, text, rb)]
    if not recs:
        return finalize(pd.DataFrame(columns=["event_id"]), pd.DataFrame(columns=["event_id"]))
    df = pd.DataFrame(recs)
    # The same logbook pages appear in several releases and court exhibits.
    df = df.drop_duplicates(["ts", "place", "tail", "remarks"]).reset_index(drop=True)
    df["event_id"] = "logbook:" + df["source_doc"] + "#" + df.groupby("source_doc").cumcount().astype(str)
    rows = []
    for eid, inits, nred in zip(df["event_id"], df["initials"], df["n_red"]):
        for t in inits:
            rows.append((eid, "passenger_initials", t, None, None, False))
        if nred:
            rows.append((eid, "passenger_initials", "█", None, None, True))
    people = pd.DataFrame(rows, columns=["event_id", "role", "raw", "name_key", "email_key", "redacted"])
    df["source_dataset"] = "documents_full:pilot_logbook"
    df["reliability"] = "ocr_parsed"
    return finalize(df, people)


def main(argv: list[str] | None = None) -> int:
    from corpus.jmail import connect

    ap = argparse.ArgumentParser(prog="context.sources.logbooks")
    ap.add_argument("--show", type=int, default=20)
    a = ap.parse_args(argv)
    ev, pp = load(connect())
    print(f"logbook rows: {len(ev):,}  dated: {ev['ts'].notna().sum():,}  docs: {ev['source_doc'].nunique()}")
    print(ev["ts_precision"].value_counts().to_string())
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 80)
    print(ev[["ts", "place", "title", "source_doc"]].head(a.show).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
