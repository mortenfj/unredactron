"""Small checks for context/ (ROADMAP 0.5). Parser tests use inline snippets; the
events-table tests run only when data/context/events.parquet has been built."""

import pandas as pd
import pytest

from context.sources._names import email_key, name_key, parse_participant
from context.sources.device_reports import mention_people, parse_report
from context.sources.flights import parse_flightaware, parse_manifests
from context.timeline import EVENTS_PATH, context_for


def test_name_key_basic():
    assert name_key("Jeffrey E.") == "jeffrey e"
    assert name_key("Thistle, Martin L.") == "martin l thistle"
    assert name_key("José  Álvarez") == "jose alvarez"
    assert name_key("█████") is None
    assert name_key("[REDACTED]") is None
    assert name_key("someone@example.com") is None


def test_parse_participant():
    assert parse_participant("harold Q. <hqtravel@example.com>") == ("harold q", "hqtravel@example.com", False)
    n, e, red = parse_participant("█ <ap@lab.example.edu>")
    assert n is None and e == "ap@lab.example.edu" and red
    assert parse_participant("x@Y.org") == (None, "x@y.org", False)
    assert email_key("Name <██████>") is None


CAL_MD = """Device Details NYC024328.aff4
Case Data: Calendar Items (201-300 of 726)

| Date                | Duration | Summary       | Location         | Time Zone      |
| :------------------ | :------- | :------------ | :--------------- | :------------- |
| 2015-07-24 09:00:00 | 1 hour   | ehud arrives  | Europe/Paris     |                |
| 2015-07-25 00:00:00 | 1 day    | Easter        |                  |                |
| 2015-07-31 09:00:00 | 1 hour   | lunch peter attia | Nobu         | America/New_York |
"""

CALLS_HTML = """Case Data: Calls (1-100 of 1416)
<table><tr><th>Service</th><th>Direction</th><th>Type</th><th>Date</th><th>Contacts</th><th>Duration</th><th>Status</th></tr>
<tr><td>[1] Skype</td><td>Outgoing</td><td>Audio</td><td>2010-05-21 03:04:22 (UTC)</td><td>Jane Example</td><td>00:03:10</td><td></td></tr>
<tr><td>[1] iPhone</td><td>Incoming</td><td>Phone</td><td>2016-07-16 14:54:38 (UTC)</td><td>( )</td><td>00:00:00</td><td>Missed</td></tr>
</table>"""


def test_parse_calendar_markdown():
    rows = parse_report("doc1", CAL_MD)
    assert [r["title"] for r in rows] == ["ehud arrives", "lunch peter attia"]  # holiday dropped
    assert rows[0]["ts"] == pd.Timestamp("2015-07-24 09:00:00")
    assert rows[0]["place"] is None  # a time zone is not a place
    assert rows[1]["place"] == "Nobu"
    assert rows[0]["device"] == "NYC024328"
    assert mention_people(rows[1]["title"], {"peter attia"}) == ["peter attia"]


def test_parse_calls_html():
    rows = parse_report("doc2", CALLS_HTML)
    assert len(rows) == 2 and all(r["kind"] == "call" for r in rows)
    assert rows[0]["contacts"] == ["Jane Example"]
    assert rows[0]["ts"] == pd.Timestamp("2010-05-21 03:04:22")
    assert "Outgoing" in rows[0]["title"]


MANIFEST = """# JEGE, INC.
# PASSENGER MANIFEST
Registration Number: N908JE
Pilots: Pat Example, Sam Sample
DATE: 3 - 18, 2005
FROM KJFK
TO KPBI
## PASSENGERS
1. Jeffrey Epstein
2. ██████████
3. <empty>
FROM Identifier Defined
Statute Miles: 1028
"""


def test_parse_manifest():
    (r,) = parse_manifests("doc3", MANIFEST)
    assert r["ts"] == pd.Timestamp("2005-03-18")
    assert r["tail"] == "N908JE" and r["place"] == "KJFK->KPBI"
    assert r["pax"] == ["Jeffrey Epstein"] and r["n_red"] == 1
    assert "Pat Example" in r["crew"]


def test_parse_flightaware():
    txt = ("Sent: Mon 8/6/2018 9:16:01 PM\nSubject: N120JE has departed STT for TEB\n")
    (r,) = parse_flightaware("doc4", txt)
    assert r["ts"] == pd.Timestamp("2018-08-06 21:16:01")
    assert r["place"] == "STT->TEB" and r["tail"] == "N120JE"


needs_build = pytest.mark.skipif(not EVENTS_PATH.exists(), reason="run: uv run python -m context.timeline build")


@needs_build
def test_events_table_invariants():
    ev = pd.read_parquet(EVENTS_PATH, columns=["event_id", "kind", "reliability", "ts", "ts_precision"])
    assert ev["event_id"].is_unique
    assert set(ev["kind"]) <= {"email", "imessage", "photo", "flight", "calendar", "call", "contact"}
    assert "ai_description" not in set(ev["reliability"])
    assert (ev.loc[ev["ts"].isna(), "ts_precision"] == "none").all()
    assert (ev.loc[ev["kind"] == "photo", "reliability"] == "ml_inferred").all()
    for k in ("email", "imessage", "flight", "calendar", "call"):
        assert (ev["kind"] == k).sum() > 0, k


@needs_build
def test_context_for_imessage():
    # Conversations in the iMessage export are with public figures (e.g. Steve Bannon).
    df = context_for("2018-09-09", people=["Steve Bannon"], window_days=3, kinds=["imessage"])
    assert "jeffrey epstein" in set(df["key"])
    assert "steve bannon" not in set(df["key"])  # the query person is excluded
    assert (df["imessage"] > 0).all()


# ---------------------------------------------------------------- device report layout (word boxes)

from context.sources import device_layout as dl  # noqa: E402
from context.sources.device_reports import _participant, parse_layout_date  # noqa: E402
from context.sources.logbooks import parse_logbook  # noqa: E402


def _w(text, x0, fy, h=21.0):
    return dl.W(text, x0, fy - h / 2, x0 + 6.5 * len(text), fy + h / 2, 0, fy)  # ~Times 16 px


def _section(kind, words):
    return dl.Section(kind, 1, 3, 3, 0, dl.make_lines(words))


def test_layout_table_rows_rebuilds_loose_rows():
    words = [_w("Date", 98, 0), _w("Duration", 153, 0), _w("Summary", 264, 0), _w("Location", 423, 0)]
    # row 1: date cell over four lines, a two-line summary, all cells vertically centred
    words += [_w("2018-07-", 78, 33), _w("02", 78, 51), _w("09:00:00", 78, 69), _w("(UTC)", 78, 87),
              _w("[1]", 47, 60), _w("1", 152, 60), _w("hour", 164, 60), _w("Flight", 219, 51), _w("to", 262, 51),
              _w("Milan", 219, 69), _w("JFK", 381, 60)]
    # row 2
    words += [_w("2018-07-", 78, 109), _w("03", 78, 127), _w("10:00:00", 78, 145), _w("(UTC)", 78, 163),
              _w("[2]", 47, 136), _w("0", 152, 136), _w("minutes", 164, 136), _w("Call", 219, 136)]
    # row 3: an undated reminder, anchored on its index cell
    words += [_w("[3]", 47, 190), _w("0", 152, 190), _w("minutes", 164, 190), _w("Buy", 219, 190),
              _w("shoes", 250, 190)]
    sec = _section("calendar items", words)
    dl.take_header(sec)
    cols = dl.column_bounds(dl.header_columns(sec.header), [w for ln in sec.lines for w in ln.words])
    assert [c[0] for c in cols] == ["#", "date", "duration", "summary", "location"]
    rows = dl.table_rows(sec, cols)
    assert len(rows) == 3
    assert rows[0]["summary"] == "Flight to Milan" and rows[0]["location"] == "JFK"
    assert parse_layout_date(rows[0]["date"]) == (pd.Timestamp("2018-07-02 09:00:00"), "exact")
    assert rows[1]["summary"] == "Call" and rows[1]["duration"] == "0 minutes"
    assert rows[2]["date"] == "" and rows[2]["summary"] == "Buy shoes"


def test_layout_contact_block_with_bar_over_name():
    bar = dl.W(dl.BAR, 148, 90, 300, 132, 0, 111.0)  # one bar over the First and Last values
    words = [_w("Source", 47, 0), _w("Device", 99, 0), _w("NYC024328.aff4/Macintosh", 148, 0), _w("HD", 340, 0),
             _w("SourceType", 56, 22), _w("Mac", 148, 22), _w("AddressBook", 180, 22),
             _w("First", 80, 100), _w("Last", 80, 122), bar,
             _w("Creation", 40, 144), _w("Date", 108, 144), _w("2017-11-09", 148, 144), _w("02:38:47", 240, 144),
             _w("ID", 87, 166), _w("6656", 148, 166)]
    sec = _section("contacts", words)
    (rec,) = dl.contact_blocks(sec)
    assert rec["first"] == dl.BAR and rec["last"] == dl.BAR
    assert rec["sourcetype"] == "Mac AddressBook" and rec["creation date"].startswith("2017-11-09")


def test_layout_dates_and_participants():
    assert parse_layout_date("2019-04-10 13:19:22(UTC)") == (pd.Timestamp("2019-04-10 13:19:22"), "exact")
    assert parse_layout_date("█ 00:00:00 (UTC)") == (None, "none")  # redacted date stays unknown
    assert parse_layout_date("2015-02-30 00:00:00") == (None, "none")
    assert _participant("Jane Example ( █ )") == ("Jane Example", False)  # the number is dropped
    assert _participant("█ (█)") == ("█", True)
    assert _participant("( █ )") == ("█", True)
    assert _participant("<Encrypted Blob> ( <Encr ypted Blob> )") is None
    assert _participant("Unknown") is None


LOGBOOK = """<table><tr><th>Date
19
2003
FEB</th><th>Aircraft Make and Model</th><th>Aircraft Identification Mark</th><th>From</th><th>To</th>
<th>Remarks, Procedures, Maneuvers, Endorsements</th></tr>
<tr><td>MAR 4</td><td>B-727-31H</td><td>N908JE</td><td>PBI</td><td>JFK</td><td>187 JE, GM</td></tr>
<tr><td>6</td><td>"</td><td>"</td><td>JFK</td><td>тев</td><td>188 JE, [ ]</td></tr>
</table>"""


def test_parse_logbook_prototype():
    a, b = parse_logbook("doc5", LOGBOOK)
    assert a["ts"] == pd.Timestamp("2003-03-04") and a["ts_precision"] == "day"
    assert a["place"] == "PBI->JFK" and a["tail"] == "N908JE"
    assert a["initials"] == ["JE", "GM"]  # raw strings, never resolved to names
    assert b["ts"] == pd.Timestamp("2003-03-06") and b["tail"] == "N908JE"  # ditto marks repeat
    assert b["place"] == "JFK->TEB" and b["n_red"] == 1
