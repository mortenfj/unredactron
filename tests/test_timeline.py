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
