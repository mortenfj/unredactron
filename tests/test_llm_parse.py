"""context.sources.llm_parse checks with synthetic text and the FakeBackend
(run: uv run pytest tests/test_llm_parse.py). All names are invented."""
import json

import pandas as pd
import pytest

from context.sources import llm_parse as lp
from llm.client import FakeBackend, LLMClient

MANIFEST = """Some cover letter text without flights.

# PASSENGER MANIFEST
Registration Number: N123QX
DATE: 03/14/2004
FROM: KTEB
TO: KPBI
Pilots: Orla Pembrook
PASSENGERS
1. Tobias Quillfeather
2. \u2588\u2588\u2588\u2588\u2588
3. Mirela Vandersloot
"""

LOGBOOK = """Exhibit page 4.
<table><tr><th>Date 2004</th><th>Aircraft Make and Model</th><th>Aircraft Identification Mark</th><th>From</th><th>To</th><th>Remarks</th></tr><tr><td>MAR 3</td><td>G-IV</td><td>N123QX</td><td>TEB</td><td>PBI</td><td>TQ, MV, [ ]</td></tr><tr><td>4</td><td>"</td><td>"</td><td>PBI</td><td>TEB</td><td>TQ</td></tr></table>
Unrelated tail text."""

CALENDAR = """Device Details NYC000001.aff4
<u>Case Data: Calendar Items (1-2 of 2)</u>
Case Data: Calendar Items (1-2 of 2)
| Date | Duration | Summary | Location | Time Zone |
| :--- | :--- | :--- | :--- | :--- |
| 2014-05-02 09:00:00 | 1 hour | lunch with Tobias Quillfeather | Cafe Lumen | America/New_York |
[1] Source File /Users/x/Library/Calendars/abc.ics
| 2014-05-03 10:00:00 | 1 hour | call \u2588\u2588\u2588\u2588 | | America/New_York |
Case Data: Calls (1-1 of 1)
| 2014-05-02 11:00:00 | Phone | Outgoing |
"""


# ----------------------------------------------------------------- chunking
def test_pack_bounds_and_header():
    text = "".join(f"line {i:03d} " + "x" * 40 + "\n" for i in range(200))
    pieces = lp.pack(text, 1000, header="HDR\n")
    assert len(pieces) > 5
    assert all(len(p) <= 1000 for p in pieces)
    assert not pieces[0].startswith("HDR") and all(p.startswith("HDR\n") for p in pieces[1:])
    # nothing lost, lines kept whole
    joined = "".join(p.removeprefix("HDR\n") if i else p for i, p in enumerate(pieces))
    assert joined == text
    # an over-long single line is hard-split
    assert all(len(p) <= 500 for p in lp.pack("y" * 2000, 500))


def test_pack_splits_html_at_row_ends():
    rows = "".join(f"<tr><td>{i}</td><td>{'z' * 50}</td></tr>" for i in range(100))
    pieces = lp.pack(f"<table>{rows}</table>", 800)
    assert all(p.endswith("</tr>") for p in pieces[:-1])


def test_flight_chunks_select_manifest_only():
    chunks = lp.flight_chunks(MANIFEST + "\n\nplain email text\n" * 3, 6000)
    assert len(chunks) == 1 and "N123QX" in chunks[0]
    assert lp.flight_chunks("An email about lunch, no aircraft.", 6000) == []
    big = (MANIFEST + "filler line\n" * 400) * 4
    chunks = lp.flight_chunks(big, 3000)
    assert len(chunks) >= 4 and all(len(c) <= 3000 for c in chunks)


def test_logbook_chunks_tables_and_header_repeat():
    chunks = lp.logbook_chunks(LOGBOOK, 6000)
    assert len(chunks) == 1 and chunks[0].startswith("Exhibit page 4.") and "Unrelated tail" not in chunks[0]
    rows = "".join(f"<tr><td>{i}</td><td>TEB</td><td>PBI</td><td>{'r' * 60}</td></tr>" for i in range(1, 60))
    table = f"<table><tr><th>Date 2004</th><th>From</th><th>To</th><th>Remarks</th></tr>{rows}</table>"
    chunks = lp.logbook_chunks(table, 1500)
    assert len(chunks) > 2 and all(len(c) <= 1500 + 40 for c in chunks)
    assert all("<th>Date 2004</th>" in c for c in chunks)


def test_calendar_chunks_section_only():
    chunks = lp.calendar_chunks(CALENDAR, 6000)
    assert len(chunks) == 1
    c = chunks[0]
    assert "lunch with" in c and "Outgoing" not in c  # the Calls section is not included
    assert ".ics" not in c                            # source-file rows are dropped


# ----------------------------------------------------------------- prompts
def test_prompt_has_rules_and_no_doc_id():
    ch = lp.Chunk("flight", "DOC-SECRET-ID", 0, MANIFEST)
    p = lp.build_prompt(ch)
    low = p.lower()
    assert "only counted" in low and "never guess, infer or fill" in low
    assert "do not resolve initials" in low and "null" in low and "empty cell" in low
    assert "transcribe only what is visibly written" in low
    assert "DOC-SECRET-ID" not in p and MANIFEST in p
    for k in lp.KINDS:
        assert "never guess" in lp.build_prompt(lp.Chunk(k, "d", 0, "x")).lower()
        assert '"records"' in lp.SCHEMAS[k]


# ----------------------------------------------------------------- validation
def test_parse_date_precision():
    assert lp.parse_date("2004-03-14") == (pd.Timestamp(2004, 3, 14), "day")
    assert lp.parse_date("2004-03") == (pd.Timestamp(2004, 3, 1), "month")
    assert lp.parse_date("2014-05-02T09:00:00")[1] == "exact"
    assert lp.parse_date("2004") == (None, "none")
    assert lp.parse_date("2004-02-30") == (None, "none")
    assert lp.parse_date(None) == (None, "none")


def test_validate_flight_drops_unwritten_names_and_counts_redactions():
    reply = {"records": [{"date": "2004-03-14", "date_raw": "03/14/2004", "tail": "n123qx", "from": "KTEB",
                          "to": "kpbi", "crew": ["Orla Pembrook"],
                          "passengers": ["Tobias Quillfeather", "MIRELA  vandersloot", "Invented Person",
                                         "\u2588\u2588\u2588"],
                          "n_redacted_passengers": 1}]}
    recs, unver = lp.validate("flight", reply, MANIFEST)
    assert len(recs) == 1 and unver == 1  # 'Invented Person' is not in the text
    r = recs[0]
    assert r["ts"] == pd.Timestamp(2004, 3, 14) and r["place"] == "KTEB->KPBI" and r["tail"] == "N123QX"
    pax = [raw for role, raw, red in r["people"] if role == "passenger" and not red]
    assert pax == ["Tobias Quillfeather", "MIRELA vandersloot"]
    assert sum(red for _, _, red in r["people"]) == 1
    assert not any(raw and "Invented" in raw for _, raw, _ in r["people"])


def test_validate_rejects_bad_shapes_and_fields():
    with pytest.raises(ValueError):
        lp.validate("flight", {"flights": []}, MANIFEST)
    recs, _ = lp.validate("flight", [{"date": "nonsense", "from": "Teterboro Airport", "to": None,
                                      "passengers": [], "tail": "ABC"}], MANIFEST)
    assert recs == []  # no date, no code, no people: nothing kept
    recs, _ = lp.validate("logbook", {"records": [
        {"date": "2004-03-03", "aircraft": "G-IV", "tail": "N123QX", "from": "TEB", "to": "PBI",
         "remarks_raw": "TQ, MV, [ ]", "initials": ["TQ", "MV", "ZZ"], "n_redacted": 1},
        {"date": "2004-03-04", "from": None, "to": None}]}, LOGBOOK)
    assert len(recs) == 1
    inits = [(raw, red) for role, raw, red in recs[0]["people"]]
    assert ("TQ", False) in inits and ("MV", False) in inits and (None, True) in inits
    assert not any(raw == "ZZ" for raw, _ in inits)
    recs, unver = lp.validate("calendar", {"records": [
        {"start": "2014-05-02T09:00:00", "title": "lunch with Tobias Quillfeather", "location": "Cafe Lumen",
         "attendees": []},
        {"start": "2014-05-03T10:00:00", "title": "call Mirela Vandersloot", "location": None,
         "attendees": [], "n_redacted": 1}]}, CALENDAR)
    assert recs[0]["place"] == "Cafe Lumen" and recs[0]["ts_precision"] == "exact"
    assert recs[1]["title"] is None and unver == 1  # a filled-in redaction is rejected
    recs, _ = lp.validate("calendar", {"records": [{"start": "2014-04-20", "title": "Easter"}]}, "Easter 2014-04-20")
    assert recs == []  # subscribed holidays are dropped, as in device_reports


# ----------------------------------------------------------------- runner + writer
def _responder(prompt: str):
    if "PASSENGER MANIFEST" in prompt:
        return {"records": [{"date": "2004-03-14", "tail": "N123QX", "from": "KTEB", "to": "KPBI",
                             "crew": ["Orla Pembrook"], "passengers": ["Tobias Quillfeather"],
                             "n_redacted_passengers": 1}]}
    return "not json"


def test_run_chunks_and_parquet_writer(tmp_path):
    client = LLMClient(FakeBackend(_responder), cache_dir=tmp_path / "cache", retries=0, backoff_s=0)
    good = lp.Chunk("flight", "DOC-A", 0, MANIFEST, "batch1", also_in=["DOC-B"])
    bad = lp.Chunk("calendar", "DOC-C", 0, CALENDAR)
    results, errors = lp.run_chunks([good, bad], client, "fake-glm@low", workers=2, log=lambda *a, **k: None)
    assert errors == 1 and len(results) == 1
    ev, pp = lp.to_frames(results)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e["reliability"] == "llm_parsed" and e["kind"] == "flight" and e["parse_kind"] == "flight"
    assert e["llm_model"] == "fake-glm@low" and len(e["llm_key"]) == 64 and e["chunk_sha"] == good.sha
    assert list(e["also_in"]) == ["DOC-B"] and e["n_redacted"] == 1 and e["ts_precision"] == "day"
    assert e["people"] == ["orla pembrook", "tobias quillfeather"]
    assert set(pp["role"]) == {"crew", "passenger"} and pp["redacted"].sum() == 1
    for c in lp.EXTRA_COLUMNS:
        assert c in ev.columns
    lp.write_frames(ev, pp, tmp_path / "ev.parquet", tmp_path / "pp.parquet")
    back = pd.read_parquet(tmp_path / "ev.parquet")
    assert len(back) == 1 and back["reliability"].iloc[0] == "llm_parsed"
    assert len(pd.read_parquet(tmp_path / "pp.parquet")) == len(pp)
    # resumable: the second run comes from the cache (the failed chunk is retried, not cached)
    client2 = LLMClient(FakeBackend(_responder), cache_dir=tmp_path / "cache", retries=0, backoff_s=0)
    results2, _ = lp.run_chunks([good, bad], client2, "fake-glm@low", log=lambda *a, **k: None)
    assert client2.stats["cached"] == 1 and len(client2.backend.calls) == 1
    assert json.loads((tmp_path / "cache" / f"{results2[0].key}.json").read_text())["model"] == "fake-glm"


def test_empty_frames_and_schema_value():
    from context.sources._schema import RELIABILITY
    from context.timeline import EVIDENCE_RELIABILITY

    ev, pp = lp.to_frames([])
    assert len(ev) == 0 and "llm_key" in ev.columns
    assert "llm_parsed" in RELIABILITY and "llm_parsed" not in EVIDENCE_RELIABILITY


def test_compare_counts():
    t = pd.Timestamp(2004, 3, 14)
    rule_ev = pd.DataFrame([dict(event_id="r1", ts=t, ts_precision="day", kind="flight", place="KTEB->KPBI",
                                 title="N123QX manifest", source_doc="DOC-A", source_dataset="documents_full:flight",
                                 n_redacted=1)])
    rule_pp = pd.DataFrame([dict(event_id="r1", role="passenger", raw="x", name_key="tobias quillfeather",
                                 email_key=None, redacted=False)])
    llm_ev = pd.DataFrame([dict(event_id="l1", ts=t, ts_precision="day", kind="flight", place="KTEB->KPBI",
                                title="N123QX manifest (llm)", source_doc="DOC-A", also_in=[], parse_kind="flight",
                                n_redacted=1),
                           dict(event_id="l2", ts=t + pd.Timedelta(days=1), ts_precision="day", kind="flight",
                                place="KPBI->KTEB", title="x", source_doc="DOC-A", also_in=[], parse_kind="flight",
                                n_redacted=0)])
    llm_pp = pd.DataFrame([dict(event_id="l1", role="passenger", raw="x", name_key="tobias quillfeather",
                                email_key=None, redacted=False)])
    st = lp.compare(llm_ev, llm_pp, rule_ev, rule_pp, {"flight": {"DOC-A"}})["flight"]
    assert st["rule_events"] == 1 and st["llm_events"] == 2 and st["rule_matched_date"] == 1
    assert st["route_equal"] == 1 and st["pax_equal"] == 1 and st["llm_unmatched"] == 1
    assert st["n_redacted_equal"] == 1
