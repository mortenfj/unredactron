"""Shared events schema.

reliability:
  structured     - a field of a structured record (email headers, iMessage export).
  ocr_parsed     - parsed by us from OCR / text layers of scanned documents.
  ml_inferred    - machine inference over evidence (face recognition matches).
                   Use as a lead, not as evidence.
  ai_description - taken from AI-written document descriptions. Search aid ONLY;
                   never evidence. (No loader currently emits this.)
  llm_parsed     - transcribed from document text by an LLM (context.sources.llm_parse,
                   z.ai GLM). Kept apart from ocr_parsed until its agreement with the
                   rule parsers is judged; NOT in timeline.EVIDENCE_RELIABILITY yet.

ts_precision: exact (to the minute/second), day, month, none (no usable date).
"""

import pandas as pd

EVENT_COLUMNS = [
    "event_id", "ts", "ts_precision", "ts_raw", "kind", "people", "emails",
    "people_raw", "n_redacted", "place", "title", "source_doc", "source_dataset",
    "release_batch", "reliability",
]
PEOPLE_COLUMNS = ["event_id", "role", "raw", "name_key", "email_key", "redacted"]
KINDS = {"email", "imessage", "photo", "flight", "calendar", "call", "contact"}
RELIABILITY = {"structured", "ocr_parsed", "ml_inferred", "ai_description", "llm_parsed"}
PRECISION = {"exact", "day", "month", "none"}

MIN_TS = pd.Timestamp("1980-01-01")
MAX_TS = pd.Timestamp("2026-02-28")  # last jmail release batch


def _as_list(v):
    if v is None or v is pd.NA or isinstance(v, float):
        return []
    return list(v)


def finalize(events: pd.DataFrame, people: pd.DataFrame, aggregate: bool = True
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill list columns from the long people table (unless aggregate=False because
    the loader already did it), clamp bad timestamps, and order columns."""
    if aggregate and len(people):
        g = people.groupby("event_id", sort=False)
        agg = pd.DataFrame({
            "people": g["name_key"].agg(lambda s: sorted({x for x in s if isinstance(x, str) and x})),
            "emails": g["email_key"].agg(lambda s: sorted({x for x in s if isinstance(x, str) and x})),
            "people_raw": g["raw"].agg(lambda s: [x for x in s if isinstance(x, str) and x]),
            "n_redacted": g["redacted"].sum(),
        })
        events = events.drop(columns=[c for c in agg.columns if c in events.columns]).merge(
            agg, left_on="event_id", right_index=True, how="left")
    for c in EVENT_COLUMNS:
        if c not in events:
            events[c] = None
    for c in ("people", "emails", "people_raw"):
        events[c] = events[c].map(_as_list)
    events["n_redacted"] = events["n_redacted"].fillna(0).astype(int)
    ts = pd.to_datetime(events["ts"], errors="coerce")
    ts = ts.where((ts >= MIN_TS) & (ts <= MAX_TS))
    events["ts"] = ts
    events.loc[ts.isna(), "ts_precision"] = "none"
    return events[EVENT_COLUMNS].reset_index(drop=True), people[PEOPLE_COLUMNS].reset_index(drop=True)
