"""Photo events (photos + photo_faces + people). reliability=ml_inferred.

People come from automated face recognition (AWS Rekognition matches in
photo_faces), so they are leads, not evidence. The photos table carries no capture
date, so these events have ts=None / ts_precision='none'; they still feed
co-occurrence (who appears with whom) but never date-window queries.
image_description is AI-written and is NOT copied into the events table.
Only faces with confidence >= MIN_CONF are kept.
"""

from __future__ import annotations

import pandas as pd

from ._names import parse_participant
from ._schema import finalize

MIN_CONF = 90.0


def load(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    ph = con.execute("SELECT id, original_filename, release_batch FROM photos").df()
    faces = con.execute(f"""
        SELECT f.photo_id, coalesce(p.name, f.person_name) AS name, f.confidence
        FROM photo_faces f LEFT JOIN people p ON p.id = f.person_id
        WHERE f.confidence >= {MIN_CONF} AND coalesce(p.name, f.person_name) IS NOT NULL
    """).df()
    events = pd.DataFrame({
        "event_id": "photo:" + ph["id"].astype(str),
        "ts": pd.NaT,
        "ts_precision": "none",
        "kind": "photo",
        "source_doc": ph["original_filename"],
        "source_dataset": "photos+photo_faces",
        "release_batch": ph["release_batch"],
        "reliability": "ml_inferred",
    })
    rows = []
    for pid, name in zip(faces["photo_id"], faces["name"]):
        n, e, r = parse_participant(name)
        rows.append(("photo:" + str(pid), "face", name, n, e, r))
    people = pd.DataFrame(rows, columns=["event_id", "role", "raw", "name_key", "email_key", "redacted"])
    people = people[people["event_id"].isin(set(events["event_id"]))]
    events = events[events["event_id"].isin(set(people["event_id"]))]
    return finalize(events, people)
