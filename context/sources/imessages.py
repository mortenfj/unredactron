"""iMessage events (imessage_messages + imessage_conversations). reliability=structured.

The export is from one device; 'me' is the device owner (Jeffrey Epstein, per the
jmail archive), 'them' is the conversation counterpart named by the conversation.
"""

from __future__ import annotations

import pandas as pd

from ._names import parse_participant
from ._schema import finalize

OWNER = "Jeffrey Epstein"


def load(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = con.execute("""
        SELECT m.id, m.conversation_slug, m.sender, m.time, m.timestamp, m.source_file,
               m.sender_name, c.name AS conv_name
        FROM imessage_messages m LEFT JOIN imessage_conversations c ON c.slug = m.conversation_slug
    """).df()
    events = pd.DataFrame({
        "event_id": "imessage:" + df["id"].astype(str),
        "ts": df["timestamp"],
        "ts_precision": "exact",
        "ts_raw": df["time"],
        "kind": "imessage",
        "title": df["conversation_slug"],
        "source_doc": df["source_file"],
        "source_dataset": "imessage_messages",
        "reliability": "structured",
    })
    rows = []
    for eid, sender, conv, sname in zip(events["event_id"], df["sender"], df["conv_name"], df["sender_name"]):
        other = sname if isinstance(sname, str) and sname else conv
        owner_role, other_role = ("sender", "to") if sender == "me" else ("to", "sender")
        for role, raw in ((owner_role, OWNER), (other_role, other)):
            if isinstance(raw, str) and raw:
                n, e, r = parse_participant(raw)
                rows.append((eid, role, raw, n, e, r))
    people = pd.DataFrame(rows, columns=["event_id", "role", "raw", "name_key", "email_key", "redacted"])
    return finalize(events, people)
