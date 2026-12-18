"""Email events from emails_slim (sender, to, cc, bcc, sent_at). reliability=structured.

One event per email message; one people row per participant (role sender/to/cc/bcc).
sent_at is taken as given (timezone unknown; treat as local-ish, +-1 day).
"""

from __future__ import annotations

import pandas as pd

from ._names import parse_participant
from ._schema import finalize


def load(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _ep AS
        SELECT 'email:' || id AS event_id, 'sender' AS role, sender AS raw FROM emails_slim WHERE sender IS NOT NULL
        UNION ALL SELECT 'email:' || id, 'to',  unnest(from_json(to_recipients,  '["VARCHAR"]')) FROM emails_slim
        UNION ALL SELECT 'email:' || id, 'cc',  unnest(from_json(cc_recipients,  '["VARCHAR"]')) FROM emails_slim
        UNION ALL SELECT 'email:' || id, 'bcc', unnest(from_json(bcc_recipients, '["VARCHAR"]')) FROM emails_slim
    """)
    raws = con.execute("SELECT DISTINCT raw FROM _ep WHERE raw IS NOT NULL").df()["raw"]
    parsed = [parse_participant(r) for r in raws]
    m = pd.DataFrame({
        "raw": raws,
        "name_key": [p[0] for p in parsed],
        "email_key": [p[1] for p in parsed],
        "redacted": [p[2] for p in parsed],
    })
    con.register("_raw_map", m)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _epk AS
        SELECT p.event_id, p.role, p.raw, m.name_key, m.email_key, coalesce(m.redacted, false) AS redacted
        FROM _ep p LEFT JOIN _raw_map m USING (raw)
    """)
    people = con.execute("SELECT * FROM _epk").df()
    events = con.execute("""
        WITH agg AS (
            SELECT event_id,
                   list_sort(list_distinct(list(name_key) FILTER (WHERE name_key IS NOT NULL))) AS people,
                   list_sort(list_distinct(list(email_key) FILTER (WHERE email_key IS NOT NULL))) AS emails,
                   list(raw) FILTER (WHERE raw IS NOT NULL) AS people_raw,
                   sum(redacted::INT) AS n_redacted
            FROM _epk GROUP BY event_id)
        SELECT 'email:' || e.id AS event_id, e.sent_at AS ts, 'exact' AS ts_precision,
               CAST(e.sent_at AS VARCHAR) AS ts_raw, 'email' AS kind,
               a.people, a.emails, a.people_raw, a.n_redacted,
               NULL AS place, e.subject AS title, e.doc_id AS source_doc,
               'emails_slim' AS source_dataset, CAST(e.release_batch AS VARCHAR) AS release_batch,
               'structured' AS reliability
        FROM emails_slim e LEFT JOIN agg a ON a.event_id = 'email:' || e.id
    """).df()
    con.unregister("_raw_map")
    return finalize(events, people, aggregate=False)
