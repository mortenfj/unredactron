"""Event source loaders. Each module exposes load(con) -> (events_df, people_df).

events_df columns: see context.sources._schema.EVENT_COLUMNS.
people_df columns: event_id, role, raw, name_key, email_key, redacted.
"""
