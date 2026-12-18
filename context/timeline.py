"""Timeline and context index (ROADMAP 0.5).

Builds data/context/events.parquet (one row per event) and
data/context/event_people.parquet (one row per participant of an event), from:

  kind      source                                   reliability
  email     emails_slim headers                      structured
  imessage  imessage_messages + conversations        structured
  photo     photos + photo_faces (no capture date)   ml_inferred
  calendar  device extraction reports (OCR text)     ocr_parsed
  call      device extraction reports (OCR text)     ocr_parsed
  flight    passenger manifests, FlightAware alerts  ocr_parsed

AI-written document descriptions are never used as evidence (no event carries
reliability 'ai_description'; see context.sources._schema).

Person keys are produced by context.sources._names (simple documented
normalization: ASCII fold, lower-case, "Last, First" -> "first last").

    uv run python -m context.timeline build          # (re)build parquet files
    uv run python -m context.timeline stats          # row counts / coverage
    uv run python -m context.timeline query 2015-07-24 "Ehud Barak" [--days 7]

    from context.timeline import context_for
    context_for("2015-07-24", people=["Ehud Barak"], window_days=7)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, datetime

import duckdb
import pandas as pd

from corpus.jmail import ROOT, connect

from .sources import device_reports, emails, flights, imessages, logbooks, photos
from .sources._names import parse_participant

OUT_DIR = ROOT / "data" / "context"
EVENTS_PATH = OUT_DIR / "events.parquet"
PEOPLE_PATH = OUT_DIR / "event_people.parquet"
EVIDENCE_RELIABILITY = ("structured", "ocr_parsed")


# Tokens that mark a multi-token key as a place/organization rather than a person.
_NON_PERSON_TOKENS = {
    "beach", "air", "airlines", "airways", "and", "ball", "out", "new", "york", "inc", "llc", "ltd", "group",
    "bank", "the", "of", "for", "hotel", "club", "school", "travel", "city", "street", "blacked", "barrel",
    "palm", "island", "capital", "foundation", "university", "office", "team", "service", "services",
    "support", "news", "daily", "times", "post", "store", "shop", "media", "fund", "partners", "american",
    "express", "jet", "aviation", "noreply", "info", "admin", "account", "accounts", "customer", "alerts",
}


def _mention_vocab(people: pd.DataFrame, min_events: int = 5) -> set[str]:
    """Multi-token person keys seen in >= min_events events (for calendar mentions).
    Keys containing a _NON_PERSON_TOKENS token are dropped."""
    k = people.dropna(subset=["name_key"]).drop_duplicates(["event_id", "name_key"])
    counts = k["name_key"].value_counts()
    keys = counts[counts >= min_events].index
    return {x for x in keys if len(x.split()) >= 2
            and all(len(t) >= 2 and t.isalpha() and t not in _NON_PERSON_TOKENS for t in x.split())}


def build(verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = connect()
    parts = []
    for mod in (emails, imessages, photos, flights, logbooks):
        t = time.time()
        ev, pp = mod.load(con)
        parts.append((ev, pp))
        if verbose:
            print(f"{mod.__name__.rsplit('.', 1)[-1]:15s} events={len(ev):>9,} people={len(pp):>9,} {time.time() - t:5.1f}s")
    vocab = _mention_vocab(pd.concat([p for _, p in parts], ignore_index=True))
    t = time.time()
    ev, pp = device_reports.load(con, vocab=vocab)
    parts.append((ev, pp))
    if verbose:
        print(f"{'device_reports':15s} events={len(ev):>9,} people={len(pp):>9,} {time.time() - t:5.1f}s (vocab {len(vocab):,})")
    events = pd.concat([e for e, _ in parts], ignore_index=True)
    people = pd.concat([p for _, p in parts], ignore_index=True)
    kinds = events.set_index("event_id")["kind"]
    people["kind"] = people["event_id"].map(kinds)
    assert events["event_id"].is_unique, "duplicate event_id"
    assert not (events["reliability"] == "ai_description").any()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    events.to_parquet(EVENTS_PATH, index=False, compression="zstd")
    people.to_parquet(PEOPLE_PATH, index=False, compression="zstd")
    if verbose:
        print(f"wrote {EVENTS_PATH} ({EVENTS_PATH.stat().st_size / 1e6:.1f} MB), "
              f"{PEOPLE_PATH} ({PEOPLE_PATH.stat().st_size / 1e6:.1f} MB)")
    return events, people


_CON: duckdb.DuckDBPyConnection | None = None


def _con() -> duckdb.DuckDBPyConnection:
    global _CON
    if _CON is None:
        if not EVENTS_PATH.exists():
            raise FileNotFoundError(f"{EVENTS_PATH} missing; run: uv run python -m context.timeline build")
        _CON = duckdb.connect()
        _CON.execute(f"CREATE VIEW events AS SELECT * FROM read_parquet('{EVENTS_PATH.as_posix()}')")
        _CON.execute(f"CREATE VIEW event_people AS SELECT * FROM read_parquet('{PEOPLE_PATH.as_posix()}')")
    return _CON


def query_keys(people: list[str] | None) -> tuple[list[str], list[str]]:
    """Normalize query strings ('Name', 'addr@x', 'Name <addr>') to (name_keys, email_keys)."""
    names, mails = [], []
    for p in people or []:
        n, e, _ = parse_participant(p)
        if n:
            names.append(n)
        if e:
            mails.append(e)
    return names, mails


def context_for(when: str | date | datetime, people: list[str] | None = None, window_days: int = 7,
                kinds: list[str] | None = None, evidence_only: bool = True) -> pd.DataFrame:
    """People co-occurring with `people` in events within +-window_days of `when`.

    Returns one row per co-occurring person key with counts per kind, sorted by
    total: columns key, key_type ('name' | 'email'), <kind>..., total, n_events,
    first_ts, last_ts. With people=None, returns everyone active in the window.
    evidence_only keeps reliability in ('structured', 'ocr_parsed') - excludes
    ml_inferred (face matches) and ai_description rows.
    """
    con = _con()
    t0 = pd.Timestamp(when)
    lo, hi = t0 - pd.Timedelta(days=window_days), t0 + pd.Timedelta(days=window_days + 1)
    names, mails = query_keys(people)
    where = ["e.ts >= ? AND e.ts < ?"]
    params: list = [lo, hi]
    if evidence_only:
        where.append("e.reliability IN ('structured', 'ocr_parsed')")
    if kinds:
        where.append("e.kind IN (SELECT unnest(?))")
        params.append(list(kinds))
    if people:
        where.append("""e.event_id IN (SELECT event_id FROM event_people
                         WHERE name_key IN (SELECT unnest(?)) OR email_key IN (SELECT unnest(?)))""")
        params += [names or [""], mails or [""]]
    sql = f"""
        WITH ev AS (SELECT e.event_id, e.kind, e.ts FROM events e WHERE {' AND '.join(where)}),
        p AS (
            SELECT ev.event_id, ev.kind, ev.ts, 'name' AS key_type, ep.name_key AS key
            FROM ev JOIN event_people ep USING (event_id) WHERE ep.name_key IS NOT NULL
            UNION
            SELECT ev.event_id, ev.kind, ev.ts, 'email', ep.email_key
            FROM ev JOIN event_people ep USING (event_id) WHERE ep.email_key IS NOT NULL)
        SELECT key, key_type, kind, count(DISTINCT event_id) AS n, min(ts) AS first_ts, max(ts) AS last_ts
        FROM p
        WHERE NOT (key_type = 'name' AND key IN (SELECT unnest(?)))
          AND NOT (key_type = 'email' AND key IN (SELECT unnest(?)))
        GROUP BY ALL
    """
    long = con.execute(sql, params + [names or [""], mails or [""]]).df()
    if long.empty:
        return pd.DataFrame(columns=["key", "key_type", "total", "n_events", "first_ts", "last_ts"])
    wide = long.pivot_table(index=["key", "key_type"], columns="kind", values="n", aggfunc="sum", fill_value=0)
    wide.columns.name = None
    wide["total"] = wide.sum(axis=1)
    span = long.groupby(["key", "key_type"]).agg(first_ts=("first_ts", "min"), last_ts=("last_ts", "max"))
    out = wide.join(span).reset_index()
    out["n_events"] = out["total"]  # per-kind counts are distinct events; kinds are disjoint
    return out.sort_values(["total", "key"], ascending=[False, True]).reset_index(drop=True)


def stats() -> dict:
    con = _con()
    out = {
        "by_kind_reliability": con.execute("""SELECT kind, reliability, count(*) n, count(ts) dated,
                min(ts) min_ts, max(ts) max_ts, sum(len(people)) person_refs, sum(n_redacted) redacted_refs
                FROM events GROUP BY ALL ORDER BY n DESC""").df(),
        "precision": con.execute("SELECT kind, ts_precision, count(*) n FROM events GROUP BY ALL ORDER BY 1, 2").df(),
        "by_year": con.execute("""SELECT year(ts) y, kind, count(*) n FROM events WHERE ts IS NOT NULL
                GROUP BY ALL ORDER BY 1, 2""").df().pivot_table(index="y", columns="kind", values="n", fill_value=0),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="context.timeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("stats")
    q = sub.add_parser("query")
    q.add_argument("date")
    q.add_argument("people", nargs="*")
    q.add_argument("--days", type=int, default=7)
    q.add_argument("--top", type=int, default=25)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_rows", 200)
    if a.cmd == "build":
        build()
    elif a.cmd == "stats":
        for k, v in stats().items():
            print(f"== {k}\n{v}\n")
    else:
        print(context_for(a.date, a.people, a.days).head(a.top))
    return 0


if __name__ == "__main__":
    sys.exit(main())
