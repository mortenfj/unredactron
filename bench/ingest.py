"""Run the real ingest pipeline over the synthetic PDFs, into a separate database.

    uv run python -m bench.ingest [--out data/bench] [--debug] [--force]

This calls ingest.__main__.ingest_file, the same code path as `python -m ingest`. It is a wrapper
only because the CLI hard-codes data_dir='data', so leak reports (and debug overlays) for the
synthetic files would land in the real data/reports and data/debug. Here they go to
data/bench/reports and data/bench/debug, and the database is data/bench/bench.db.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ingest import db as dbm
from ingest.__main__ import ingest_file

DEFAULT_OUT = Path("data/bench")


def run(out: Path = DEFAULT_OUT, debug: bool = False, force: bool = False) -> dict:
    con = dbm.connect(out / "bench.db")
    stats = {"files": 0, "skipped": 0, "errors": 0, "bars": 0}
    try:
        for p in sorted((out / "pdfs").glob("*.pdf")):
            try:
                r = ingest_file(con, str(p), force=force, debug=debug, data_dir=out)
            except Exception as ex:  # noqa: BLE001
                print(f"{p}: ERROR {ex}")
                stats["errors"] += 1
                continue
            stats["files"] += 1
            if r.get("skipped"):
                stats["skipped"] += 1
            else:
                stats["bars"] += r["bars"]
    finally:
        con.close()
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.ingest")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--debug", action="store_true", help="write overlay PNGs to <out>/debug")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    s = run(Path(a.out), a.debug, a.force)
    print(f"ingested {s['files']} files ({s['skipped']} up to date, {s['errors']} errors), "
          f"{s['bars']} bars detected -> {Path(a.out) / 'bench.db'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
