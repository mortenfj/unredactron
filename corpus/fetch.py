"""Download released PDFs selected from the jmail index, politely and resumably.

Examples
    # documents released in more than one batch (roadmap 0.3)
    uv run python -m corpus.fetch --preset multi-release --limit 50
    # specific files
    uv run python -m corpus.fetch --filename EFTA00037366.pdf EFTA00211376.pdf
    # any SQL over the jmail views (must return original_filename, release_batch, source_url, size)
    uv run python -m corpus.fetch --sql "SELECT * FROM documents WHERE page_count = 1 AND document_description ILIKE '%email%' LIMIT 20"

Files go to corpus/pdfs/<release_batch>/<original_filename> (gitignored); every attempt is
recorded in corpus/manifest.csv (committed). Re-running skips files already fetched.

justice.gov puts its Epstein files behind a self-attestation age page whose "Yes" button sets
the cookie justiceGovAgeVerified=true; the project owner (an adult) has chosen to send that
cookie. Use --no-age-cookie to stop sending it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from corpus.jmail import ROOT, connect

PDF_DIR = ROOT / "corpus" / "pdfs"
MANIFEST = ROOT / "corpus" / "manifest.csv"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) unredactron-research/0.3"
AGE_COOKIE = "justiceGovAgeVerified=true"
DOJ_FILES = "https://www.justice.gov/epstein/files/"

MANIFEST_FIELDS = [
    "fetched_at", "release_batch", "original_filename", "jmail_id", "url", "url_kind",
    "status", "http_status", "bytes", "expected_bytes", "sha256", "local_path",
]

PRESETS = {
    # every copy of every PDF released in more than one batch
    "multi-release": """
        SELECT d.* FROM documents d
        JOIN (SELECT original_filename FROM documents
              WHERE original_filename ILIKE 'EFTA%.pdf'
              GROUP BY 1 HAVING count(DISTINCT release_batch) > 1) m USING (original_filename)
        ORDER BY original_filename, release_batch
    """,
    # single-page DOJ email printouts: the common redacted-email format
    "single-page-emails": """
        SELECT * FROM documents
        WHERE source = 'doj' AND page_count = 1 AND original_filename ILIKE 'EFTA%.pdf'
          AND document_description ILIKE '%email%'
        ORDER BY original_filename
    """,
}


@dataclass
class Target:
    original_filename: str
    release_batch: str
    jmail_id: str
    source_url: str | None
    expected_bytes: int | None


def derive_url(t: Target) -> tuple[str | None, str]:
    """Return (url, kind). kind is 'source_url', 'derived' or 'none'."""
    if t.source_url:
        return t.source_url, "source_url"
    batch = (t.release_batch or "").upper()
    # VOL000NN / DataSetNN -> ".../files/DataSet N/<file>" (pattern seen in source_url values).
    # The derived URL serves DOJ's current copy, which may differ from an older batch copy;
    # the size check below catches that.
    num = None
    if batch.startswith("VOL000"):
        digits = "".join(ch for ch in batch[6:8] if ch.isdigit())
        num = int(digits) if digits else None
    elif batch.startswith("DATASET"):
        digits = "".join(ch for ch in batch[7:] if ch.isdigit())
        num = int(digits) if digits else None
    if num is None:
        return None, "none"
    return f"{DOJ_FILES}DataSet {num}/{t.original_filename}", "derived"


def quote_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(parts._replace(path=urllib.parse.quote(parts.path)))


def load_done() -> set[tuple[str, str]]:
    done = set()
    if MANIFEST.exists():
        with open(MANIFEST, newline="") as f:
            for row in csv.DictReader(f):
                ok = row["status"] == "ok" and (ROOT / row["local_path"]).exists()
                if ok or row["status"] in ("size_mismatch", "no_url"):
                    done.add((row["release_batch"], row["original_filename"]))
    return done


def append_manifest(row: dict) -> None:
    new = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def http_get(url: str, age_cookie: bool, retries: int = 4) -> tuple[int, str, bytes]:
    """GET with retries/backoff on 429 and 5xx. Returns (status, final_url, body)."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/pdf,*/*"}
    if age_cookie:
        headers["Cookie"] = AGE_COOKIE
    delay = 5.0
    for attempt in range(retries + 1):
        req = urllib.request.Request(quote_url(url), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.status, resp.geturl(), resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = float(e.headers.get("Retry-After") or delay)
                print(f"    HTTP {e.code}, retrying in {wait:.0f}s", file=sys.stderr)
                time.sleep(wait)
                delay *= 2
                continue
            return e.code, url, b""
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                print(f"    {e}, retrying in {delay:.0f}s", file=sys.stderr)
                time.sleep(delay)
                delay *= 2
                continue
            return 0, url, b""
    return 0, url, b""


def fetch(targets: list[Target], delay: float, age_cookie: bool, dry_run: bool) -> dict[str, int]:
    done = load_done()
    stats: dict[str, int] = {}
    fetched_urls: dict[str, tuple[bytes, int, str]] = {}  # same URL for several batch copies
    last_request = 0.0
    for i, t in enumerate(targets, 1):
        key = (t.release_batch, t.original_filename)
        if key in done:
            stats["skipped_done"] = stats.get("skipped_done", 0) + 1
            continue
        url, kind = derive_url(t)
        row = {
            "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "release_batch": t.release_batch, "original_filename": t.original_filename,
            "jmail_id": t.jmail_id, "url": url or "", "url_kind": kind,
            "expected_bytes": t.expected_bytes or "", "http_status": "", "bytes": "",
            "sha256": "", "local_path": "", "status": "",
        }
        if url is None:
            row["status"] = "no_url"
        elif dry_run:
            print(f"[{i}/{len(targets)}] would fetch {t.release_batch}/{t.original_filename} ({kind})")
            stats["dry_run"] = stats.get("dry_run", 0) + 1
            continue
        else:
            if url in fetched_urls:
                body, code, final = fetched_urls[url]
            else:
                wait = last_request + delay - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                code, final, body = http_get(url, age_cookie)
                last_request = time.monotonic()
                fetched_urls[url] = (body, code, final)
            row["http_status"] = code
            if "age-verify" in final:
                row["status"] = "age_gate"
            elif code != 200 or not body.startswith(b"%PDF"):
                row["status"] = f"http_{code}" if code != 200 else "not_pdf"
            else:
                row.update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
                if t.expected_bytes and len(body) != t.expected_bytes:
                    # The URL served a different copy than this batch's (typically DOJ's
                    # current version of an older batch). Don't file it under this batch.
                    row["status"] = "size_mismatch"
                else:
                    out = PDF_DIR / t.release_batch / t.original_filename
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(body)
                    row.update(local_path=out.relative_to(ROOT).as_posix(), status="ok")
        append_manifest(row)
        stats[row["status"]] = stats.get(row["status"], 0) + 1
        print(f"[{i}/{len(targets)}] {row['status']:<13} {t.release_batch}/{t.original_filename}")
        if row["status"] == "age_gate":
            print("Age gate not passed; stopping.", file=sys.stderr)
            break
    return stats


def select_targets(args) -> list[Target]:
    con = connect()
    if args.filename:
        names = ", ".join("'" + n.replace("'", "''") + "'" for n in args.filename)
        sql = f"SELECT * FROM documents WHERE original_filename IN ({names}) ORDER BY original_filename, release_batch"
    elif args.preset:
        sql = PRESETS[args.preset]
    else:
        sql = args.sql
    if args.limit:
        sql = f"SELECT * FROM ({sql}) LIMIT {int(args.limit)}"
    rel = con.sql(sql)
    cols = rel.columns
    targets = []
    for rec in rel.fetchall():
        r = dict(zip(cols, rec))
        if not str(r.get("original_filename") or "").lower().endswith(".pdf"):
            continue
        targets.append(Target(
            original_filename=r["original_filename"],
            release_batch=r.get("release_batch") or "unknown",
            jmail_id=str(r.get("id") or ""),
            source_url=r.get("source_url"),
            expected_bytes=r.get("size"),
        ))
    return targets


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--preset", choices=sorted(PRESETS))
    sel.add_argument("--filename", nargs="+", help="original_filename values, e.g. EFTA00037366.pdf")
    sel.add_argument("--sql", help="SQL over the jmail views (documents, emails_slim, ...)")
    p.add_argument("--limit", type=int, help="max rows to consider")
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests (default 1.0)")
    p.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    p.add_argument("--no-age-cookie", action="store_true", help="don't send the age-verification cookie")
    args = p.parse_args(argv)

    targets = select_targets(args)
    print(f"{len(targets)} target files")
    stats = fetch(targets, args.delay, not args.no_age_cookie, args.dry_run)
    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))


if __name__ == "__main__":
    main()
