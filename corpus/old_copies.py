"""Fetch older, replaced copies of DOJ Data Set 8 (Volume 8) files.

DOJ's URL `DataSet 8/<file>` now serves only jmail's VOL00008-OFFICIAL-DOJ-LATEST copy.
The earlier copies (jmail's VOL00008 and VOL00008-2) can still be had from:

  * DDoSecrets, which mirrors both DOJ zips of Data Set 8 ("DOJ original copy" and
    "DOJ replacement copy", ~10 GB each). The server supports HTTP Range requests, so
    single members are read out of the remote zip without downloading it: one request
    for the end of the zip, one for the central directory (cached to
    data/old_copies/index_<source>.csv), then one request per file.
  * The Wayback Machine (CDX API + raw `id_` snapshots). It rate-limits hard (HTTP 429,
    and an IP block lasting tens of minutes after too many requests), so it is a
    fallback with long delays.

A copy is filed under corpus/pdfs/<batch>/<file> and logged in corpus/manifest.csv only
when its byte size exactly equals the `size` jmail records for that batch. Anything
else goes to data/old_copies/unmatched/. Every attempt is logged in
data/old_copies/attempts.csv.

Examples
    uv run python -m corpus.old_copies --filename EFTA00037366.pdf
    uv run python -m corpus.old_copies --pilot 15
    uv run python -m corpus.old_copies --filename EFTA00037366.pdf --sources wayback
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from corpus.fetch import PDF_DIR, append_manifest
from corpus.jmail import ROOT, connect

OUT_DIR = ROOT / "data" / "old_copies"
UNMATCHED_DIR = OUT_DIR / "unmatched"
ATTEMPTS = OUT_DIR / "attempts.csv"
USER_AGENT = "unredactron-research/0.3 (polite; low volume)"

VOL8_BATCHES = ("VOL00008", "VOL00008-2", "VOL00008-OFFICIAL-DOJ-LATEST")
DOJ_DATASET8 = "https://www.justice.gov/epstein/files/DataSet 8/"

DDOSECRETS_DIR = ("https://data.ddosecrets.org/Epstein files/Jeffrey Epstein/"
                  "Epstein Files Transparency Act (H.R.4405)/")
# POLICY (2026-12-18): pre-replacement Data Set 8 copies are NOT fetched, from any source.
# DOJ replaced Data Set 8 because the original exposed victim information (letter to the
# court, US v. Maxwell, SDNY Dkt 850, 5 Feb 2026). The difference between the original and
# the replacement is therefore victim-protective by definition, and this project only
# recovers non-victim redactions (ROADMAP.md, Phase 2.5). That rules out the DDoSecrets
# "original copy" zip and Wayback snapshots of DataSet 8 taken before the replacement.
BLOCKED_SOURCES = {"ddosecrets-original", "wayback"}
ZIP_SOURCES = {
    "ddosecrets-replacement": DDOSECRETS_DIR + "DataSet 8 (DOJ replacement copy).zip",
}

WAYBACK = "https://web.archive.org"
WAYBACK_MIN_INTERVAL = 15.0   # seconds between any two web.archive.org requests
ZIP_MIN_INTERVAL = 2.0        # seconds between DDoSecrets range requests

ATTEMPT_FIELDS = ["fetched_at", "original_filename", "source", "url", "http_status",
                  "bytes", "sha256", "matched_batch", "local_path", "note"]


class RateLimited(RuntimeError):
    """Raised when a server keeps answering 429; the caller should stop."""


# ---------------------------------------------------------------- pure helpers (tested)

def quote_url(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit(parts._replace(path=urllib.parse.quote(parts.path, safe="/%")))


def doj_url(filename: str) -> str:
    return DOJ_DATASET8 + filename


def cdx_url(target: str, *, prefix: bool = False, limit: int | None = None,
            resume_key: str | None = None) -> str:
    """CDX query for one URL (or a URL prefix), JSON output, collapsed by content digest."""
    target = target.split("://", 1)[-1]
    params = [("url", target), ("output", "json"),
              ("fl", "timestamp,original,statuscode,mimetype,digest,length"),
              ("filter", "statuscode:200"), ("collapse", "digest")]
    if prefix:
        params.append(("matchType", "prefix"))
    if limit:
        params.append(("limit", str(limit)))
    if resume_key:
        params += [("showResumeKey", "true"), ("resumeKey", resume_key)]
    elif prefix:
        params.append(("showResumeKey", "true"))
    return f"{WAYBACK}/cdx/search/cdx?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)


def wayback_raw_url(timestamp: str, original: str) -> str:
    """Raw archived bytes (no Wayback toolbar or link rewriting)."""
    return f"{WAYBACK}/web/{timestamp}id_/{quote_url(original)}"


@dataclass
class Snapshot:
    timestamp: str
    original: str
    statuscode: str
    mimetype: str
    digest: str
    length: str


def parse_cdx(text: str) -> tuple[list[Snapshot], str | None]:
    """Parse CDX JSON output. Returns (snapshots, resume_key)."""
    text = text.strip()
    if not text:
        return [], None
    rows = json.loads(text)
    if not rows:
        return [], None
    header, body = rows[0], rows[1:]
    resume = None
    # With showResumeKey the last two rows are [] and [key].
    if len(body) >= 2 and body[-2] == [] and len(body[-1]) == 1:
        resume = body[-1][0]
        body = body[:-2]
    snaps = [Snapshot(**dict(zip(header, r))) for r in body if len(r) == len(header)]
    return snaps, resume


def sha1_b32(data: bytes) -> str:
    """The digest form the Wayback CDX uses (base32 of the SHA-1 of the payload)."""
    return base64.b32encode(hashlib.sha1(data).digest()).decode()


def match_batch(n_bytes: int, batch_sizes: dict[str, int | None]) -> str | None:
    """The batch whose jmail `size` equals n_bytes exactly. Older batches win ties,
    so a copy identical across batches is filed under the earliest one."""
    for batch in VOL8_BATCHES:
        if batch_sizes.get(batch) is not None and batch_sizes[batch] == n_bytes:
            return batch
    for batch, size in sorted(batch_sizes.items()):
        if batch not in VOL8_BATCHES and size == n_bytes:
            return batch
    return None


def unmatched_path(filename: str, source: str, tag: str) -> Path:
    stem, dot, ext = filename.rpartition(".")
    return UNMATCHED_DIR / f"{stem}.{source}.{tag}{dot}{ext}"


# ---------------------------------------------------------------- HTTP

class Polite:
    """Per-host minimum interval plus exponential backoff on 429 / 5xx."""

    def __init__(self, min_interval: float, max_429: int = 3, first_backoff: float = 60.0):
        self.min_interval, self.max_429, self.first_backoff = min_interval, max_429, first_backoff
        self.last = 0.0
        self.n_requests = 0
        self.n_429 = 0

    def get(self, url: str, headers: dict | None = None, timeout: int = 180) -> tuple[int, bytes]:
        backoff = self.first_backoff
        consecutive = 0
        for _ in range(6):
            wait = self.last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            h = {"User-Agent": USER_AGENT, **(headers or {})}
            req = urllib.request.Request(url, headers=h)
            self.n_requests += 1
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if "Range" in h and resp.status != 206:
                        # Server ignored Range: never pull a whole multi-GB archive.
                        self.last = time.monotonic()
                        return resp.status, b""
                    body = resp.read()
                    self.last = time.monotonic()
                    return resp.status, body
            except urllib.error.HTTPError as e:
                self.last = time.monotonic()
                if e.code == 429:
                    self.n_429 += 1
                    consecutive += 1
                    if consecutive >= self.max_429:
                        raise RateLimited(f"{consecutive} consecutive HTTP 429 from {url}")
                elif e.code not in (500, 502, 503, 504):
                    return e.code, b""
                wait = float(e.headers.get("Retry-After") or backoff)
                print(f"    HTTP {e.code}; waiting {wait:.0f}s", file=sys.stderr)
                time.sleep(wait)
                backoff *= 2
            except (urllib.error.URLError, TimeoutError) as e:
                self.last = time.monotonic()
                print(f"    {e}; waiting {backoff:.0f}s", file=sys.stderr)
                time.sleep(backoff)
                backoff *= 2
        return 0, b""


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP Range requests, enough for zipfile.

    prefetch(start, n) loads a span with one request; reads inside it are served from
    memory. Other reads fetch at least `readahead` bytes.
    """

    def __init__(self, url: str, size: int, http: Polite, readahead: int = 64 * 1024):
        self.url, self.size, self.http, self.readahead = quote_url(url), size, http, readahead
        self.pos = 0
        self.buf_start, self.buf = 0, b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _fetch(self, start: int, n: int) -> None:
        end = min(self.size, start + n) - 1
        for attempt in range(5):
            code, body = self.http.get(self.url, {"Range": f"bytes={start}-{end}"})
            if code == 206:
                break
            # The mirror occasionally answers a Range request with a full 200; that body
            # is never read (see Polite.get). Back off and ask again.
            time.sleep(5 * 2 ** attempt)
        else:
            raise IOError(f"range request got HTTP {code} for {self.url}")
        self.buf_start, self.buf = start, body

    def prefetch(self, start: int, n: int) -> None:
        self._fetch(start, n)

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if self.pos >= self.size or n == 0:
            return b""
        n = min(n, self.size - self.pos)
        off = self.pos - self.buf_start
        if not (0 <= off and off + n <= len(self.buf)):
            self._fetch(self.pos, max(n, self.readahead))
            off = 0
        out = self.buf[off:off + n]
        self.pos += len(out)
        return out

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


# ---------------------------------------------------------------- sources

@dataclass
class ZipSource:
    name: str
    url: str
    http: Polite
    _zf: zipfile.ZipFile | None = None
    _f: HttpRangeFile | None = None
    _by_name: dict[str, zipfile.ZipInfo] = field(default_factory=dict)

    def open(self) -> None:
        if self._zf is not None:
            return
        code, _ = self.http.get(quote_url(self.url), {"Range": "bytes=0-0"})
        if code != 206:
            raise IOError(f"{self.name}: no range support (HTTP {code})")
        size = head_size(self.url)
        self._f = HttpRangeFile(self.url, size, self.http)
        # Central directory: let zipfile find it, but load the tail in one large span.
        self._f.prefetch(max(0, size - 4 * 1024 * 1024), 4 * 1024 * 1024)
        self._zf = zipfile.ZipFile(self._f)
        for zi in self._zf.infolist():
            self._by_name.setdefault(zi.filename.rsplit("/", 1)[-1].upper(), zi)
        write_index(self.name, self._zf.infolist())

    def get(self, filename: str) -> tuple[str, bytes] | None:
        self.open()
        zi = self._by_name.get(filename.upper())
        if zi is None:
            return None
        # One request for local header + data (name/extra fields are short).
        self._f.prefetch(zi.header_offset, 30 + 2 * len(zi.filename) + 4096 + zi.compress_size)
        data = self._zf.read(zi)
        return f"{self.url}#{zi.filename}", data


def head_size(url: str) -> int:
    req = urllib.request.Request(quote_url(url), method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Length"])


def write_index(source: str, infos: list[zipfile.ZipInfo]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"index_{source}.csv"
    if path.exists():
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["member", "file_size", "compress_size", "crc32", "date_time"])
        for zi in infos:
            if not zi.is_dir():
                w.writerow([zi.filename, zi.file_size, zi.compress_size, f"{zi.CRC:08x}",
                            "%04d-%02d-%02dT%02d:%02d:%02d" % zi.date_time])


def wayback_copies(filename: str, http: Polite, skip_digests: set[str]) -> list[tuple[str, bytes]]:
    code, body = http.get(cdx_url(doj_url(filename)))
    if code != 200:
        return []
    snaps, _ = parse_cdx(body.decode("utf-8", "replace"))
    out = []
    for s in snaps:
        if s.digest in skip_digests or "pdf" not in s.mimetype:
            continue
        skip_digests.add(s.digest)
        url = wayback_raw_url(s.timestamp, s.original)
        code, data = http.get(url)
        if code == 200 and data.startswith(b"%PDF"):
            out.append((url, data))
    return out


# ---------------------------------------------------------------- filing

def batch_rows(con, filename: str) -> dict[str, tuple[str, int | None]]:
    rows = con.execute(
        "SELECT release_batch, id, size FROM documents WHERE original_filename = ?", [filename]
    ).fetchall()
    return {b: (str(i), s) for b, i, s in rows}


def log_attempt(row: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new = not ATTEMPTS.exists()
    with open(ATTEMPTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ATTEMPT_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def file_copy(filename: str, source: str, url: str, data: bytes,
              batches: dict[str, tuple[str, int | None]], url_kind: str) -> str | None:
    """Save one obtained copy. Returns the matched batch or None."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sha = hashlib.sha256(data).hexdigest()
    batch = match_batch(len(data), {b: s for b, (_, s) in batches.items()})
    if batch:
        out = PDF_DIR / batch / filename
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            append_manifest({
                "fetched_at": now, "release_batch": batch, "original_filename": filename,
                "jmail_id": batches[batch][0], "url": url, "url_kind": url_kind, "status": "ok",
                "http_status": 200, "bytes": len(data), "expected_bytes": batches[batch][1],
                "sha256": sha, "local_path": out.relative_to(ROOT).as_posix(),
            })
            note = "saved"
        else:
            note = "already_present"
    else:
        out = unmatched_path(filename, source, sha[:12])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        note = "size_unmatched"
    log_attempt({"fetched_at": now, "original_filename": filename, "source": source, "url": url,
                 "http_status": 200, "bytes": len(data), "sha256": sha,
                 "matched_batch": batch or "", "local_path": out.relative_to(ROOT).as_posix(),
                 "note": note})
    return batch


def fetch_old_copies(filenames: list[str], sources: list[str]) -> dict[str, int]:
    con = connect()
    stats: dict[str, int] = {}
    zip_http = Polite(ZIP_MIN_INTERVAL)
    wb_http = Polite(WAYBACK_MIN_INTERVAL)
    zips = {s: ZipSource(s, ZIP_SOURCES[s], zip_http) for s in sources if s in ZIP_SOURCES}
    if BLOCKED_SOURCES & set(sources):
        raise SystemExit(f"blocked by policy: {sorted(BLOCKED_SOURCES & set(sources))} (see BLOCKED_SOURCES)")
    wayback_ok = False
    for i, fn in enumerate(filenames, 1):
        batches = batch_rows(con, fn)
        got = []
        for name, zs in zips.items():
            try:
                r = zs.get(fn)
            except Exception as e:  # keep going with other sources
                print(f"    {name}: {e}", file=sys.stderr)
                r = None
            if r is None:
                stats[f"{name}:missing"] = stats.get(f"{name}:missing", 0) + 1
                continue
            got.append(file_copy(fn, name, r[0], r[1], batches, "ddosecrets_zip"))
            stats[f"{name}:{got[-1] or 'unmatched'}"] = stats.get(f"{name}:{got[-1] or 'unmatched'}", 0) + 1
        if wayback_ok:
            skip = set()
            current = PDF_DIR / "VOL00008-OFFICIAL-DOJ-LATEST" / fn
            if current.exists():
                skip.add(sha1_b32(current.read_bytes()))
            try:
                for url, data in wayback_copies(fn, wb_http, skip):
                    b = file_copy(fn, "wayback", url, data, batches, "wayback")
                    stats[f"wayback:{b or 'unmatched'}"] = stats.get(f"wayback:{b or 'unmatched'}", 0) + 1
            except RateLimited as e:
                print(f"    wayback: {e}; disabling wayback for this run", file=sys.stderr)
                stats["wayback:rate_limited"] = 1
                wayback_ok = False
        print(f"[{i}/{len(filenames)}] {fn}: {', '.join(b or 'unmatched' for b in got) or '-'}")
    stats["zip_requests"] = zip_http.n_requests
    stats["wayback_requests"] = wb_http.n_requests
    stats["wayback_429"] = wb_http.n_429
    return stats


PILOT_SQL = """
    -- single-page files whose VOL00008-2 copy differs in size from DOJ's current copy
    SELECT a.original_filename
    FROM documents a JOIN documents c USING (original_filename)
    WHERE a.release_batch = 'VOL00008-2' AND c.release_batch = 'VOL00008-OFFICIAL-DOJ-LATEST'
      AND a.page_count = 1 AND a.size <> c.size
    ORDER BY hash(a.original_filename)
    LIMIT ?
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--filename", nargs="+")
    sel.add_argument("--pilot", type=int, help="N single-page files whose copies differ")
    p.add_argument("--sources", nargs="+", default=list(ZIP_SOURCES),
                   choices=list(ZIP_SOURCES))
    args = p.parse_args(argv)
    names = args.filename or [r[0] for r in connect().execute(PILOT_SQL, [args.pilot]).fetchall()]
    print(f"{len(names)} files; sources: {', '.join(args.sources)}")
    stats = fetch_old_copies(names, args.sources)
    print("summary:", ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))


if __name__ == "__main__":
    main()
