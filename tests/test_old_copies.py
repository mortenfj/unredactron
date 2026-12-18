import io
import json
import urllib.parse
import zipfile

from corpus.old_copies import (
    HttpRangeFile, cdx_url, doj_url, match_batch, parse_cdx, sha1_b32, unmatched_path,
    wayback_raw_url,
)

SIZES = {"VOL00008": 111, "VOL00008-2": 1489054, "VOL00008-OFFICIAL-DOJ-LATEST": 34632}


def test_match_batch_exact_only():
    assert match_batch(1489054, SIZES) == "VOL00008-2"
    assert match_batch(34632, SIZES) == "VOL00008-OFFICIAL-DOJ-LATEST"
    assert match_batch(1489055, SIZES) is None
    assert match_batch(34632, {"VOL00008-2": None}) is None


def test_match_batch_prefers_oldest_on_tie():
    assert match_batch(5, {"VOL00008-OFFICIAL-DOJ-LATEST": 5, "VOL00008-2": 5}) == "VOL00008-2"


def test_doj_and_wayback_urls():
    assert doj_url("EFTA00037366.pdf") == "https://www.justice.gov/epstein/files/DataSet 8/EFTA00037366.pdf"
    assert wayback_raw_url("20251223010203", doj_url("EFTA00037366.pdf")) == (
        "https://web.archive.org/web/20251223010203id_/"
        "https://www.justice.gov/epstein/files/DataSet%208/EFTA00037366.pdf")
    # already-encoded originals from the CDX are not double-encoded
    assert "DataSet%208" in wayback_raw_url("1", "https://www.justice.gov/epstein/files/DataSet%208/a.pdf")


def test_cdx_url_params():
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(cdx_url(doj_url("a.pdf"))).query))
    assert q["url"] == "www.justice.gov/epstein/files/DataSet 8/a.pdf"
    assert q["output"] == "json" and q["collapse"] == "digest"
    assert "matchType" not in q
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(cdx_url("x/", prefix=True)).query))
    assert q["matchType"] == "prefix" and q["showResumeKey"] == "true"


def test_parse_cdx_with_resume_key():
    rows = [["timestamp", "original", "statuscode", "mimetype", "digest", "length"],
            ["20251223", "https://x/a.pdf", "200", "application/pdf", "ABC", "100"],
            [], ["resume123"]]
    snaps, key = parse_cdx(json.dumps(rows))
    assert key == "resume123" and len(snaps) == 1 and snaps[0].digest == "ABC"
    assert parse_cdx("") == ([], None)


def test_sha1_b32_known_value():
    assert sha1_b32(b"") == "3I42H3S6NNFQ2MSVX7XZKYAYSCX5QBYJ"


def test_unmatched_path_keeps_extension():
    p = unmatched_path("EFTA1.pdf", "wayback", "abc")
    assert p.name == "EFTA1.wayback.abc.pdf" and p.parent.name == "unmatched"


class FakeHttp:
    """Serves Range requests from an in-memory blob."""

    def __init__(self, blob):
        self.blob, self.n_requests = blob, 0

    def get(self, url, headers=None, timeout=0):
        self.n_requests += 1
        a, b = headers["Range"].removeprefix("bytes=").split("-")
        return 206, self.blob[int(a):int(b) + 1]


def test_http_range_file_reads_zip_members():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("VOL00008/IMAGES/0001/EFTA1.pdf", b"%PDF-1.4 one" * 100)
        z.writestr("VOL00008/IMAGES/0001/EFTA2.pdf", b"%PDF-1.4 two")
    blob = buf.getvalue()
    http = FakeHttp(blob)
    f = HttpRangeFile("https://x/y z.zip", len(blob), http, readahead=16)
    zf = zipfile.ZipFile(f)
    zi = zf.getinfo("VOL00008/IMAGES/0001/EFTA1.pdf")
    f.prefetch(zi.header_offset, 30 + 2 * len(zi.filename) + 4096 + zi.compress_size)
    before = http.n_requests
    assert zf.read(zi) == b"%PDF-1.4 one" * 100
    assert http.n_requests == before  # served from the prefetched span
    assert f.url == "https://x/y%20z.zip"
