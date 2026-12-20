"""Viewer security and purpose-gate tests. Synthetic data only."""
from __future__ import annotations

import io
import json
import sqlite3
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ingest import db as dbm
from viewer import app as vapp
from viewer import data

SHA = "a" * 64
LOGIN = "tester@example.com"


def _make_db(path, purposes):
    con = dbm.connect(path)  # creates the real schema
    img_h = max(60, 20 + 20 * len(purposes))
    img = np.full((img_h, 120), 255, np.uint8)
    for i, _ in enumerate(purposes):
        img[10 + i * 20:22 + i * 20, 20:80] = 0
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    with con:
        con.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                    (SHA, "synthetic.pdf", "synthetic.pdf", 1, 1, 1, 0.0))
        con.execute("INSERT INTO pages (doc_sha256, page_no, page_w, page_h, img_w, img_h, "
                    "colorspace, is_gray_native, img_ext, img_bytes) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (SHA, 0, 90.0, img_h * 0.75, 120, img_h, "DeviceGray", 1, "png", buf.getvalue()))
        con.execute("INSERT INTO words (doc_sha256, page_no, idx, text, x0, y0, x1, y1, line_id) "
                    "VALUES (?,0,0,'Lorem',2,10,18,22,0)", (SHA,))
        for i, _ in enumerate(purposes):
            prof = {"bg": 255.0, "black": 0.0, "left": [[10 + i * 20, 20, 255.0, 0.0]],
                    "right": [[10 + i * 20, 79, 0.0, 255.0]]}
            con.execute(
                "INSERT INTO bars (doc_sha256, page_no, idx, x, y, w, h, left_px, right_px, top_px, "
                "bottom_px, fill, n_parts, parts, line_id, left_word, left_word_text, left_gap, "
                "edge_profiles) VALUES (?,0,?,20,?,60,12,20.0,80.0,?,?,1.0,1,'[]',0,0,'Lorem',2.0,?)",
                (SHA, i, 10 + i * 20, 10.0 + i * 20, 22.0 + i * 20, json.dumps(prof)))
        if any(p is not None for p in purposes):
            con.execute("ALTER TABLE bars ADD COLUMN purpose TEXT")
            for i, p in enumerate(purposes):
                con.execute("UPDATE bars SET purpose=? WHERE idx=?", (p, i))
    con.close()


@pytest.fixture
def server(tmp_path):
    db = tmp_path / "t.db"
    _make_db(db, ["victim_likely", "non_victim_likely", "uncertain"])
    cfg = vapp.Config(port=0, db=db, manifest=tmp_path / "none.csv", allowed_logins={LOGIN})
    srv = vapp.make_server(cfg)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, cfg
    srv.shutdown()
    srv.server_close()


def get(srv, path, headers=None):
    port = srv.server_address[1]
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


AUTH = {"Tailscale-User-Login": LOGIN}


def test_binds_loopback_only(server):
    srv, _ = server
    assert vapp.HOST == "127.0.0.1"
    assert srv.server_address[0] == "127.0.0.1"


def test_403_without_header(server):
    srv, _ = server
    for path in ("/", "/docs", f"/img/{SHA}/0", f"/api/page/{SHA}/0", "/static/page.js"):
        assert get(srv, path)[0] == 403


def test_403_unknown_login(server):
    srv, _ = server
    assert get(srv, "/", {"Tailscale-User-Login": "intruder@example.com"})[0] == 403


def test_403_foreign_host_header(server):
    srv, _ = server
    assert get(srv, "/", {**AUTH, "Host": "attacker.example"})[0] == 403


def test_200_with_allowlisted_login(server):
    srv, _ = server
    for path in ("/", "/docs", f"/page/{SHA}/0", f"/img/{SHA}/0", f"/api/page/{SHA}/0",
                 "/static/page.js", f"/crop/{SHA}/0/1.png"):
        code, _ = get(srv, path, AUTH)
        assert code == 200, path
    code, body = get(srv, f"/api/page/{SHA}/0", {"Tailscale-User-Login": LOGIN.upper()})
    assert code == 200


def test_dev_insecure_local_skips_login(server):
    srv, cfg = server
    cfg.dev_insecure_local = True
    assert get(srv, "/")[0] == 200
    assert get(srv, "/", {"Host": "attacker.example"})[0] == 403  # host check still on


def test_require_login_off(server):
    srv, cfg = server
    cfg.require_login = False
    assert get(srv, "/")[0] == 200
    assert get(srv, "/", {"Host": f"{vapp.TAILNET[0x10203]}:8765"})[0] == 200   # literal tailnet IP
    assert get(srv, "/", {"Host": "attacker.example"})[0] == 403   # host check still on
    assert get(srv, "/", {"Host": "203.0.113.5:8765"})[0] == 403   # non-tailnet IP
    assert get(srv, "/", {"Host": "viewer.lan"})[0] == 403
    cfg.allowed_hosts = ("viewer.lan",)
    assert get(srv, "/", {"Host": "viewer.lan"})[0] == 200
    _, body = get(srv, f"/api/page/{SHA}/0")                       # grey boxes still enforced
    assert json.loads(body)["bars"][0]["restricted"] is True


def test_config_login_flag(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('[server]\nbind = "0.0.0.0"\n[access]\nrequire_login = false\nallowed_hosts = ["Viewer.LAN"]\n')
    cfg = vapp.load_config(f)
    assert cfg.bind == "0.0.0.0" and cfg.require_login is False and cfg.allowed_hosts == ("viewer.lan",)
    assert vapp.load_config(tmp_path / "missing.toml").require_login is True


def test_grey_box_rule(server):
    srv, _ = server
    _, body = get(srv, f"/api/page/{SHA}/0", AUTH)
    bars = {b["idx"]: b for b in json.loads(body)["bars"]}
    for i in (0, 2):  # victim_likely, uncertain
        assert bars[i]["restricted"] is True
        assert set(bars[i]) == {"idx", "x", "y", "w", "h", "purpose", "restricted"}
    assert bars[1]["restricted"] is False and "left_px" in bars[1]

    for i in (0, 2):
        code, body = get(srv, f"/api/bar/{SHA}/0/{i}", AUTH)
        d = json.loads(body)
        assert code == 200 and d["restricted"] is True
        for k in ("crop_box", "sections", "edges", "left_word", "line_text", "row_profile"):
            assert k not in d
        assert b"Lorem" not in body
        assert get(srv, f"/crop/{SHA}/0/{i}.png", AUTH)[0] == 403

    code, body = get(srv, f"/api/bar/{SHA}/0/1", AUTH)
    d = json.loads(body)
    assert d["restricted"] is False and d["crop_box"] and d["left_word"]["text"] == "Lorem"
    assert {s["key"]: s["status"] for s in d["sections"]}["candidates"] == "not_available"


def test_unclassified_and_unknown_purpose(tmp_path):
    db = tmp_path / "u.db"
    _make_db(db, [None, None])  # no purpose column at all
    con = data.connect_ro(db)
    assert all(b["purpose"] == "unclassified" and not b["restricted"]
               for b in data.page_bars(con, SHA, 0))
    d = data.bar_detail(con, SHA, 0, 0)
    from viewer import sections
    secs = {s["key"]: s["status"] for s in sections.bar_sections(con, SHA, 0, 0, d["purpose"])}
    assert secs["candidates"] == "withheld" and secs["overlay"] == "withheld"
    assert data.dashboard(con, tmp_path / "none.csv")["purpose"] == {"unclassified": 2}
    con.close()
    assert data.normalize_purpose("something_new") == "uncertain"
    assert data.normalize_purpose("") == "unclassified"


def test_bar_purpose_table(tmp_path):
    db = tmp_path / "p.db"
    _make_db(db, [None])
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE bar_purpose (doc_sha256, page_no, idx, purpose, reasons)")
    con.execute("INSERT INTO bar_purpose VALUES (?,0,0,'victim_likely','synthetic')", (SHA,))
    con.commit()
    con.close()
    con = data.connect_ro(db)
    assert data.page_bars(con, SHA, 0)[0]["restricted"] is True
    assert data.bar_crop_png(con, SHA, 0, 0, 4) is None
    con.close()


def test_env_overrides():
    from viewer.__main__ import apply_env
    cfg = vapp.Config()
    apply_env(cfg, {"VIEWER_BIND": "0.0.0.0", "VIEWER_PORT": "9000", "VIEWER_REQUIRE_LOGIN": "false",
                    "VIEWER_ALLOWED_HOSTS": "a, B"})
    assert (cfg.bind, cfg.port, cfg.require_login, cfg.allowed_hosts) == ("0.0.0.0", 9000, False, ("a", "b"))
    with pytest.raises(SystemExit):
        apply_env(cfg, {"VIEWER_REQUIRE_LOGIN": "off-ish"})


def test_aggregate_counts(tmp_path):
    db = tmp_path / "a.db"
    _make_db(db, ["victim_likely", "non_victim_likely", "uncertain"])
    con = data.connect_ro(db)
    d = data.dashboard(con, tmp_path / "none.csv")
    assert d["purpose_line"]["non_victim_likely"] == {"on_line": 1, "standalone": 0}
    assert d["docs_with_bars"] == 1
    hist = {h["label"]: h["pages"] for h in d["bars_per_page"]}
    assert hist["2-3"] == 1 and sum(hist.values()) == d["pages"]
    doc = data.documents(con)[0]
    assert (doc["n_bars"], doc["n_open"], doc["n_restricted"]) == (3, 1, 2)
    assert data.doc_page_counts(con, SHA) == [{"page_no": 0, "n_bars": 3, "n_restricted": 2}]
    con.close()


def test_pages_render_without_restricted_details(server):
    srv, _ = server
    code, body = get(srv, f"/page/{SHA}/0", AUTH)
    assert code == 200 and b"Lorem" not in body
    code, body = get(srv, "/", AUTH)
    assert code == 200 and b"withheld" in body


def test_staff_privacy_is_restricted():
    # owner decision 2026-12-18: staff_privacy bars are skipped like uncertain
    assert data.is_restricted("staff_privacy")
    assert data.is_restricted("victim_likely") and data.is_restricted("uncertain")
    assert not data.is_restricted("non_victim_likely")


def test_how_page(server):
    srv, cfg = server
    assert get(srv, "/how")[0] == 403                                      # no login header
    assert get(srv, "/how", {"Tailscale-User-Login": "intruder@example.com"})[0] == 403
    assert get(srv, "/how", {**AUTH, "Host": "attacker.example"})[0] == 403
    code, body = get(srv, "/how", AUTH)
    assert code == 200 and b"How it works" in body
    # counts only: nothing about any single document, bar or its context
    for leak in (b"Lorem", b"synthetic.pdf", SHA.encode(), b"/crop/", b"/img/", b"/api/"):
        assert leak not in body
    assert b"style=" not in body                                           # CSP: no inline styles
    assert b"<script" not in body
    assert b"href='/how'" in get(srv, "/", AUTH)[1]                        # dashboard links to it
    cfg.require_login = False
    assert get(srv, "/how", {"Host": "attacker.example"})[0] == 403        # host check still on


# ------------------------------------------------------------------ candidates (Phase 3)
CAND_PURPOSES = ["victim_likely", "non_victim_likely", "uncertain", "staff_privacy", None]  # idx 4: unclassified
NV = 1
# distinctive synthetic strings per bar; only the non_victim_likely one may ever be served
CAND_TEXT = {0: "Zebediah Vexwold", 1: "Harold Quimby", 2: "Ottoline Brackstone", 3: "Percival Thrumpkin",
             4: "Wilhelmina Gorse"}


def _cand_json(i, extra=False):
    rows = [{"text": CAND_TEXT[i], "err": 0.12, "source": "lexicon", "person": f"p{i}", "prior": 3.5,
             "fits": True, "context_person": i == NV},
            {"text": f"{CAND_TEXT[i]}x", "err": -0.31, "source": "jmail", "person": f"q{i}", "prior": 1.0,
             "fits": True, "context_person": False},
            {"text": f"{CAND_TEXT[i]}@example.com", "err": 4.2, "source": "jmail", "person": f"r{i}",
             "prior": 0.5, "fits": False, "context_person": False}]
    if extra:
        rows[0]["pixel_llr"] = 2.75
    return json.dumps(rows)


def _make_cand_db(path, purpose_table=True):
    _make_db(path, [None] * len(CAND_PURPOSES))
    con = sqlite3.connect(path)
    if purpose_table:
        con.execute("CREATE TABLE bar_purpose (doc_sha256, page_no, idx, purpose, reasons)")
        for i, p in enumerate(CAND_PURPOSES):
            if p is not None:
                con.execute("INSERT INTO bar_purpose VALUES (?,0,?,?,'synthetic')", (SHA, i, p))
    from candidates.generate import SCHEMA
    con.executescript(SCHEMA)
    for i in range(len(CAND_PURPOSES)):
        con.execute("INSERT INTO bar_candidates (doc_sha256, page_no, idx, slot, status, font, size_px, gap_px, "
                    "sigma_px, tol_px, prefix, suffix, gap_status, pool_size, n_fit, n_fit_by_source, "
                    "context_persons, n_fit_context, candidates, method, updated_at) "
                    "VALUES (?,0,?,'name','ok','times',16.0,58.5,0.2,0.5,' ','','ok',100,2,?,1,1,?,'t',0)",
                    (SHA, i, json.dumps({"lexicon": 1, "jmail": 1}), _cand_json(i, extra=i == NV)))
    con.commit()
    con.close()


@pytest.fixture
def cand_server(tmp_path):
    db = tmp_path / "c.db"
    _make_cand_db(db)
    cfg = vapp.Config(port=0, db=db, manifest=tmp_path / "none.csv", allowed_logins={LOGIN})
    srv = vapp.make_server(cfg)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, cfg, db
    srv.shutdown()
    srv.server_close()


def _leaks(body: bytes) -> list[str]:
    return [t for i, t in CAND_TEXT.items() if i != NV and t.encode() in body]


def test_candidates_data_layer_gate(tmp_path):
    db = tmp_path / "c.db"
    _make_cand_db(db)
    con = data.connect_ro(db)
    for i in range(len(CAND_PURPOSES)):
        got = data.bar_candidates(con, SHA, 0, i)
        assert (got is not None) == (i == NV), i
    d = data.bar_candidates(con, SHA, 0, NV)
    assert [c["text"] for c in d["candidates"]][:1] == ["Harold Quimby"]
    assert d["extra_scores"] == ["pixel_llr"]
    assert [c["evidence_label"] for c in d["candidates"]] == ["Fits (width only)", "Fits (width only)",
                                                              "Does not fit"]
    lst = data.candidate_bars(con)
    assert [(b["idx"], b["top"]) for b in lst] == [(NV, "Harold Quimby")]
    from viewer import overlay
    for i in range(len(CAND_PURPOSES)):
        assert (overlay.overlay_png(con, SHA, 0, i, 1, 2) is not None) == (i == NV), i
    con.close()


def test_candidates_without_purpose_source(tmp_path):
    db = tmp_path / "n.db"
    _make_cand_db(db, purpose_table=False)   # every bar unclassified
    con = data.connect_ro(db)
    assert data.candidate_bars(con) == []
    assert all(data.bar_candidates(con, SHA, 0, i) is None for i in range(len(CAND_PURPOSES)))
    con.close()


def test_candidates_never_served_for_restricted_bars(cand_server):
    srv, _, _ = cand_server
    pages = ["/", "/docs", "/how", "/candidates", f"/page/{SHA}/0", f"/api/page/{SHA}/0"] + \
        [f"/api/bar/{SHA}/0/{i}" for i in range(len(CAND_PURPOSES))]
    for path in pages:
        code, body = get(srv, path, AUTH)
        assert code == 200, path
        assert not _leaks(body), (path, _leaks(body))
    for i in range(len(CAND_PURPOSES)):
        code, body = get(srv, f"/api/bar/{SHA}/0/{i}", AUTH)
        d = json.loads(body)
        if i == NV:
            secs = {s["key"]: s for s in d["sections"]}
            assert secs["candidates"]["status"] == "ok" and secs["overlay"]["status"] == "ok"
            assert secs["candidates"]["data"]["candidates"][0]["text"] == "Harold Quimby"
            assert secs["candidates"]["data"]["candidates"][0]["pixel_llr"] == 2.75
            assert secs["overlay"]["data"]["available"] is True
        elif "sections" in d:  # unclassified: panel open, candidate sections withheld
            assert i == 4
            secs = {s["key"]: s for s in d["sections"]}
            assert secs["candidates"]["status"] == "withheld" and "data" not in secs["candidates"]
            assert secs["overlay"]["status"] == "withheld"
        else:
            assert d["restricted"] is True
        for rank in (1, 2, 3):
            code, png = get(srv, f"/overlay/{SHA}/0/{i}/{rank}.png", AUTH)
            if i == NV:
                assert code == 200 and png[:8] == b"\x89PNG\r\n\x1a\n"
                assert Image.open(io.BytesIO(png)).width % 4 == 0
            else:
                assert code == 403, (i, rank)
                assert not _leaks(png)
    for i in range(len(CAND_PURPOSES)):        # on-page mode: same gate, transparent crop layer
        code, png = get(srv, f"/overlay/{SHA}/0/{i}/1.png?scale=6&mode=page", AUTH)
        if i == NV:
            im = Image.open(io.BytesIO(png))
            assert code == 200 and im.mode == "RGBA" and im.getpixel((0, 0))[3] == 0
        else:
            assert code == 403 and not _leaks(png), i
    for i in range(len(CAND_PURPOSES)):        # snap to edge ink (image and info JSON): same gate
        for q in ("snap=1", "snap=1&mode=page", "snap=1&info=1"):
            code, body = get(srv, f"/overlay/{SHA}/0/{i}/1.png?{q}", AUTH)
            if i == NV:
                assert code == 200, q
                if "info" in q:
                    assert "snap" in json.loads(body)
            else:
                assert code == 403 and not _leaks(body), (i, q)
    for i in range(len(CAND_PURPOSES)):        # edge enhancement: same gate
        for m in ("unmix", "residual", "gamma"):
            code, png = get(srv, f"/enhance/{SHA}/0/{i}.png?method={m}&k=0.6", AUTH)
            if i == NV:
                assert code == 200 and png[:8] == b"\x89PNG\r\n\x1a\n", m
            else:
                assert code == 403 and not _leaks(png), (i, m)
    assert get(srv, f"/enhance/{SHA}/0/{NV}.png?method=bogus", AUTH)[0] == 404
    assert get(srv, f"/enhance/{SHA}/0/{NV}.png")[0] == 403                          # login still required
    assert get(srv, f"/overlay/{SHA}/0/{NV}/99.png", AUTH)[0] == 404
    assert get(srv, f"/overlay/{SHA}/0/{NV}/1.png")[0] == 403                       # login still required
    assert get(srv, f"/overlay/{SHA}/0/{NV}/1.png", {**AUTH, "Host": "attacker.example"})[0] == 403


def test_candidates_page(cand_server):
    srv, cfg, _ = cand_server
    assert get(srv, "/candidates")[0] == 403
    assert get(srv, "/candidates", {**AUTH, "Host": "attacker.example"})[0] == 403
    code, body = get(srv, "/candidates", AUTH)
    assert code == 200
    assert b"Harold Quimby" in body and f"/page/{SHA}/0#bar-{NV}".encode() in body
    assert b"width alone cannot identify the text" in body
    for word in (b"confirmed", b"recovered", b"Confirmed", b"Recovered"):
        assert word not in body
    assert b"style=" not in body and b"<script>" not in body
    assert b"href='/candidates'" in get(srv, "/", AUTH)[1]                         # nav + overview link
    js = get(srv, "/static/candidates.js", AUTH)
    assert js[0] == 200


def test_candidates_top_shown_when_ambiguous(tmp_path):
    """List page: the stored top candidate is always shown; ambiguity is marked next to it."""
    db = tmp_path / "c.db"
    _make_cand_db(db)
    con = sqlite3.connect(db)
    con.execute("UPDATE bar_candidates SET n_fit = 21 WHERE idx = ?", (NV,))
    con.commit()
    con.close()
    con = data.connect_ro(db)
    top = data.candidate_bars(con)[0]
    assert top["top"] == "Harold Quimby" and top["top_ambiguous"] is True
    html = vapp.render_candidates(con)
    assert "Harold Quimby" in html and "1 of 21" in html and not _leaks(html.encode())
    con.close()


def test_overlay_fonts_match_renderer():
    from viewer import overlay
    autofit = pytest.importorskip("render.autofit")
    assert set(overlay.FONT_FILES) == set(autofit.FONTS)
    for k, p in autofit.FONTS.items():
        assert overlay.FONT_FILES[k].name == p.rsplit("/", 1)[-1], k


def test_candidate_trust_tiers():
    from viewer.data import _evidence, _tier
    assert _tier({"fits": True, "tier": "supported"}) == "supported"
    assert _evidence({"fits": True, "tier": "plausible"}) == "Plausible"
    assert _evidence({"fits": True}) == "Fits (width only)"            # rows from before tiers
    assert _evidence({"fits": True, "tier": "bogus"}) == "Fits (width only)"
    assert _evidence({"fits": False, "tier": "near_miss"}) == "Does not fit"


# Stored candidate keys the panel shows in a named column (viewer/static/page.js renderCandidates). Every key in
# CAND_KNOWN_KEYS must be here or in CAND_INTERNAL_KEYS, so no finding is silently dropped from the table.
CAND_COLUMN_KEYS = {"text", "tier", "score", "loglik_ratio", "posterior", "best_offset_px", "err", "context_person",
                    "person_on_page", "n_docs", "person", "fits", "prior", "source"}
CAND_INTERNAL_KEYS = {"evidence"}   # legacy name of tier (pre cand-v4 rows), shown through the trust column


def test_candidate_known_keys_all_have_columns():
    from viewer.data import CAND_KNOWN_KEYS
    assert CAND_KNOWN_KEYS <= CAND_COLUMN_KEYS | CAND_INTERNAL_KEYS
    js = (Path(vapp.__file__).parent / "static" / "page.js").read_text()
    for k in CAND_COLUMN_KEYS - {"text", "tier", "fits", "context_person", "person_on_page"}:
        assert f"c.{k}" in js, k


def test_draw_size_measured_from_visible_words_on_untrusted_fit():
    import sqlite3
    from viewer import overlay
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE words (doc_sha256, page_no, idx, text, x0, y0, x1, y1, block, line, wordno, line_id)")
    f = overlay._font("times", 100.0)
    if f is None:
        return
    for i, t in enumerate(["Sample", "Words"]):          # drawn at a true size of 12 px
        w = overlay._length(f, t) * 0.12
        con.execute("INSERT INTO words (doc_sha256, page_no, text, x0, y0, x1, y1) VALUES ('s', 0, ?, ?, 100, ?, 112)",
                    (t, 10 + 80 * i, 10 + 80 * i + w))
    bar = {"x": 200, "y": 99, "w": 60, "h": 15}
    size, note = overlay.draw_size(con, "s", 0, bar, {"font": "times", "size_px": 16.0, "fit_quality": "poor"})
    assert abs(size - 12.0) < 0.05 and "measured" in note
    size, note = overlay.draw_size(con, "s", 0, bar, {"font": "times", "size_px": 16.0, "fit_quality": "exact"})
    assert size == 16.0 and note == ""


def test_placement_keeps_drawn_ink_inside_the_bar():
    """Deliberate approximation on untrusted fits (owner's request): the panel labels it and shows the
    stored numbers next to it (see test_overlay_info_matches_png_and_reports_stored)."""
    import sqlite3
    from viewer import overlay
    f = overlay._font("times", 14.0)
    if f is None:
        return
    bar = {"x": 100, "y": 50, "w": 120, "h": 16, "left_px": 100.0, "right_px": 220.0, "bottom_px": 66.0}
    cand = {"font": "times", "size_px": 14.0, "gap_px": 120.0, "gap_status": "line_end",
            "left_px": 90.0, "text_for_bounds": "Sample Text"}            # pen 10 px left of the bar, no space
    pl = overlay.placement(sqlite3.connect(":memory:"), "s", 0, 0, cand, bar, 14.0)
    ink_l = pl["left_pen"] + f.getbbox("Sample Text", anchor="ls")[0]
    assert abs(ink_l - 100.0) < 0.01 and "moved right" in pl["note"]
    pl = overlay.placement(sqlite3.connect(":memory:"), "s", 0, 0, {**cand, "left_px": 99.5, "text_for_bounds": " Sample"}, bar, 14.0)
    assert pl["left_pen"] == 99.5 and "moved" not in pl["note"]      # space + bearing: ink already inside


# ------------------------------------------------------------------ findings display fidelity
def _findings_db(tmp_path):
    """Cleared bar NV with every stored field a finding can carry (synthetic values and names)."""
    db = tmp_path / "f.db"
    _make_cand_db(db)
    rows = [{"text": "Quentin Marbleford", "err": 0.051, "source": "corpus_flank", "person": "pc", "prior": 0.0,
             "fits": True, "tier": "corroborated", "n_docs": 2},
            {"text": "Harold Quimby", "err": 0.123, "source": "lexicon", "person": "p1", "prior": 3.5, "fits": True,
             "tier": "supported", "context_person": True, "n_docs": 4, "score": -1.234, "loglik_ratio": 0.437,
             "best_offset_px": 0.1235, "posterior": 0.61234},
            {"text": "Harold Quimbyx", "err": -0.311, "source": "jmail", "person": "q1", "prior": 1.0, "fits": True,
             "tier": "width_only", "n_docs": 0, "score": -5.5, "loglik_ratio": -0.2, "best_offset_px": -0.5,
             "posterior": 0.1},
            {"text": "Harold Quimby@example.com", "err": 4.2, "source": "jmail", "person": "r1", "prior": 0.5,
             "fits": False}]
    con = sqlite3.connect(db)
    have = {r[1] for r in con.execute("PRAGMA table_info(bar_candidates)")}
    for col, typ in (("n_fit_by_tier", "TEXT"), ("pixel_method", "TEXT"), ("pixel_n_scored", "INTEGER"),
                     ("left_px", "REAL"), ("right_px", "REAL"), ("fit_quality", "TEXT"), ("pixel_status", "TEXT")):
        if col not in have:                                      # columns the generator adds by migration
            con.execute(f"ALTER TABLE bar_candidates ADD COLUMN {col} {typ}")
    con.execute("UPDATE bar_candidates SET candidates=?, n_fit=40, n_fit_by_tier=?, pixel_method='pix-test', "
                "pixel_n_scored=2, left_px=20.25, right_px=78.75, fit_quality='poor', suffix=' ' WHERE idx=?",
                (json.dumps(rows), json.dumps({"corroborated": 1, "supported": 1, "width_only": 38}), NV))
    con.execute("UPDATE bar_purpose SET reasons=? WHERE idx=?",
                (json.dumps({"reasons": ["rule:test"], "llm": {"purpose": "non_victim_likely", "confidence": 0.9,
                                                              "role": "synthetic role", "reason": "synthetic"}}), NV))
    con.execute("CREATE TABLE bar_gap (doc_sha256, page_no, idx, status, font, size_px, baseline, left_pen, "
                "right_pen, gap_px)")
    for i in range(len(CAND_PURPOSES)):
        con.execute("INSERT INTO bar_gap VALUES (?,0,?,'ok','times',16.0,20,20.0,78.5,58.5)", (SHA, i))
    con.commit()
    con.close()
    return db


def test_api_shows_every_stored_finding(tmp_path):
    db = _findings_db(tmp_path)
    con = data.connect_ro(db)
    from viewer import sections
    secs = {s["key"]: s for s in sections.bar_sections(con, SHA, 0, NV, "non_victim_likely")}
    d = secs["candidates"]["data"]
    c1 = d["candidates"][1]
    for k, v in (("score", -1.234), ("posterior", 0.61234), ("best_offset_px", 0.1235), ("person", "p1"),
                 ("loglik_ratio", 0.437), ("err", 0.123)):
        assert c1[k] == v, k                                   # exactly as stored, no rounding
    assert [c["evidence_tier"] for c in d["candidates"]] == ["corroborated", "supported", "width_only", "none"]
    assert d["pixel_method"] == "pix-test" and d["pixel_n_scored"] == 2
    assert d["n_stored"] == 4 and d["n_stored_fit"] == 3 and d["n_fit"] == 40
    assert d["n_fit_by_tier"]["corroborated"] == 1
    assert d["suffix"] == " " and d["left_px"] == 20.25
    # purpose section: stored reasons JSON round-trips
    p = secs["purpose"]
    assert p["status"] == "ok" and p["data"]["label"] == "non_victim_likely"
    assert p["data"]["reasons"] == ["rule:test"] and p["data"]["llm"]["role"] == "synthetic role"
    # gap section: gap table next to the candidate pens; right pen disagrees by 0.25 px
    g = secs["gap"]["data"]
    cmp_ = {r["field"]: r for r in g["comparison"]}
    assert cmp_["left pen"]["agrees"] == "no" and cmp_["gap px"]["agrees"] == "yes"
    assert cmp_["right pen"]["diff"] == 0.25
    con.close()


def test_gap_and_purpose_sections_never_carry_candidates(tmp_path):
    db = _findings_db(tmp_path)
    con = data.connect_ro(db)
    for i, p in enumerate(CAND_PURPOSES):
        if data.normalize_purpose(p) in data.RESTRICTED:
            assert data.bar_purpose_info(con, SHA, 0, i) is None and data.bar_gap_info(con, SHA, 0, i) is None
    g = data.bar_gap_info(con, SHA, 0, 4)                        # unclassified: gap table only
    assert g is not None and "candidate fit (bar_candidates)" not in g
    con.close()


def test_list_page_shows_corroborated_count(tmp_path):
    db = _findings_db(tmp_path)
    con = data.connect_ro(db)
    html = vapp.render_candidates(con)
    assert "t-corroborated" in html and "title='1 corroborated'" in html
    assert "Quentin Marbleford" in html and "1 of 40" in html   # stored top shown despite 40 fits
    assert not _leaks(html.encode())
    con.close()


def test_glm_stale_state(tmp_path):
    db = _findings_db(tmp_path)
    from candidates.glmcheck import GLM_DDL
    con = sqlite3.connect(db)
    con.execute(GLM_DDL)
    con.execute("INSERT INTO bar_glmcheck (doc_sha256, page_no, idx, prompt_version, cands, p, p_none, why) "
                "VALUES (?,0,?,'v1',?,?,0.1,'')", (SHA, NV, json.dumps(["Someone Else"]), json.dumps([0.9])))
    con.commit()
    con.close()
    con = data.connect_ro(db)
    d = data.bar_candidates(con, SHA, 0, NV)
    assert d["glm"] is None and d["glm_status"] == "stale"
    con.close()


def test_overlay_info_matches_png_and_reports_stored(tmp_path):
    """The panel's per-candidate pen and size are the ones the PNG is drawn with, and both report the
    stored font/size/left_px/gap_px so the caption can show the pipeline numbers next to the drawing."""
    from viewer import overlay
    if overlay._font("times", 16.0) is None:
        pytest.skip("times font not installed")
    db = _findings_db(tmp_path)
    con = data.connect_ro(db)
    cand = data.bar_candidates(con, SHA, 0, NV)
    info = overlay.overlay_info(con, SHA, 0, NV, cand)
    assert info["stored"] == {"font": "times", "size_px": 16.0, "left_px": 20.25, "gap_px": 58.5}
    assert len(info["left_pens"]) == len(info["notes"]) == len(cand["candidates"])
    for rank in range(1, len(cand["candidates"]) + 1):
        _, pi = overlay.overlay_png(con, SHA, 0, NV, rank, 2)
        assert pi["left_pen"] == info["left_pens"][rank - 1], rank
        assert pi["draw_size_px"] == info["draw_size_px"] and pi["stored"] == info["stored"]
        assert pi["snap"] is None                                # snap is opt-in only
    con.close()
