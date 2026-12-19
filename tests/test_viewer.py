"""Viewer security and purpose-gate tests. Synthetic data only."""
from __future__ import annotations

import io
import json
import sqlite3
import threading
import urllib.error
import urllib.request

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
    img = np.full((60, 120), 255, np.uint8)
    for i, _ in enumerate(purposes):
        img[10 + i * 20:22 + i * 20, 20:80] = 0
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    with con:
        con.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?)",
                    (SHA, "synthetic.pdf", "synthetic.pdf", 1, 1, 1, 0.0))
        con.execute("INSERT INTO pages (doc_sha256, page_no, page_w, page_h, img_w, img_h, "
                    "colorspace, is_gray_native, img_ext, img_bytes) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (SHA, 0, 90.0, 45.0, 120, 60, "DeviceGray", 1, "png", buf.getvalue()))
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
