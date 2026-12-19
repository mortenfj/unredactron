"""HTTP app (stdlib http.server).

Binds 127.0.0.1 by default. `[server].bind` changes that (the container sets
0.0.0.0 and the host publishes the port on the tailnet IP only).

Every request needs a Host header that is local, a tailnet name, a literal
tailnet IP (CGNAT 100.64/10) or listed in `[access].allowed_hosts`; this blocks
DNS rebinding. With `[access].require_login = true` (the default) it must also
carry a `Tailscale-User-Login` header on the allowlist, which only
`tailscale serve` can vouch for. Set `require_login = false` only when the port
is reachable from trusted machines alone (e.g. tailnet ACLs). `--dev-insecure-local`
skips the login check for local testing.
"""
from __future__ import annotations

import html
import ipaddress
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import data, sections

HOST = "127.0.0.1"  # default bind
TAILNET = ipaddress.ip_network((0x64400000, 10))  # CGNAT 100.64/10, used by Tailscale
ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
LOGIN_HEADER = "Tailscale-User-Login"
SHA_RE = r"[0-9a-f]{64}"


@dataclass
class Config:
    port: int = 8765
    bind: str = HOST
    db: Path = ROOT / "data" / "unredactron.db"
    manifest: Path = ROOT / "corpus" / "manifest.csv"
    allowed_logins: set[str] = field(default_factory=set)
    allowed_host_suffixes: tuple[str, ...] = (".ts.net",)
    allowed_hosts: tuple[str, ...] = ()
    require_login: bool = True
    dev_insecure_local: bool = False


def load_config(path: str | Path | None) -> Config:
    cfg = Config()
    if path and Path(path).exists():
        with open(path, "rb") as f:
            t = tomllib.load(f)
        srv, acc = t.get("server", {}), t.get("access", {})
        cfg.port = int(srv.get("port", cfg.port))
        cfg.bind = str(srv.get("bind", cfg.bind))
        if srv.get("db"):
            cfg.db = (ROOT / srv["db"]).resolve()
        if srv.get("manifest"):
            cfg.manifest = (ROOT / srv["manifest"]).resolve()
        cfg.allowed_logins = {s.strip().lower() for s in acc.get("allowed_logins", []) if s.strip()}
        if acc.get("allowed_host_suffixes"):
            cfg.allowed_host_suffixes = tuple(s.lower() for s in acc["allowed_host_suffixes"])
        cfg.allowed_hosts = tuple(s.strip().lower() for s in acc.get("allowed_hosts", []) if s.strip())
        cfg.require_login = bool(acc.get("require_login", True))
    return cfg


# ------------------------------------------------------------------ auth
def host_ok(cfg: Config, host: str | None) -> bool:
    if not host:
        return False
    h = host.strip().lower()
    name = h.rsplit(":", 1)[0] if h.count(":") == 1 else h
    if name in ("127.0.0.1", "localhost") or name in cfg.allowed_hosts:
        return True
    try:
        if ipaddress.ip_address(name) in TAILNET:
            return True  # a literal IP cannot be DNS-rebound
    except ValueError:
        pass
    return any(name.endswith(sfx) for sfx in cfg.allowed_host_suffixes)


def authorize(cfg: Config, headers) -> tuple[bool, str]:
    if not host_ok(cfg, headers.get("Host")):
        return False, "host not allowed"
    if cfg.dev_insecure_local:
        return True, "dev-insecure-local"
    if not cfg.require_login:
        return True, "login check off"
    login = (headers.get(LOGIN_HEADER) or "").strip().lower()
    if not login:
        return False, "missing login header"
    if login not in cfg.allowed_logins:
        return False, "login not on allowlist"
    return True, login


# ------------------------------------------------------------------ html
def esc(v) -> str:
    return html.escape("" if v is None else str(v))


def layout(title: str, body: str, scripts: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="robots" content="noindex,nofollow">
<title>{esc(title)} - unredactron viewer</title>
<link rel="stylesheet" href="/static/style.css"></head>
<body><nav><a href="/">Dashboard</a> <a href="/docs">Documents</a>
<span class="tag">private viewer</span></nav>
<main>{body}</main>{scripts}</body></html>"""


def kv_table(d: dict) -> str:
    rows = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in d.items())
    return f"<table class='kv'>{rows or '<tr><td>none</td></tr>'}</table>"


def render_dashboard(con, cfg: Config) -> str:
    d = data.dashboard(con, cfg.manifest)
    corpus = {"documents": d["documents"], "pages": d["pages"], "bars": d["bars"],
              "bars on a text line": d["bars_on_line"], "bars standalone": d["bars_standalone"]}
    body = (
        "<h1>Dashboard</h1><div class='grid'>"
        f"<section><h2>Ingested corpus</h2>{kv_table(corpus)}</section>"
        f"<section><h2>Bars by purpose class</h2>{kv_table(d['purpose'])}"
        "<p class='muted'>victim_likely and uncertain bars are shown as grey boxes only.</p>"
        "</section>"
        f"<section><h2>Fetch manifest status</h2>{kv_table(d['manifest'])}</section>"
        "<section><h2>Not available yet</h2><ul>"
        "<li>Recovered / attempted counts (Phase 3-4)</li>"
        "<li>Benchmark metrics over time (0.4)</li><li>Background jobs</li></ul>"
        f"<p class='muted'>DB tables: {esc(', '.join(d['tables']))}</p></section></div>")
    return layout("Dashboard", body)


def render_docs(con) -> str:
    rows = []
    for d in data.documents(con):
        rows.append(
            f"<tr><td><a href='/page/{esc(d['sha256'])}/0'>{esc(d['filename'])}</a></td>"
            f"<td class='muted'>{esc(d['path'])}</td><td>{esc(d['n_pages'])}</td>"
            f"<td>{esc(d['n_bars'])}</td><td>{esc(d['n_on_line'])}</td></tr>")
    body = ("<h1>Documents</h1><input id='filter' placeholder='filter...'>"
            "<table class='list' id='doclist'><thead><tr><th>file</th><th>path</th><th>pages</th>"
            "<th>bars</th><th>on line</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")
    return layout("Documents", body, "<script src='/static/docs.js'></script>")


def render_page(con, sha: str, page_no: int) -> str | None:
    doc, meta = data.document(con, sha), data.page_meta(con, sha, page_no)
    if not doc or not meta:
        return None
    n = doc["n_pages"] or 1
    prev_l = f"<a href='/page/{sha}/{page_no - 1}'>&larr; prev</a>" if page_no > 0 else ""
    next_l = f"<a href='/page/{sha}/{page_no + 1}'>next &rarr;</a>" if page_no + 1 < n else ""
    body = f"""
<div class="pagehead"><h1>{esc(doc['filename'])} <small>page {page_no + 1}/{n}</small></h1>
{prev_l} {next_l}
<span class="muted">{meta['img_w']}x{meta['img_h']} px, {esc(meta['colorspace'])}</span></div>
<div class="toolbar">
 zoom <button data-zoom="1">1x</button><button data-zoom="2">2x</button>
 <button data-zoom="3">3x</button><button data-zoom="4">4x</button>
 <label><input type="checkbox" id="t-bars" checked> bars</label>
 <label><input type="checkbox" id="t-words"> text-layer words</label>
 <span class="legend"><i class="l-line"></i>on line <i class="l-stand"></i>standalone
 <i class="l-grey"></i>restricted (victim_likely / uncertain)</span>
</div>
<div class="viewer"><div id="pagewrap"
  data-sha="{sha}" data-page="{page_no}" data-w="{meta['img_w']}" data-h="{meta['img_h']}">
  <img id="pageimg" src="/img/{sha}/{page_no}" alt="page image" draggable="false">
  <svg id="overlay" xmlns="http://www.w3.org/2000/svg"></svg></div>
 <aside id="panel"><p class="muted">Click a bar to open its panel.</p></aside></div>"""
    return layout(f"{doc['filename']} p{page_no + 1}", body,
                  "<script src='/static/page.js'></script>")


# ------------------------------------------------------------------ handler
ROUTES = [
    ("dashboard", re.compile(r"^/$")),
    ("docs", re.compile(r"^/docs$")),
    ("page", re.compile(rf"^/page/({SHA_RE})/(\d+)$")),
    ("img", re.compile(rf"^/img/({SHA_RE})/(\d+)$")),
    ("api_page", re.compile(rf"^/api/page/({SHA_RE})/(\d+)$")),
    ("api_bar", re.compile(rf"^/api/bar/({SHA_RE})/(\d+)/(\d+)$")),
    ("crop", re.compile(rf"^/crop/({SHA_RE})/(\d+)/(\d+)\.png$")),
    ("static", re.compile(r"^/static/([a-z0-9_-]+\.(?:js|css))$")),
]
CTYPES = {"js": "text/javascript; charset=utf-8", "css": "text/css; charset=utf-8"}


class Handler(BaseHTTPRequestHandler):
    server_version = "viewer"
    sys_version = ""
    cfg: Config  # set by make_server

    def log_message(self, fmt, *args):  # no client IPs or logins in logs
        sys.stderr.write("%s\n" % (fmt % args).replace(self.client_address[0], "-"))

    def _send(self, code: int, body: bytes, ctype: str = "text/html; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self'; style-src 'self'; "
                         "script-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _err(self, code: int, msg: str) -> None:
        self._send(code, f"{code} {esc(msg)}\n".encode(), "text/plain; charset=utf-8")

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        ok, why = authorize(self.cfg, self.headers)
        if not ok:
            return self._err(HTTPStatus.FORBIDDEN, "forbidden")
        url = urlsplit(self.path)
        for name, rx in ROUTES:
            m = rx.match(url.path)
            if m:
                try:
                    return getattr(self, f"r_{name}")(*m.groups(), query=parse_qs(url.query))
                except FileNotFoundError:
                    return self._err(503, "database not found; run `uv run python -m ingest`")
        return self._err(404, "not found")

    def _con(self):
        return data.connect_ro(self.cfg.db)

    def r_dashboard(self, query):
        with self._con() as con:
            self._send(200, render_dashboard(con, self.cfg).encode())

    def r_docs(self, query):
        with self._con() as con:
            self._send(200, render_docs(con).encode())

    def r_page(self, sha, page, query):
        with self._con() as con:
            out = render_page(con, sha, int(page))
        return self._send(200, out.encode()) if out else self._err(404, "no such page")

    def r_img(self, sha, page, query):
        with self._con() as con:
            res = data.page_image(con, sha, int(page))
        return self._send(200, res[0], res[1]) if res else self._err(404, "no image")

    def r_api_page(self, sha, page, query):
        with self._con() as con:
            meta = data.page_meta(con, sha, int(page))
            if not meta:
                return self._err(404, "no such page")
            self._json({"meta": meta, "bars": data.page_bars(con, sha, int(page)),
                        "words": data.page_words(con, sha, int(page))})

    def r_api_bar(self, sha, page, idx, query):
        with self._con() as con:
            d = data.bar_detail(con, sha, int(page), int(idx))
            if d is None:
                return self._err(404, "no such bar")
            if not d["restricted"]:
                d["sections"] = sections.bar_sections(con, sha, int(page), int(idx), d["purpose"])
        self._json(d)

    def r_crop(self, sha, page, idx, query):
        try:
            scale = max(1, min(16, int(query.get("scale", ["8"])[0])))
        except ValueError:
            scale = 8
        with self._con() as con:
            rec = data.bar_record(con, sha, int(page), int(idx))
            if rec is None:
                return self._err(404, "no such bar")
            if rec[1] in data.RESTRICTED:
                return self._err(403, "restricted by purpose gate")
            png = data.bar_crop_png(con, sha, int(page), int(idx), scale)
        return self._send(200, png, "image/png") if png else self._err(404, "no image")

    def r_static(self, name, query):
        p = STATIC / name
        if not p.is_file():
            return self._err(404, "not found")
        self._send(200, p.read_bytes(), CTYPES[name.rsplit(".", 1)[1]])


def make_server(cfg: Config, port: int | None = None) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"cfg": cfg})
    srv = ThreadingHTTPServer((cfg.bind, cfg.port if port is None else port), handler)
    srv.daemon_threads = True
    return srv
