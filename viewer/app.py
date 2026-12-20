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

from . import data, enhance, how, overlay, sections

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


def num(v) -> str:
    return f"{v:,}" if isinstance(v, int) else esc(v)


# Display order and CSS slug per purpose class. Colours live in style.css.
PURPOSE_ORDER = [data.NON_VICTIM_LIKELY, data.STAFF_PRIVACY, data.VICTIM_LIKELY, data.UNCERTAIN,
                 data.UNCLASSIFIED]
PURPOSE_SLUG = {data.NON_VICTIM_LIKELY: "nv", data.STAFF_PRIVACY: "sp", data.VICTIM_LIKELY: "vl",
                data.UNCERTAIN: "un", data.UNCLASSIFIED: "uc"}


def layout(title: str, body: str, scripts: str = "", active: str = "", cls: str = "") -> str:
    def link(href, label, key):
        on = " aria-current='page' class='on'" if key == active else ""
        return f"<a href='{href}'{on}>{label}</a>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="robots" content="noindex,nofollow">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>{esc(title)} - unredactron</title>
<link rel="stylesheet" href="/static/style.css"></head>
<body class="{cls}"><header class="top">
<a class="mark" href="/" aria-label="unredactron"><span>un</span><i></i><span>tron</span></a>
<nav>{link('/', 'Overview', 'dashboard')}{link('/docs', 'Documents', 'docs')}{link('/candidates', 'Candidates', 'candidates')}{link('/how', 'How it works', 'how')}</nav>
<span class="stamp">private &middot; purpose-gated</span></header>
<main>{body}</main>{scripts}</body></html>"""


def head(title: str, meta: str = "") -> str:
    return f"<div class='head'><h1>{title}</h1><div class='meta'>{meta}</div></div>"


def sec(n: int, title: str, body: str, cls: str = "", note: str = "") -> str:
    note = f"<span class='note'>{note}</span>" if note else ""
    return (f"<section class='sec {cls}'><h2><b>{n:02d}</b>{esc(title)}{note}</h2>"
            f"{body}</section>")


def pct(n: int, total: int) -> float:
    return 100.0 * n / total if total else 0.0


def render_dashboard(con, cfg: Config) -> str:
    d = data.dashboard(con, cfg.manifest)
    total = d["bars"]
    hist = d["bars_per_page"]
    pages_with = d["pages"] - (hist[0]["pages"] if hist and hist[0]["label"] == "0" else 0)
    purposes = [p for p in PURPOSE_ORDER if d["purpose"].get(p)] + \
        [p for p in d["purpose"] if p not in PURPOSE_ORDER]
    n_open = sum(v for p, v in d["purpose"].items() if p not in data.RESTRICTED)
    stats = [
        ("documents", d["documents"], f"{num(d['docs_with_bars'])} with bars"),
        ("pages", d["pages"], f"{num(pages_with)} with bars"),
        ("bars", total, f"{total / d['pages']:.2f} per page" if d["pages"] else ""),
        ("on a text line", d["bars_on_line"], f"{pct(d['bars_on_line'], total):.1f}%"),
        ("standalone", d["bars_standalone"], f"{pct(d['bars_standalone'], total):.1f}%"),
        ("inspectable", n_open, f"{pct(n_open, total):.1f}% pass the gate"),
    ]
    strip = "<dl class='strip'>" + "".join(
        f"<div class='{'hi' if k == 'inspectable' else ''}'><dt>{esc(k)}</dt>"
        f"<dd>{num(v)}</dd><small>{esc(sub)}</small></div>" for k, v, sub in stats) + "</dl>"

    # purpose: stacked bar + table
    segs, rows, x = [], [], 0.0
    for p in purposes:
        n, slug = d["purpose"][p], PURPOSE_SLUG.get(p, "un")
        restricted = p in data.RESTRICTED
        w = pct(n, total)
        segs.append(f"<rect class='p-{slug}' x='{x:.3f}%' y='0' width='{w:.3f}%' height='100%'>"
                    f"<title>{esc(p)}: {n:,} ({w:.1f}%)</title></rect>")
        x += w
        pl = d["purpose_line"].get(p, {})
        gate = ("<span class='gate w'>withheld</span>" if restricted
                else "<span class='gate o'>open</span>")
        rows.append(
            f"<tr><td><i class='sw p-{slug}'></i>{esc(p)}</td><td>{gate}</td>"
            f"<td class='n'>{num(n)}</td><td class='n'>{pct(n, total):.1f}%</td>"
            f"<td class='n dim'>{num(pl.get('on_line', 0))}</td>"
            f"<td class='n dim'>{num(pl.get('standalone', 0))}</td></tr>")
    restricted_names = " and ".join(sorted(data.RESTRICTED))
    purpose_html = (
        "<svg class='stack' width='100%' height='22' role='img' "
        f"aria-label='bars by purpose class'>{''.join(segs)}</svg>"
        f"<div class='stackcap'><span>&#9664; open <b>{n_open:,}</b> &middot; "
        f"{pct(n_open, total):.1f}%</span><span>withheld <b>{total - n_open:,}</b> &middot; "
        f"{pct(total - n_open, total):.1f}% &#9654;</span></div>"
        "<table class='data'><thead><tr><th>class</th><th>gate</th><th class='n'>bars</th>"
        "<th class='n'>share</th><th class='n'>on line</th><th class='n'>standalone</th></tr>"
        f"</thead><tbody>{''.join(rows) or '<tr><td colspan=6>no bars</td></tr>'}</tbody></table>"
        f"<p class='fine'>{esc(restricted_names)} bars are withheld: the viewer shows their "
        "location and size as a grey box, nothing else.</p>")

    # bars per page histogram
    hmax = max((h["pages"] for h in hist), default=0) or 1
    hist_html = "<div class='hist'>" + "".join(
        f"<div class='hr'><span class='hl'>{esc(h['label'])}</span>"
        f"<svg class='ht' width='100%' height='12'><rect class='{'zero' if h['label'] == '0' else 'hb'}' "
        f"width='{max(pct(h['pages'], hmax), 0.4):.2f}%' height='12'/></svg>"
        f"<span class='hn'>{num(h['pages'])}</span></div>" for h in hist) + "</div>" \
        "<p class='fine'>bars on the page &rarr; number of pages</p>"

    man = d["manifest"]
    mtotal = sum(man.values())
    man_html = ("<table class='data'><tbody>" + "".join(
        f"<tr><td><span class='status s-{'ok' if k == 'ok' else 'warn'}'>{esc(k)}</span></td>"
        f"<td class='n'>{num(v)}</td><td class='n dim'>{pct(v, mtotal):.1f}%</td></tr>"
        for k, v in man.items()) + "</tbody></table>") if man else \
        "<p class='fine'>manifest not found</p>"
    rec = d.get("recovery")
    rec_html = "<p class='fine'>no purpose gate output yet</p>"
    if rec:
        c = rec["cleared"] or 1
        steps = [("cleared by the gate", rec["cleared"]), ("gap measured", rec["gap_measured"]),
                 ("gap closed on both sides", rec["gap_both_sides"])]
        slot_rows = "".join(
            f"<tr><td>{esc(k)}</td><td class='n'>{num(v.get('ok', 0))}</td>"
            f"<td class='n dim'>{num(v.get('no_gap', 0))}</td><td class='n dim'>{num(v.get('skipped', 0))}</td></tr>"
            for k, v in sorted(rec["slots"].items(), key=lambda kv: (kv[0].startswith("skip:"), kv[0])))
        amax = max((a["bars"] for a in rec["ambiguity"]), default=0) or 1
        amb = "".join(
            f"<div class='hr'><span class='hl'>{esc(a['label'])}</span>"
            f"<svg class='ht' width='100%' height='12'><rect class='hb' "
            f"width='{max(pct(a['bars'], amax), 0.4):.2f}%' height='12'/></svg>"
            f"<span class='hn'>{num(a['bars'])}</span></div>" for a in rec["ambiguity"])
        cx = rec.get("context") or {}
        rec_html = (
            "<table class='data'><tbody>" + "".join(
                f"<tr><td>{esc(k)}</td><td class='n'>{num(v)}</td><td class='n dim'>{pct(v, c):.1f}%</td></tr>"
                for k, v in steps) + "</tbody></table>"
            + ("<table class='data'><thead><tr><th>slot</th><th class='n'>scored</th><th class='n'>no gap</th>"
               f"<th class='n'>skipped</th></tr></thead><tbody>{slot_rows}</tbody></table>" if slot_rows else
               "<p class='fine'>candidate generation has not run yet</p>")
            + (f"<div class='hist'>{amb}</div><p class='fine'>candidates that fit the width &rarr; "
               "number of bars (width only; pixel evidence not yet applied)</p>" if rec["ambiguity"] else "")
            + (f"<p class='fine'>email slots with the owner named in visible context: {num(cx.get('with_person', 0))}; "
               f"of these {num(cx.get('one', 0))} with exactly one fitting address of that person, "
               f"{num(cx.get('two_five', 0))} with 2-5, {num(cx.get('more', 0))} with more, "
               f"{num(cx.get('none', 0))} with none.</p>" if cx.get("with_person") else "")
            + "<p class='fine'>Skipped slots: account, routing, card and passcode numbers are never attempted. "
            "A fitting candidate is a hypothesis, not a result.</p>"
            + ("<a class='morelink' href='/candidates'>Candidates per bar, lowest ambiguity first &rarr;</a>"
               if rec["slots"] else ""))
    pending = ("<ul class='pending'>"
               "<li>Benchmark metrics over time<span>0.4</span></li>"
               "<li>Background jobs<span>&mdash;</span></li></ul>")
    tables = "<div class='chips'>" + "".join(
        f"<code>{esc(t)}</code>" for t in d["tables"]) + "</div>"

    body = (head("Corpus overview", f"{num(total)} bars measured in {num(d['documents'])} "
                 "released PDFs")
            + "<a class='howlink' href='/how'><b>New here?</b><span>How unredactron works, and "
            "which bars it refuses to touch, in eight plain steps.</span><i>Read &rarr;</i></a>"
            + strip
            + "<div class='cols'><div>"
            + sec(1, "Bars by purpose class", purpose_html)
            + sec(2, "Bars per page", hist_html)
            + "</div><div>"
            + sec(3, "Fetch manifest", man_html, note=f"{num(mtotal)} rows")
            + sec(4, "Recovery progress", rec_html, note="cleared bars only")
            + sec(5, "Not available yet", pending)
            + sec(6, "Database tables", tables)
            + "</div></div>")
    return layout("Overview", body, active="dashboard")


def render_how(con) -> str:
    body = how.body(data.purpose_counts(con), data.document_count(con))
    return layout("How it works", body, active="how", cls="how")


def render_docs(con) -> str:
    rows = []
    docs = data.documents(con)
    for d in docs:
        nb, no = d["n_bars"] or 0, d["n_open"]
        folder = (d["path"] or "").rsplit("/", 1)[0]
        split = (f"<svg class='split' width='100%' height='6'><title>{no:,} open / "
                 f"{d['n_restricted']:,} withheld</title><rect class='wh' width='100%' height='6'/>"
                 f"<rect class='op' width='{pct(no, nb):.1f}%' height='6'/></svg>") if nb else ""
        rows.append(
            f"<tr><td><a href='/page/{esc(d['sha256'])}/0'>{esc(d['filename'])}</a></td>"
            f"<td class='dim path'>{esc(folder)}</td>"
            f"<td class='n'>{num(d['n_pages'])}</td><td class='n'>{num(nb)}</td>"
            f"<td class='n'>{num(no) if no else '<span class=dim>0</span>'}</td>"
            f"<td class='sp'>{split}</td>"
            f"<td class='n dim'>{num(d['n_on_line'])}</td></tr>")
    body = (head("Documents", f"<span id='count'>{len(docs):,}</span> of {len(docs):,} documents")
            + "<div class='filterbar'><label><span>filter</span>"
            "<input id='filter' placeholder='filename or folder' autocomplete='off' "
            "spellcheck='false'></label><kbd>/</kbd>"
            "<label class='chk'><input type='checkbox' id='only-open'> only with open bars</label>"
            "</div>"
            "<table class='data list' id='doclist'><thead><tr>"
            "<th data-k='s'>file</th><th data-k='s'>folder</th><th data-k='n' class='n'>pages</th>"
            "<th data-k='n' class='n'>bars</th><th data-k='n' class='n'>open</th>"
            "<th class='sp'>open / withheld</th><th data-k='n' class='n'>on line</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    return layout("Documents", body, "<script src='/static/docs.js'></script>", active="docs")


def _fx(v, d: int = 2) -> str:
    return "-" if v is None else f"{v:.{d}f}"


def render_candidates(con) -> str:
    items = data.candidate_bars(con)
    rows = []
    for i, b in enumerate(items):
        href = f"/page/{esc(b['sha'])}/{b['page_no']}#bar-{b['idx']}"
        nf = b["n_fit"]
        if b["status"] != "ok":
            top = f"<span class='dim'>{esc(b['status'].replace('_', ' '))}</span>"
        elif b["top"] is not None:
            amb = (f"<span class='dim' title='stored top candidate; {num(nf)} candidates fit the width'>"
                   f"1 of {num(nf)}:</span> " if b.get("top_ambiguous") else "")
            top = (f"{amb}<span class='cand' title='{esc(b['top'])}'>{esc(b['top'])}</span> "
                   f"<span class='evl t-{esc(b['top_tier'] or 'width_only')}'>{esc(b['top_label'] or 'Fits (width only)')}</span>")
        elif nf == 0:
            top = "<span class='dim'>nothing fits</span>"
        else:
            top = f"<span class='dim'>{num(nf)} fit; no fitting candidate stored</span>"
        bt = b.get("n_fit_by_tier") or {}
        tiers = (" ".join(f"<span class='tc t-{k}' title='{v} {lab}'>{num(v)}</span>"
                          for k, lab in (("corroborated", "corroborated"), ("supported", "supported"),
                                         ("plausible", "plausible"), ("width_only", "width only"))
                          for v in [bt.get(k) or 0])
                 if bt else "<span class='dim'>-</span>")
        ctx = (f"{num(b['n_fit_context'])} / {num(b['context_persons'])}"
               if b["context_persons"] else "<span class='dim'>-</span>")
        gap = (f"{_fx(b['gap_px'])} <span class='dim'>&plusmn;{_fx(b['sigma_px'])}</span>"
               if b["gap_px"] is not None else "<span class='dim'>-</span>")
        rows.append(
            f"<tr><td class='n dim'>{i + 1}</td><td><a href='{href}'>{esc(b['filename'] or b['sha'][:12])}</a></td>"
            f"<td class='n'>{b['page_no'] + 1}</td><td class='n dim'>{b['idx']}</td>"
            f"<td>{esc(b['slot'])}</td><td class='n' data-v='{b['gap_px'] or 0}'>{gap}</td>"
            f"<td class='n'>{num(nf) if nf is not None else '<span class=dim>-</span>'}</td>"
            f"<td class='n' data-v='{b['n_fit_context'] or 0}'>{ctx}</td>"
            f"<td class='n tiers' data-v='{bt.get('supported') or 0}'>{tiers}</td><td class='top'>{top}</td></tr>")
    n_ok = sum(1 for b in items if b["status"] == "ok")
    body = (head("Candidates", f"<span id='count'>{len(items):,}</span> of {len(items):,} cleared bars "
                 f"&middot; {n_ok:,} scored")
            + "<p class='hyp'><b>Hypotheses</b>These fit the width; width alone cannot identify the text. "
            "Each candidate carries a trust level: <span class='evl t-corroborated'>Corroborated</span> another "
            "document shows a fitting text between the same visible words; "
            "<span class='evl t-supported'>Supported</span> seen in the "
            "corpus <i>and</i> its person is named on the line or page; <span class='evl t-plausible'>Plausible</span> "
            "one of the two; <span class='evl t-width_only'>Fits (width only)</span> neither (generated, never seen). "
            "All of these remain hypotheses. Only bars the purpose gate cleared as non_victim_likely are listed. "
            "Tiers column: corroborated / supported / plausible / width-only fits.</p>"
            + "<div class='filterbar'><label><span>filter</span>"
            "<input id='filter' placeholder='file, slot or text' autocomplete='off' spellcheck='false'>"
            "</label><kbd>/</kbd><label class='chk'><input type='checkbox' id='only-open'> only scored</label></div>"
            "<table class='data list' id='doclist'><thead><tr>"
            "<th data-k='n' class='n'>#</th><th data-k='s'>file</th><th data-k='n' class='n'>page</th>"
            "<th data-k='n' class='n'>bar</th><th data-k='s'>slot</th><th data-k='n' class='n'>gap px</th>"
            "<th data-k='n' class='n' title='candidates within tolerance of the gap'>fit</th>"
            "<th data-k='n' class='n' title='fitting candidates of a person named in visible context / "
            "persons named'>context fit</th>"
            "<th data-k='n' class='n' title='fitting candidates per trust level: corroborated / supported / plausible / "
            "width only'>"
            "tiers</th>"
            f"<th>stored top candidate (marked '1 of N' when more than {data.TOP_SHOWN_MAX_FIT} fit)</th>"
            "</tr></thead><tbody>" + ("".join(rows) or "<tr><td colspan='10' class='dim'>no candidates yet"
                                      "</td></tr>") + "</tbody></table>")
    return layout("Candidates", body, "<script src='/static/candidates.js'></script>", active="candidates")


def render_page(con, sha: str, page_no: int) -> str | None:
    doc, meta = data.document(con, sha), data.page_meta(con, sha, page_no)
    if not doc or not meta:
        return None
    n = doc["n_pages"] or 1
    prev_h = f"/page/{sha}/{page_no - 1}" if page_no > 0 else ""
    next_h = f"/page/{sha}/{page_no + 1}" if page_no + 1 < n else ""
    prev_l = (f"<a class='step' id='prev' href='{prev_h}' title='previous page (&larr;)'>&larr;</a>"
              if prev_h else "<span class='step off'>&larr;</span>")
    next_l = (f"<a class='step' id='next' href='{next_h}' title='next page (&rarr;)'>&rarr;</a>"
              if next_h else "<span class='step off'>&rarr;</span>")
    cells = []
    for pc in data.doc_page_counts(con, sha):
        pn, nb, nr = pc["page_no"], pc["n_bars"], pc["n_restricted"]
        on = " on" if pn == page_no else ""
        cells.append(
            f"<a class='pc{on}' href='/page/{sha}/{pn}' title='page {pn + 1}: {nb} bars, "
            f"{nb - nr} open'><b>{pn + 1:02d}</b><span>{nb if nb else '&middot;'}</span></a>")
    hatch = ("<defs><pattern id='withheld' patternUnits='userSpaceOnUse' width='6' height='6' "
             "patternTransform='rotate(45)'><rect width='6' height='6' fill='#9b9893'/>"
             "<rect width='2' height='6' fill='#7d7a75'/></pattern></defs>")
    legend = ("<span class='legend'>"
              "<span><i class='lg p-nv'></i>non_victim_likely</span>"
              "<span><i class='lg p-sp'></i>staff_privacy</span>"
              "<span><i class='lg p-uc'></i>unclassified</span>"
              "<span><i class='lg wh'></i>withheld</span>"
              "<span><i class='lg dash'></i>standalone</span></span>")
    body = f"""
<div class="pagehead">
 <div class="crumbs"><a href="/docs">Documents</a><span>/</span>{esc(doc['path'])}
  <span class="meta">{meta['img_w']}&times;{meta['img_h']} px &middot; {esc(meta['colorspace'])}
   &middot; <span title="{sha}">{sha[:12]}</span></span></div>
 <div class="titlerow"><h1>{esc(doc['filename'])}</h1>
  <span class="pg">page <b>{page_no + 1}</b> / {n}</span>
  <nav class="pager">{prev_l}<div class="cells">{''.join(cells)}</div>{next_l}</nav></div>
</div>
<div class="toolbar">
 <label class="zoomctl"><span class="lbl">zoom</span>
  <input type="range" id="zoom" min="1" max="10" step="1" value="1" list="zoomticks" aria-label="zoom">
  <datalist id="zoomticks">{''.join(f'<option value="{z}"></option>' for z in range(1, 11))}</datalist>
  <output id="zoomval">1&times;</output></label>
 <label class="tog"><input type="checkbox" id="t-bars" checked><span>bars</span><kbd>b</kbd></label>
 <label class="tog"><input type="checkbox" id="t-words"><span>text-layer words</span><kbd>w</kbd></label>
 <label class="tog"><input type="checkbox" id="t-cand" checked><span>candidate on page</span><kbd>o</kbd></label>
  <label class="tog" title="slide the drawn candidate to best match the letter fragments visible at the bar edges (alignment aid, not evidence)"><input type="checkbox" id="t-snap"><span>snap to edge ink</span><kbd>s</kbd></label>
  <label class="tog" title="pipeline render only: show the page gray the pipeline predicts for this candidate in place of the page pixels (flip to compare with the real page)"><input type="checkbox" id="t-expected"><span>expected</span><kbd>x</kbd></label>
 <span class="enhctl"><label class="tog"><input type="checkbox" id="t-enh"><span>enhance edges</span><kbd>e</kbd></label>
  <select id="enh-method" aria-label="enhancement method" title="unmix: divide out the bar's rim; residual: false colour, darker (red) / lighter (blue) than the bar model; gamma: lift shadows">
   <option value="unmix">unmix</option><option value="residual">residual</option><option value="gamma">gamma</option></select>
  <input type="range" id="enh-k" min="0" max="1" step="0.1" value="0.6" list="enhticks" aria-label="enhancement strength">
  <datalist id="enhticks">{''.join(f'<option value="{z / 10:.1f}"></option>' for z in range(11))}</datalist>
  <output id="enh-kval">0.6</output>
  <label class="tog adv" title="advanced: also un-mix rim pixels nearly as dark as the bar (coarse steps, more corner artefacts)"><input type="checkbox" id="t-enh-deep"><span>deep rim</span><kbd>d</kbd></label></span>
 {legend}
</div>
<div class="viewer"><div class="stage" id="stage"><div id="pagewrap"
  data-sha="{sha}" data-page="{page_no}" data-w="{meta['img_w']}" data-h="{meta['img_h']}">
  <img id="pageimg" src="/img/{sha}/{page_no}" alt="page image" draggable="false">
  <svg id="overlay" xmlns="http://www.w3.org/2000/svg">{hatch}</svg></div></div>
 <aside id="panel"><div class="empty"><p>Select a bar on the page to inspect it.</p>
  <dl class="keys"><dt><kbd>[</kbd> <kbd>]</kbd></dt><dd>previous / next bar</dd>
  <dt><kbd>&larr;</kbd> <kbd>&rarr;</kbd></dt><dd>previous / next page</dd>
  <dt><kbd>1</kbd>&ndash;<kbd>9</kbd> <kbd>0</kbd></dt><dd>zoom 1&times;&ndash;9&times;, 10&times;</dd>
  <dt><kbd>+</kbd> <kbd>-</kbd></dt><dd>zoom in / out</dd>
  <dt><kbd>b</kbd> <kbd>w</kbd></dt><dd>toggle bars / words</dd>
  <dt><kbd>,</kbd> <kbd>.</kbd></dt><dd>previous / next candidate overlay</dd>
  <dt><kbd>o</kbd></dt><dd>candidate drawn on the page</dd>
  <dt><kbd>x</kbd></dt><dd>expected: the pipeline's predicted pixels instead of the page (pipeline renders)</dd>
  <dt><kbd>d</kbd></dt><dd>enhancement: include deep rim pixels (advanced)</dd>
  <dt><kbd>e</kbd></dt><dd>enhance the selected cleared bar's edges (pixels only, nothing drawn in)</dd>
  <dt><kbd>esc</kbd></dt><dd>clear selection</dd></dl></div></aside></div>"""
    return layout(f"{doc['filename']} p{page_no + 1}", body,
                  "<script src='/static/page.js'></script>", cls="pageview")


# ------------------------------------------------------------------ handler
ROUTES = [
    ("dashboard", re.compile(r"^/$")),
    ("docs", re.compile(r"^/docs$")),
    ("how", re.compile(r"^/how$")),
    ("candidates", re.compile(r"^/candidates$")),
    ("overlay", re.compile(rf"^/overlay/({SHA_RE})/(\d+)/(\d+)/(\d+)\.png$")),
    ("enhance", re.compile(rf"^/enhance/({SHA_RE})/(\d+)/(\d+)\.png$")),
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

    def r_how(self, query):
        with self._con() as con:
            self._send(200, render_how(con).encode())

    def r_candidates(self, query):
        with self._con() as con:
            self._send(200, render_candidates(con).encode())

    def r_enhance(self, sha, page, idx, query):
        """Edge enhancement of one cleared bar's window (viewer.enhance); same gate as /overlay."""
        method = query.get("method", ["auto"])[0]
        try:
            k = query.get("k", [None])[0]
            k = None if k is None else max(0.0, min(1.0, float(k)))
        except ValueError:
            k = None
        with self._con() as con:
            rec = data.bar_record(con, sha, int(page), int(idx))
            if rec is None:
                return self._err(404, "no such bar")
            if rec[1] not in data.CANDIDATE_OK:   # restricted AND unclassified
                return self._err(403, "restricted by purpose gate")
            res = enhance.enhance_png(con, sha, int(page), int(idx), method, k,
                                      deep=query.get("deep", ["0"])[0] == "1")
        return self._send(200, res[0], "image/png") if res else self._err(404, "no enhancement")

    def r_overlay(self, sha, page, idx, rank, query):
        try:
            scale = max(1, min(16, int(query.get("scale", ["4"])[0])))
        except ValueError:
            scale = 4
        with self._con() as con:
            rec = data.bar_record(con, sha, int(page), int(idx))
            if rec is None:
                return self._err(404, "no such bar")
            if rec[1] not in data.CANDIDATE_OK:   # restricted AND unclassified
                return self._err(403, "restricted by purpose gate")
            res = overlay.overlay_png(con, sha, int(page), int(idx), int(rank), scale,
                                      on_page=query.get("mode", [""])[0] == "page",
                                      snap=query.get("snap", [""])[0] == "1",
                                      expected=query.get("expected", [""])[0] == "1")
        if not res:
            return self._err(404, "no overlay")
        if query.get("info", [""])[0] == "1":
            return self._json(res[1])
        return self._send(200, res[0], "image/png")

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
