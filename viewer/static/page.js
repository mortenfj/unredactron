// Page viewer: native image, nearest-neighbour zoom, SVG overlay, bar panel.
// All data is inserted with textContent / attributes, never innerHTML.
const SVGNS = 'http://www.w3.org/2000/svg';
const wrap = document.getElementById('pagewrap');
const img = document.getElementById('pageimg');
const svg = document.getElementById('overlay');
const panel = document.getElementById('panel');
const SHA = wrap.dataset.sha, PAGE = wrap.dataset.page;
const W = +wrap.dataset.w, H = +wrap.dataset.h;
const CROP_SCALE = 8;
let zoom = +(localStorage.getItem('viewer.zoom') || 1);

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v; else e.setAttribute(k, v);
  }
  for (const c of kids) e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return e;
}
function sv(tag, attrs = {}) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
const fmt = (v, d = 3) => (v === null || v === undefined) ? '-' :
  (typeof v === 'number' && !Number.isInteger(v) ? v.toFixed(d) : String(v));

function kv(obj) {
  const t = el('table', { class: 'kv' });
  for (const [k, v] of Object.entries(obj)) t.append(el('tr', {}, el('th', {}, k), el('td', {}, fmt(v))));
  return t;
}

function setZoom(z) {
  zoom = z;
  localStorage.setItem('viewer.zoom', z);
  img.style.width = (W * z) + 'px';
  img.style.height = (H * z) + 'px';
  svg.setAttribute('width', W * z);
  svg.setAttribute('height', H * z);
  for (const b of document.querySelectorAll('[data-zoom]')) b.classList.toggle('on', +b.dataset.zoom === z);
}

// tiny line chart: series = [{pts:[[x,y],...], color}], vlines = [{x, color}]
function chart(series, { w = 300, h = 80, vlines = [], label = '' } = {}) {
  const all = series.flatMap(s => s.pts);
  const box = el('div');
  if (!all.length) { box.append(el('p', { class: 'muted' }, 'no data')); return box; }
  let xs = all.map(p => p[0]).concat(vlines.map(v => v.x)), ys = all.map(p => p[1]);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (x1 === x0) x1 = x0 + 1;
  if (y1 - y0 < 1e-6) { y0 -= 0.5; y1 += 0.5; }
  const pad = 4, sx = x => pad + (x - x0) / (x1 - x0) * (w - 2 * pad),
    sy = y => h - pad - (y - y0) / (y1 - y0) * (h - 2 * pad);
  const s = sv('svg', { width: w, height: h, class: 'chart' });
  for (const v of vlines) s.append(sv('line', { x1: sx(v.x), x2: sx(v.x), y1: 0, y2: h, stroke: v.color, 'stroke-dasharray': '2,2' }));
  for (const se of series) {
    s.append(sv('polyline', { points: se.pts.map(p => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' '), stroke: se.color }));
  }
  box.append(s, el('div', { class: 'muted' }, `${label} x: ${fmt(x0, 1)}..${fmt(x1, 1)}  y: ${fmt(y0, 2)}..${fmt(y1, 2)}`));
  return box;
}

function cropView(d) {
  const [x0, y0, x1, y1] = d.crop_box, s = CROP_SCALE;
  const box = el('div', { class: 'crop' });
  const im = el('img', { src: `/crop/${SHA}/${PAGE}/${d.idx}.png?scale=${s}`, alt: 'bar crop' });
  im.style.width = ((x1 - x0) * s) + 'px';
  const o = sv('svg', { width: (x1 - x0) * s, height: (y1 - y0) * s });
  const e = d.edges;
  const line = (x1_, y1_, x2_, y2_, c) => o.append(sv('line', { x1: x1_, y1: y1_, x2: x2_, y2: y2_, stroke: c, 'stroke-width': 1 }));
  if (e.left !== null) line((e.left - x0) * s, 0, (e.left - x0) * s, (y1 - y0) * s, '#06f');
  if (e.right !== null) line((e.right - x0) * s, 0, (e.right - x0) * s, (y1 - y0) * s, '#06f');
  if (e.top !== null) line(0, (e.top - y0) * s, (x1 - x0) * s, (e.top - y0) * s, '#0a0');
  if (e.bottom !== null) line(0, (e.bottom - y0) * s, (x1 - x0) * s, (e.bottom - y0) * s, '#0a0');
  for (const w of [d.left_word, d.right_word]) {
    if (!w) continue;
    o.append(sv('rect', { x: (w.x0 - x0) * s, y: (w.y0 - y0) * s, width: (w.x1 - w.x0) * s, height: (w.y1 - w.y0) * s, fill: 'none', stroke: '#f0f', 'stroke-width': 1 }));
  }
  box.append(im, o);
  return box;
}

function renderSection(sec) {
  const box = el('div', { class: 'sec' },
    el('h3', {}, sec.title + ' ', el('span', { class: 'st ' + sec.status }, sec.status.replace('_', ' '))),
    el('div', { class: 'muted' }, 'source: ' + sec.source));
  if (sec.status === 'withheld') box.append(el('p', { class: 'muted' }, sec.note));
  else if (sec.status === 'not_available') box.append(el('p', { class: 'muted' }, 'Not available yet.'));
  else if (Array.isArray(sec.data)) {
    const t = el('table', { class: 'list' });
    for (const row of sec.data) t.append(el('tr', {}, ...Object.values(row).map(v => el('td', {}, fmt(v)))));
    box.append(t);
  } else if (sec.data && typeof sec.data === 'object') box.append(kv(sec.data));
  else box.append(el('p', {}, fmt(sec.data)));
  return box;
}

function renderPanel(d) {
  panel.replaceChildren();
  panel.append(el('h2', {}, `Bar ${d.idx}`), el('div', { class: 'muted' }, `purpose: ${d.purpose}`));
  if (d.restricted) {
    panel.append(el('div', { class: 'greybox' }), el('p', {}, d.note),
      kv({ x: d.x, y: d.y, w: d.w, h: d.h }));
    return;
  }
  const e = d.edges;
  panel.append(el('h3', {}, 'Magnified crop (nearest neighbour, x' + CROP_SCALE + ')'), cropView(d),
    el('div', { class: 'muted' }, 'blue/green: sub-pixel edges, magenta: neighbour word boxes'));
  panel.append(el('h3', {}, 'Geometry'), kv({
    'bbox x,y': `${d.bbox.x}, ${d.bbox.y}`, 'bbox w x h': `${d.bbox.w} x ${d.bbox.h}`,
    'left edge': e.left, 'right edge': e.right, 'top edge': e.top, 'bottom edge': e.bottom,
    'sub-pixel width': e.width, 'sub-pixel height': e.height,
    'left MAD': e.left_mad, 'right MAD': e.right_mad, fill: d.fill, 'mean dark': d.mean_dark,
    background: d.bg, parts: d.n_parts,
  }));
  panel.append(el('h3', {}, 'Neighbours'), kv({
    'on text line': d.on_line ? `yes (line ${d.line_id})` : 'no (standalone)',
    'left word': d.left_word ? d.left_word.text : '-', 'left gap px': d.left_gap,
    'right word': d.right_word ? d.right_word.text : '-', 'right gap px': d.right_gap,
  }));
  if (d.line_text) panel.append(el('div', { class: 'muted' }, 'line: ' + d.line_text));
  const rp = d.row_profile;
  panel.append(el('h3', {}, `Gray profile along row y=${rp.y}`),
    chart([{ pts: rp.values.map((v, i) => [rp.x0 + i, v]), color: '#333' }],
      { vlines: [{ x: e.left, color: '#06f' }, { x: e.right, color: '#06f' }], label: 'x px / gray' }));
  panel.append(el('h3', {}, 'Per-row edge estimates'),
    chart([{ pts: d.edge_series.left, color: '#06f' }], { label: 'left: row y / edge x', w: 300, h: 60 }),
    chart([{ pts: d.edge_series.right, color: '#d11' }], { label: 'right: row y / edge x', w: 300, h: 60 }));
  for (const sec of d.sections || []) panel.append(renderSection(sec));
}

async function openBar(idx, node) {
  for (const n of svg.querySelectorAll('.sel')) n.classList.remove('sel');
  if (node) node.classList.add('sel');
  const r = await fetch(`/api/bar/${SHA}/${PAGE}/${idx}`);
  if (!r.ok) { panel.replaceChildren(el('p', {}, `error ${r.status}`)); return; }
  renderPanel(await r.json());
  history.replaceState(null, '', `#bar-${idx}`);
}

async function load() {
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  setZoom(zoom);
  const r = await fetch(`/api/page/${SHA}/${PAGE}`);
  const d = await r.json();
  for (const w of d.words) {
    svg.append(sv('rect', { class: 'word', x: w.x0, y: w.y0, width: w.x1 - w.x0, height: w.y1 - w.y0 }));
  }
  for (const b of d.bars) {
    const cls = 'bar' + (b.restricted ? ' restricted' : (b.on_line ? '' : ' standalone'));
    const rect = sv('rect', { class: cls, x: b.x, y: b.y, width: b.w, height: b.h });
    const t = sv('title'); t.textContent = `bar ${b.idx} (${b.purpose})`; rect.append(t);
    rect.addEventListener('click', () => openBar(b.idx, rect));
    rect.dataset.idx = b.idx;
    svg.append(rect);
  }
  const m = location.hash.match(/^#bar-(\d+)$/);
  if (m) openBar(+m[1], svg.querySelector(`[data-idx="${m[1]}"]`));
}

for (const b of document.querySelectorAll('[data-zoom]')) b.addEventListener('click', () => setZoom(+b.dataset.zoom));
const tb = document.getElementById('t-bars'), tw = document.getElementById('t-words');
const sync = () => { svg.classList.toggle('nobars', !tb.checked); svg.classList.toggle('nowords', !tw.checked); };
tb.addEventListener('change', sync); tw.addEventListener('change', sync); sync();
load();
