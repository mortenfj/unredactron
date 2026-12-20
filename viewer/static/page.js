// Page viewer: native image, nearest-neighbour zoom, SVG overlay, bar panel.
// All data is inserted with textContent / attributes, never innerHTML.
const SVGNS = 'http://www.w3.org/2000/svg';
const wrap = document.getElementById('pagewrap');
const img = document.getElementById('pageimg');
const svg = document.getElementById('overlay');
const panel = document.getElementById('panel');
const stage = document.getElementById('stage');
const SHA = wrap.dataset.sha, PAGE = wrap.dataset.page;
const W = +wrap.dataset.w, H = +wrap.dataset.h;
const CROP_SCALE = 8;
const SLUG = { non_victim_likely: 'nv', staff_privacy: 'sp', victim_likely: 'vl',
  uncertain: 'un', unclassified: 'uc' };
// colours for marks drawn on the light crop and on the dark charts
const C = { x: '#2f6bd8', y: '#0b8a63', word: '#c2379b', ink: '#d9d3c7', left: '#6f9cf0', right: '#e3708a' };
const zq = new URLSearchParams(location.search).get('z');
const ZMAX = 10;
const zok = v => /^([1-9]|10)$/.test(String(v));
let zoom = +(zok(zq) ? zq : (zok(localStorage.getItem('viewer.zoom')) ? localStorage.getItem('viewer.zoom') : 1));
const zin = document.getElementById('zoom'), zout = document.getElementById('zoomval');
let bars = [], selIdx = null;
const EMPTY = panel.firstElementChild.cloneNode(true);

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
  z = Math.max(1, Math.min(ZMAX, Math.round(z)));
  // keep the point at the centre of the stage fixed while zooming
  const cx = (stage.scrollLeft + stage.clientWidth / 2) / (W * zoom || 1);
  const cy = (stage.scrollTop + stage.clientHeight / 2) / (H * zoom || 1);
  zoom = z;
  localStorage.setItem('viewer.zoom', z);
  img.style.width = (W * z) + 'px';
  img.style.height = (H * z) + 'px';
  svg.setAttribute('width', W * z);
  svg.setAttribute('height', H * z);
  if (zin) zin.value = z;
  if (zout) zout.textContent = z + '×';
  stage.scrollLeft = cx * W * z - stage.clientWidth / 2;
  stage.scrollTop = cy * H * z - stage.clientHeight / 2;
}

// tiny line chart: series = [{pts:[[x,y],...], color}], vlines = [{x, color}]
function chart(series, { w = 400, h = 90, vlines = [], label = '' } = {}) {
  const all = series.flatMap(s => s.pts);
  const box = el('div');
  if (!all.length) { box.append(el('p', { class: 'cap' }, 'no data')); return box; }
  let xs = all.map(p => p[0]).concat(vlines.map(v => v.x).filter(x => x !== null)), ys = all.map(p => p[1]);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (x1 === x0) x1 = x0 + 1;
  if (y1 - y0 < 1e-6) { y0 -= 0.5; y1 += 0.5; }
  const pad = 6, sx = x => pad + (x - x0) / (x1 - x0) * (w - 2 * pad),
    sy = y => h - pad - (y - y0) / (y1 - y0) * (h - 2 * pad);
  const s = sv('svg', { viewBox: `0 0 ${w} ${h}`, height: h, class: 'chart', preserveAspectRatio: 'none' });
  for (const g of [0.25, 0.5, 0.75]) s.append(sv('line', { x1: 0, x2: w, y1: h * g, y2: h * g, stroke: '#2a2724' }));
  for (const v of vlines) {
    if (v.x === null || v.x === undefined) continue;
    s.append(sv('line', { x1: sx(v.x), x2: sx(v.x), y1: 0, y2: h, stroke: v.color, 'stroke-dasharray': '3,3' }));
  }
  for (const se of series) {
    s.append(sv('polyline', { points: se.pts.map(p => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' '), stroke: se.color }));
  }
  box.append(s, el('div', { class: 'cap' }, `${label}   x ${fmt(x0, 1)}..${fmt(x1, 1)}   y ${fmt(y0, 2)}..${fmt(y1, 2)}`));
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
  if (e.left !== null) line((e.left - x0) * s, 0, (e.left - x0) * s, (y1 - y0) * s, C.x);
  if (e.right !== null) line((e.right - x0) * s, 0, (e.right - x0) * s, (y1 - y0) * s, C.x);
  if (e.top !== null) line(0, (e.top - y0) * s, (x1 - x0) * s, (e.top - y0) * s, C.y);
  if (e.bottom !== null) line(0, (e.bottom - y0) * s, (x1 - x0) * s, (e.bottom - y0) * s, C.y);
  for (const w of [d.left_word, d.right_word]) {
    if (!w) continue;
    o.append(sv('rect', { x: (w.x0 - x0) * s, y: (w.y0 - y0) * s, width: (w.x1 - w.x0) * s, height: (w.y1 - w.y0) * s, fill: 'none', stroke: C.word, 'stroke-width': 1 }));
  }
  box.append(im, o);
  return box;
}

function renderSection(sec) {
  const box = el('div', { class: 'sec-p' },
    el('h3', {}, sec.title, el('span', { class: 'st ' + sec.status }, sec.status.replace('_', ' '))),
    el('div', { class: 'cap' }, 'source: ' + sec.source));
  if (sec.status === 'withheld') box.append(el('p', { class: 'cap' }, sec.note));
  else if (sec.status === 'not_available') { /* the badge says it */ }
  else if (Array.isArray(sec.data)) {
    const t = el('table', { class: 'list' });
    for (const row of sec.data) t.append(el('tr', {}, ...Object.values(row).map(v => el('td', {}, fmt(v)))));
    box.append(t);
  } else if (sec.data && typeof sec.data === 'object') box.append(kv(sec.data));
  else box.append(el('p', {}, fmt(sec.data)));
  return box;
}

// ---- candidates (Phase 3): hypotheses that fit the width; never results
let cand = null;  // {d, list, i, img, cap, rows, info}

function candStep(dir) {
  if (!cand || !cand.list.length) return;
  candShow((cand.i + dir + cand.list.length) % cand.list.length);
}

function candShow(i) {
  cand.i = i;
  const c = cand.list[i], info = cand.info;
  cand.rows.forEach((r, k) => r.classList.toggle('on', k === i));
  pageCand(c);
  if (cand.img) {
    cand.img.src = `/overlay/${SHA}/${PAGE}/${cand.idx}/${c.rank}.png?scale=${cand.scale}${snapQ()}`;
    const pw = info.pillow_widths ? info.pillow_widths[i] : null;
    cand.cap.replaceChildren(
      el('b', {}, `${i + 1} / ${cand.list.length}  `), el('span', { class: 'cand' }, c.text), '  ',
      el('span', { class: 'evl' + (c.fits ? '' : ' no') }, c.evidence_label),
      el('br'), `width error ${fmt(c.err, 2)} px · drawn width ${fmt(pw, 2)} px vs gap ${fmt(cand.d.gap_px, 2)} px`,
      el('br'), el('span', { class: 'snapnote' }, ''));
    if (tsnap && tsnap.checked) {
      const want = c.rank, idx = cand.idx;
      fetch(`/overlay/${SHA}/${PAGE}/${idx}/${want}.png?info=1${snapQ()}`).then(r => r.ok ? r.json() : null).then(j => {
        const n = cand.cap.querySelector('.snapnote');
        if (n && j && j.snap && cand.idx === idx && cand.list[cand.i].rank === want) n.textContent = j.snap.note;
      }).catch(() => {});
    }
  }
}

let candShowAll = false;

// edge enhancement of the selected cleared bar (server PNG of the bar's window; viewer/enhance.py)
const ENH_MX = 14, ENH_MY = 8;
const tenh = document.getElementById('t-enh'), enhM = document.getElementById('enh-method');
const enhK = document.getElementById('enh-k'), enhKv = document.getElementById('enh-kval');
const enhDeep = document.getElementById('t-enh-deep');
let enhTimer = null;
function pageEnh() {
  const old = svg.querySelector('.pageenh');
  if (old) old.remove();
  if (!tenh || !tenh.checked || selIdx === null) return;
  const b = bars.find(x => x.idx === selIdx);
  if (!b || b.restricted || b.purpose !== 'non_victim_likely') return;
  const x0 = Math.max(0, b.x - ENH_MX), y0 = Math.max(0, b.y - ENH_MY);
  const x1 = Math.min(W, b.x + b.w + ENH_MX), y1 = Math.min(H, b.y + b.h + ENH_MY);
  const im = sv('image', { class: 'pageenh', x: x0, y: y0, width: x1 - x0, height: y1 - y0, preserveAspectRatio: 'none',
    href: `/enhance/${SHA}/${PAGE}/${b.idx}.png?method=${enhM.value}&k=${(+enhK.value).toFixed(1)}` +
      (enhDeep && enhDeep.checked ? '&deep=1' : '') });
  im.addEventListener('click', () => openBar(b.idx));
  const pc = svg.querySelector('.pagecand');
  if (pc) svg.insertBefore(im, pc); else svg.append(im);
}

// the selected candidate drawn into its bar on the page image (server PNG of the crop box)
const tsnap = document.getElementById('t-snap');
function snapQ() { return tsnap && tsnap.checked ? '&snap=1' : ''; }
function pageCand(c) {
  const old = svg.querySelector('.pagecand');
  if (old) old.remove();
  const tc = document.getElementById('t-cand');
  if (!c || !cand || !cand.info || !cand.info.available || (tc && !tc.checked)) return;
  const [x0, y0, x1, y1] = cand.info.crop_box;
  const im = sv('image', { class: 'pagecand', x: x0, y: y0, width: x1 - x0, height: y1 - y0,
    preserveAspectRatio: 'none', href: `/overlay/${SHA}/${PAGE}/${cand.idx}/${c.rank}.png?scale=6&mode=page${snapQ()}` });
  im.addEventListener('click', () => openBar(cand.idx));
  svg.append(im);
}

function llrCell(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return el('td', { class: 'llr', title: 'pixels not scored' }, '-');
  const cls = v > 0 ? 'llr pos' : (v < -3 ? 'llr neg' : 'llr');
  return el('td', { class: cls, title: 'pixel log-likelihood ratio (nats)' }, (v > 0 ? '+' : '') + fmt(v, 1));
}
let candLast = null;
function rerenderCandidates() {
  if (!candLast) return;
  const [sec, ov, node] = candLast;
  const fresh = renderCandidates(sec, ov);
  node.replaceWith(fresh);
}

function renderCandidates(sec, ov) {
  const d = sec.data;
  const box = el('div', { class: 'sec-p cands' },
    el('h3', {}, sec.title, el('span', { class: 'st ok' }, 'trust levels')),
    el('div', { class: 'cap' }, 'source: ' + sec.source),
    el('p', { class: 'hyp' }, el('b', {}, 'Hypotheses'),
      'These fit the width; width alone cannot identify the text. Trust levels: ',
      el('span', { class: 'evl t-supported' }, 'Supported'), ' seen in the corpus and its person is named on the line or page ' +
      '(on the realistic self-test, a Supported top candidate was right only 53-62% of the time); ',
      el('span', { class: 'evl t-plausible' }, 'Plausible'), ' one of the two; ',
      el('span', { class: 'evl t-width_only' }, 'Fits (width only)'), ' neither. ',
      'Pixels: log-likelihood ratio of the page pixels at the gap edges under this text vs. a typical one ',
      '(only when the visible line is fitted exact or good; above 0 needed for Supported, below -3 caps at Plausible). ',
      'All of these remain hypotheses.'));
  candLast = [sec, ov, box];
  const bt = d.n_fit_by_tier || {};
  const src = Object.entries(d.n_fit_by_source || {}).map(([k, v]) => `${k} ${v}`).join(', ') || '-';
  box.append(kv({
    slot: d.slot, status: d.status,
    'gap px': d.gap_px === null ? '-' : `${fmt(d.gap_px, 2)} ± ${fmt(d.sigma_px, 2)} (tolerance ± ${fmt(d.tol_px, 2)})`,
    'font / size': d.font ? `${d.font} ${fmt(d.size_px, 3)} px` : '-',
    'gap status': d.gap_status, 'pool size': d.pool_size,
    'ambiguity (fit)': d.n_fit, 'fit per source': src,
    'context persons': d.context_persons, 'fits of a context person': d.n_fit_context,
    'line fit / pixels': `${d.fit_quality || '-'} / ${d.pixel_status || 'not scored'}`,
    'fits per trust level': Object.keys(bt).length
      ? `supported ${bt.supported || 0} · plausible ${bt.plausible || 0} · width only ${bt.width_only || 0}` : '-',
  }));
  cand = null;
  if (d.status !== 'ok') {
    box.append(el('p', { class: 'cap' }, d.status === 'skipped' ? 'Slot type not attempted.' : 'Gap could not be measured; no candidates.'));
    return box;
  }
  const all = d.candidates || [];
  if (!all.length) { box.append(el('p', { class: 'cap' }, 'Nothing fits the width.')); return box; }
  // hide width-only fits when at least one better candidate exists (toggle to show all)
  const better = all.some(c => c.evidence_tier && !['width_only', 'none'].includes(c.evidence_tier));
  const showAll = !better || candShowAll;
  const list = showAll ? all : all.filter(c => c.evidence_tier !== 'width_only');
  cand = { d, list, i: 0, idx: selIdx, rows: [], info: (ov && ov.data) || {}, img: null, cap: null };
  // overlay
  const info = cand.info;
  box.append(el('h3', {}, 'Overlay', el('span', { class: 'keys-i' }, el('kbd', {}, ','), ' ', el('kbd', {}, '.'))));
  if (info.available) {
    const [x0, , x1] = info.crop_box;
    // render at roughly 2x the panel width, shown fitted to the panel; click for full size
    cand.scale = Math.max(2, Math.min(8, Math.round(800 / Math.max(1, x1 - x0))));
    cand.img = el('img', { alt: 'candidate drawn over the bar', title: 'click: full size / fit' });
    cand.img.addEventListener('click', () => cand.img.parentElement.classList.toggle('full'));
    const prev = el('button', { type: 'button', title: 'previous candidate (,)' }, '‹');
    const next = el('button', { type: 'button', title: 'next candidate (.)' }, '›');
    prev.addEventListener('click', () => candStep(-1));
    next.addEventListener('click', () => candStep(1));
    cand.cap = el('div', { class: 'ovcap' });
    box.append(el('div', { class: 'crop ov' }, cand.img), el('div', { class: 'ovnav' }, prev, cand.cap, next),
      el('p', { class: 'cap' + (info.method === 'measured' ? '' : ' warn') }, info.note,
        ' Drawn with Pillow at the fitted font and size: close to, not identical with, the pipeline renderer. ',
        el('b', { class: 'c-a' }, '┆ gap start / end')));
  } else {
    box.append(el('p', { class: 'cap' }, (info && info.note) || (ov ? ov.status.replace('_', ' ') : 'overlay not available')));
  }
  // list
  const extra = d.extra_scores || [];
  const t = el('table', { class: 'list cl' });
  const glm = d.glm;
  t.append(el('tr', {}, ...['#', 'text', 'trust', 'pixels', ...(glm ? ['GLM'] : []), 'err px', 'ctx', 'page', 'docs', ...extra, 'fits', 'prior', 'source']
    .map(h => el('th', h === 'GLM' ? { title: 'GLM context opinion: information only, not evidence' } : {}, h))));
  // pixel ties: fitting candidates whose pixel score equals this one's (their differing letters are hidden)
  const llrs = all.filter(c => c.fits && typeof c.loglik_ratio === 'number').map(c => c.loglik_ratio);
  const ties = c => typeof c.loglik_ratio !== 'number' ? 0 : llrs.filter(v => Math.abs(v - c.loglik_ratio) < 0.05).length - 1;
  list.forEach((c, k) => {
    const nt = c.fits ? ties(c) : 0;
    const tr = el('tr', { class: c.fits ? '' : 'nofit' },
      el('td', {}, c.rank), el('td', { class: 'cand' }, c.text),
      el('td', {}, el('span', { class: 'evl t-' + (c.evidence_tier || 'width_only') + (c.fits ? '' : ' no') }, c.evidence_label)),
      nt > 0 && Math.abs(c.loglik_ratio) > 3
        ? (() => { const td = llrCell(c.loglik_ratio); td.append(el('span', { class: 'tie', title:
            `pixels cannot tell this from ${nt} other fitting candidate(s): the letters that differ are hidden` }, ` =${nt}`)); return td; })()
        : llrCell(c.loglik_ratio),
      ...(glm ? [el('td', { class: 'glmp', title: 'GLM: chance this fits the visible context (information only)' },
        glm.p[c.text] === undefined ? '' : Math.round(100 * glm.p[c.text]) + '%')] : []),
      el('td', {}, fmt(c.err, 2)),
      el('td', { title: 'belongs to a person named on this line (or the gate role)' }, c.context_person ? '●' : ''),
      el('td', { title: 'its person is named in the visible text of this page' }, c.person_on_page ? '●' : ''),
      el('td', { title: 'corpus documents the exact text occurs in (0 = generated, never seen)' },
        c.n_docs === undefined ? '-' : String(c.n_docs)),
      ...extra.map(x => el('td', {}, fmt(c[x], 2))),
      el('td', {}, c.fits ? 'yes' : 'no'), el('td', {}, fmt(c.prior, 2)), el('td', {}, c.source || '-'));
    tr.addEventListener('click', () => { if (cand) candShow(k); });
    cand.rows.push(tr);
    t.append(tr);
  });
  const nHidden = all.length - list.length;
  const tog = el('button', { type: 'button', class: 'linkbtn' },
    showAll ? (better ? 'hide width-only fits' : '') : `show ${nHidden} width-only fits`);
  tog.addEventListener('click', () => { candShowAll = !candShowAll; rerenderCandidates(); });
  box.append(el('h3', {}, `Candidates (${list.filter(c => c.fits).length} of ${d.n_fit} fitting shown` +
    (list.some(c => !c.fits) ? ', then the nearest that do not fit)' : ')'), better ? tog : ''), el('div', { class: 'tw' }, t),
    el('p', { class: 'cap' }, 'Ranked: trust level first, then a person named on the line, then how many corpus ' +
      'documents contain the text, then prior, then width error. "Fits (width only)" means the text has the right ' +
      'width and nothing more.'));
  if (glm) {
    box.append(el('div', { class: 'glmbox' },
      el('h3', {}, 'GLM context opinion', el('span', { class: 'st warn' }, 'information only')),
      el('p', { class: 'cap' }, 'GLM read the visible text around this bar (no pixels, no widths) and rated the top ' +
        Object.keys(glm.p).length + ' fitting candidates. None of them: ' + Math.round(100 * glm.none) + '%. ' +
        'Not used in ranking or trust levels. On the self-test it helped names a little (66% to 71% right at rank 1) ' +
        'and hurt emails (72% to 44%); when it was confident it was right about 4 times in 5.'),
      glm.why ? el('p', { class: 'glmwhy' }, '“' + glm.why + '”') : ''));
  }
  if (cand.img) candShow(0);
  else cand.rows[0].classList.add('on');
  return box;
}

function panelHead(d) {
  const nav = el('span', { class: 'nav' },
    el('button', { type: 'button', title: 'previous bar ([)' }, '['),
    el('button', { type: 'button', title: 'next bar (])' }, ']'));
  nav.children[0].addEventListener('click', () => step(-1));
  nav.children[1].addEventListener('click', () => step(1));
  const sw = el('i', { class: 'p-' + (SLUG[d.purpose] || 'un') });
  return el('div', { class: 'ph' }, el('h2', {}, `bar ${d.idx}`),
    el('span', { class: 'pur' }, sw, d.purpose), nav);
}

function renderPanel(d) {
  panel.replaceChildren(panelHead(d));
  if (d.restricted) {
    panel.append(el('div', { class: 'withheld-box', role: 'img', 'aria-label': 'withheld' }),
      el('p', { class: 'notice' }, d.note),
      el('h3', {}, 'Location and size'), kv({ x: d.x, y: d.y, w: d.w, h: d.h }));
    return;
  }
  const e = d.edges;
  panel.append(el('h3', {}, `Magnified crop  ×${CROP_SCALE} nearest neighbour`), cropView(d),
    el('div', { class: 'cap' }, el('b', { class: 'c-x' }, '│ x edges'), '   ',
      el('b', { class: 'c-y' }, '─ y edges'), '   ', el('b', { class: 'c-w' }, '□ neighbour words')));
  panel.append(el('h3', {}, 'Geometry'), kv({
    'bbox x, y': `${d.bbox.x}, ${d.bbox.y}`, 'bbox w × h': `${d.bbox.w} × ${d.bbox.h}`,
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
  if (d.line_text) panel.append(el('div', { class: 'linetext' }, d.line_text));
  const rp = d.row_profile;
  panel.append(el('h3', {}, `Gray profile along row y=${rp.y}`),
    chart([{ pts: rp.values.map((v, i) => [rp.x0 + i, v]), color: C.ink }],
      { vlines: [{ x: e.left, color: C.left }, { x: e.right, color: C.left }], label: 'x px / gray' }));
  panel.append(el('h3', {}, 'Per-row edge estimates'),
    chart([{ pts: d.edge_series.left, color: C.left }], { label: 'left: row y / edge x', h: 64 }),
    chart([{ pts: d.edge_series.right, color: C.right }], { label: 'right: row y / edge x', h: 64 }));
  cand = null;
  const secs = d.sections || [];
  const ov = secs.find(x => x.key === 'overlay');
  for (const sec of secs) {
    if (sec.key === 'candidates' && sec.status === 'ok') panel.append(renderCandidates(sec, ov));
    else if (sec.key === 'overlay' && sec.status === 'ok') continue;  // drawn inside the candidates section
    else panel.append(renderSection(sec));
  }
}

function nodeFor(idx) { return svg.querySelector(`[data-idx="${idx}"]`); }

function reveal(node) {
  if (!node) return;
  const r = node.getBoundingClientRect(), s = stage.getBoundingClientRect();
  if (r.left < s.left || r.right > s.right || r.top < s.top || r.bottom > s.bottom) {
    stage.scrollLeft += r.left - s.left - (s.width - r.width) / 2;
    stage.scrollTop += r.top - s.top - (s.height - r.height) / 2;
  }
}

async function openBar(idx) {
  if (idx !== selIdx) { const o = svg.querySelector('.pagecand'); if (o) o.remove(); }
  selIdx = idx;
  pageEnh();
  for (const n of svg.querySelectorAll('.sel')) n.classList.remove('sel');
  const node = nodeFor(idx);
  if (node) { node.classList.add('sel'); svg.append(node); reveal(node); }
  const r = await fetch(`/api/bar/${SHA}/${PAGE}/${idx}`);
  if (idx !== selIdx) return;  // a newer selection won
  if (!r.ok) { panel.replaceChildren(el('p', {}, `error ${r.status}`)); return; }
  renderPanel(await r.json());
  panel.scrollTop = 0;
  history.replaceState(null, '', `#bar-${idx}`);
}

function step(dir) {
  if (!bars.length) return;
  const order = bars.map(b => b.idx);
  const i = order.indexOf(selIdx);
  const next = i < 0 ? (dir > 0 ? 0 : order.length - 1) : (i + dir + order.length) % order.length;
  openBar(order[next]);
}

function clearSel() {
  selIdx = null;
  cand = null;
  pageCand(null);
  pageEnh();
  for (const n of svg.querySelectorAll('.sel')) n.classList.remove('sel');
  history.replaceState(null, '', location.pathname);
  panel.replaceChildren(EMPTY.cloneNode(true));
}

async function load() {
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  setZoom(zoom);
  const r = await fetch(`/api/page/${SHA}/${PAGE}`);
  const d = await r.json();
  for (const w of d.words) {
    svg.append(sv('rect', { class: 'word', x: w.x0, y: w.y0, width: w.x1 - w.x0, height: w.y1 - w.y0 }));
  }
  // reading order: top to bottom, then left to right
  bars = d.bars.slice().sort((a, b) => (a.y - b.y) || (a.x - b.x));
  for (const b of d.bars) {
    const cls = 'bar ' + (b.restricted ? 'restricted' : 'p-' + (SLUG[b.purpose] || 'uc') +
      (b.on_line ? '' : ' standalone'));
    const rect = sv('rect', { class: cls, x: b.x, y: b.y, width: b.w, height: b.h });
    const t = sv('title'); t.textContent = `bar ${b.idx} · ${b.purpose}`; rect.append(t);
    rect.addEventListener('click', () => openBar(b.idx));
    rect.dataset.idx = b.idx;
    svg.append(rect);
  }
  const m = location.hash.match(/^#bar-(\d+)$/);
  if (m) openBar(+m[1]);
}

if (zin) zin.addEventListener('input', () => setZoom(+zin.value));
const tb = document.getElementById('t-bars'), tw = document.getElementById('t-words');
const sync = () => { svg.classList.toggle('nobars', !tb.checked); svg.classList.toggle('nowords', !tw.checked); };
tb.addEventListener('change', sync); tw.addEventListener('change', sync); sync();
if (tenh) {
  tenh.checked = localStorage.getItem('viewer.enh') === '1';
  enhM.value = localStorage.getItem('viewer.enh.method') || 'unmix';
  enhK.value = localStorage.getItem('viewer.enh.k') || '0.6';
  enhKv.textContent = (+enhK.value).toFixed(1);
  const save = () => {
    localStorage.setItem('viewer.enh', tenh.checked ? '1' : '0');
    localStorage.setItem('viewer.enh.method', enhM.value);
    localStorage.setItem('viewer.enh.k', enhK.value);
  };
  tenh.addEventListener('change', () => { save(); pageEnh(); });
  enhM.addEventListener('change', () => { save(); pageEnh(); });
  if (enhDeep) {
    enhDeep.checked = localStorage.getItem('viewer.enh.deep') === '1';
    enhDeep.addEventListener('change', () => {
      localStorage.setItem('viewer.enh.deep', enhDeep.checked ? '1' : '0');
      pageEnh();
    });
  }
  enhK.addEventListener('input', () => {
    enhKv.textContent = (+enhK.value).toFixed(1);
    clearTimeout(enhTimer);
    enhTimer = setTimeout(() => { save(); pageEnh(); }, 80);
  });
}
if (tsnap) {
  tsnap.checked = localStorage.getItem('viewer.snap') === '1';
  tsnap.addEventListener('change', () => {
    localStorage.setItem('viewer.snap', tsnap.checked ? '1' : '0');
    if (cand && cand.list) candStep(0);
  });
}
const tcand = document.getElementById('t-cand');
if (tcand) {
  tcand.checked = localStorage.getItem('viewer.pagecand') !== '0';
  tcand.addEventListener('change', () => {
    localStorage.setItem('viewer.pagecand', tcand.checked ? '1' : '0');
    pageCand(cand && cand.list ? cand.list[cand.i] : null);
  });
}

document.addEventListener('keydown', ev => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey || ev.target.closest('input, textarea, select')) return;
  const go = id => { const a = document.getElementById(id); if (a) location.href = a.href; };
  const k = ev.key;
  if (k === 'ArrowLeft') go('prev');
  else if (k === 'ArrowRight') go('next');
  else if (k >= '1' && k <= '9') setZoom(+k);
  else if (k === '0') setZoom(10);
  else if (k === '+' || k === '=') setZoom(zoom + 1);
  else if (k === '-') setZoom(zoom - 1);
  else if (k === ']') step(1);
  else if (k === '[') step(-1);
  else if (k === ',') candStep(-1);
  else if (k === '.') candStep(1);
  else if (k === 'b') { tb.checked = !tb.checked; sync(); }
  else if (k === 'w') { tw.checked = !tw.checked; sync(); }
  else if (k === 'd' && enhDeep) { enhDeep.checked = !enhDeep.checked; enhDeep.dispatchEvent(new Event('change')); }
  else if (k === 'e' && tenh) { tenh.checked = !tenh.checked; tenh.dispatchEvent(new Event('change')); }
  else if (k === 's' && tsnap) { tsnap.checked = !tsnap.checked; tsnap.dispatchEvent(new Event('change')); }
  else if (k === 'o' && tcand) { tcand.checked = !tcand.checked; tcand.dispatchEvent(new Event('change')); }
  else if (k === 'Escape' && selIdx !== null) clearSel();
  else return;
  ev.preventDefault();
});
load();
