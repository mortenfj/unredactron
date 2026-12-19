// Candidates list: client-side filter, "only scored" toggle, column sort (same as docs.js).
const f = document.getElementById('filter');
const onlyOpen = document.getElementById('only-open');
const table = document.getElementById('doclist');
const tbody = table.tBodies[0];
const count = document.getElementById('count');
const rows = Array.from(tbody.rows);
const FIT_COL = 6;
const num = td => (td.dataset.v !== undefined ? +td.dataset.v : +td.textContent.replace(/[^0-9.-]/g, '')) || 0;

function apply() {
  const q = f.value.trim().toLowerCase();
  let n = 0;
  for (const tr of rows) {
    const show = (!q || tr.textContent.toLowerCase().includes(q)) &&
      (!onlyOpen.checked || /[0-9]/.test(tr.cells[FIT_COL].textContent));
    tr.hidden = !show;
    if (show) n++;
  }
  count.textContent = n.toLocaleString('en-US');
}
f.addEventListener('input', apply);
onlyOpen.addEventListener('change', apply);

table.tHead.addEventListener('click', ev => {
  const th = ev.target.closest('th[data-k]');
  if (!th) return;
  const col = th.cellIndex, numeric = th.dataset.k === 'n';
  const dir = th.classList.contains('desc') ? 1 : (th.classList.contains('asc') ? -1 : (numeric ? -1 : 1));
  for (const h of table.tHead.rows[0].cells) h.classList.remove('asc', 'desc');
  th.classList.add(dir > 0 ? 'asc' : 'desc');
  const key = tr => numeric ? num(tr.cells[col]) : tr.cells[col].textContent.toLowerCase();
  rows.sort((a, b) => { const x = key(a), y = key(b); return (x < y ? -1 : x > y ? 1 : 0) * dir; });
  tbody.append(...rows);
});

document.addEventListener('keydown', ev => {
  if (ev.key === '/' && document.activeElement !== f) { ev.preventDefault(); f.focus(); f.select(); }
  else if (ev.key === 'Escape' && document.activeElement === f) { f.value = ''; apply(); f.blur(); }
});
