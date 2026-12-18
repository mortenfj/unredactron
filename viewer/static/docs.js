// Client-side filter for the document list.
const f = document.getElementById('filter');
f.addEventListener('input', () => {
  const q = f.value.toLowerCase();
  for (const tr of document.querySelectorAll('#doclist tbody tr')) {
    tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none';
  }
});
