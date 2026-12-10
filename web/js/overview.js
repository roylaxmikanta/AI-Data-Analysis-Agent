// Overview tab: metric cards from /api/chats/{id}/overview.
import { get } from './state.js';
import { api } from './api.js';
import { esc } from './markdown.js';

export async function renderOverview() {
  const s = get();
  const view = document.getElementById('view');
  if (!s.activeChat || !s.activeChat.dataset) { view.innerHTML = ''; return; }
  view.innerHTML = '<div class="trace-muted" style="padding:24px">Loading overview…</div>';
  try {
    const o = await api.overview(s.activeChat.id);
    const cards = [
      ['Rows', o.rows.toLocaleString()], ['Columns', o.cols],
      ['Numeric', o.numeric_cols], ['Missing', o.missing_pct + '%'],
      ['Duplicates', o.duplicates.toLocaleString()],
    ].map(([l, v]) => `<div class="metric"><div class="label">${l}</div><div class="value">${esc(v)}</div></div>`).join('');
    view.innerHTML = `<div class="grid">${cards}</div>
      <div class="chart-card"><h3>Columns</h3>
      <table style="width:100%"><tr class="trace-muted"><td>Column</td><td>DType</td><td>Non-Null</td><td>Null</td><td>Unique</td></tr>
      ${o.columns.map((c) => `<tr><td>${esc(c.name)}</td><td class="trace-muted">${esc(c.dtype)}</td><td>${c.non_null}</td><td>${c.null}</td><td>${c.unique}</td></tr>`).join('')}</table></div>`;
  } catch (e) { view.innerHTML = `<div class="trace-muted" style="padding:24px">${esc(e.message)}</div>`; }
}