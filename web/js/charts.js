// Charts tab: Plotly figures from /api/chats/{id}/charts.
import { get } from './state.js';
import { api } from './api.js';
import { esc } from './markdown.js';

export async function renderCharts() {
  const s = get();
  const view = document.getElementById('view');
  if (!s.activeChat || !s.activeChat.dataset) { view.innerHTML = ''; return; }
  view.innerHTML = '<div class="trace-muted" style="padding:24px">Loading charts…</div>';
  try {
    const { charts } = await api.charts(s.activeChat.id);
    view.innerHTML = charts.map((c, i) =>
      `<div class="chart-card"><h3>${esc(c.name)}</h3><div id="chart-${i}" style="height:340px"></div></div>`).join('');
    charts.forEach((c, i) => Plotly.newPlot(`chart-${i}`, c.fig.data, c.fig.layout || {}, { responsive: true }));
  } catch (e) { view.innerHTML = `<div class="trace-muted" style="padding:24px">${esc(e.message)}</div>`; }
}