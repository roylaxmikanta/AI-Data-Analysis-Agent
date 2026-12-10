// Inspector drawer: Trace / Sources / Dataset for the selected answer.
import { get } from './state.js';
import { api } from './api.js';
import { esc } from './markdown.js';

let tab = 'Trace';

export function renderInspector() {
  const s = get();
  const el = document.getElementById('inspector');
  if (!s.prefs.inspector_open || !s.activeChat) { el.hidden = true; return; }
  el.hidden = false;
  const tabs = ['Trace', 'Sources', 'Dataset'].map((t) =>
    `<button class="tab ${tab === t ? 'active' : ''}" data-t="${t}">${t}</button>`).join('');
  el.innerHTML = `<div class="insp-title" style="padding:12px 14px 0">Inspector</div>
    <div class="insp-tabs">${tabs}</div><div class="insp-body" id="insp-body"></div>`;
  el.querySelectorAll('[data-t]').forEach((b) => (b.onclick = () => { tab = b.dataset.t; renderInspector(); }));
  const body = el.querySelector('#insp-body');
  if (tab === 'Trace') trace(body, s);
  else if (tab === 'Sources') sources(body, s);
  else dataset(body, s);
}

function trace(body, s) {
  const m = s.inspectMsg || [...s.messages].reverse().find((x) => x.role === 'assistant');
  const t = m && m.trace;
  if (!t) { body.innerHTML = '<div class="trace-muted">No answer selected yet.</div>'; return; }
  const sc = t.rerank_top_scores || [];
  let line = `BM25 (${t.bm25_hits}) + FAISS (${t.faiss_hits}) → RRF (${t.rrf_candidates}) → Rerank (top ${sc.length})`;
  line += ` → Quality ${(t.quality_score || 0).toFixed(2)} ${t.quality_source === 'rerank' ? ((t.quality_score || 0) >= 0.5 ? '✓' : '✗') : '(grader)'}`;
  if (t.retries) line += ` → Rewrite #${t.retries} → Retry`;
  const rw = (t.rewritten_queries || []).map((r) => `<div class="trace-line trace-muted">• ${esc(r)}</div>`).join('');
  const tm = t.timings_ms || {};
  const times = Object.entries(tm).map(([k, v]) => `${k} ${(v).toFixed(0)}ms`).join(' · ');
  body.innerHTML = `<div class="trace-line">${esc(line)}</div>
    <div class="trace-line trace-muted">intent: ${esc(t.intent || 'retrieve')}</div>
    ${rw}
    <div class="trace-line trace-muted" style="margin-top:8px">${esc(times)}</div>`;
}

function sources(body, s) {
  const m = s.inspectMsg || [...s.messages].reverse().find((x) => x.role === 'assistant');
  const items = (m && m.sources) || [];
  if (!items.length) { body.innerHTML = '<div class="trace-muted">No sources for this answer.</div>'; return; }
  const sc = (m.trace && m.trace.rerank_top_scores) || [];
  body.innerHTML = items.map((src, i) => {
    const text = typeof src === 'string' ? src : (src.page_content || src.text || '');
    const score = sc[i] != null ? sc[i].toFixed(3) : '—';
    return `<details class="src-item"><summary>${i + 1}. [${score}]</summary>
      <div class="trace-muted">${esc(text.slice(0, 400))}</div></details>`;
  }).join('');
}

async function dataset(body, s) {
  body.innerHTML = '<div class="trace-muted">Loading…</div>';
  try {
    const d = await api.dataset(s.activeChat.id);
    body.innerHTML = `<div class="trace-line"><b>${esc(d.filename)}</b> · ${d.rows}×${d.cols}</div>
      <table class="trace-line" style="width:100%;margin-top:8px"><tr class="trace-muted"><td>Column</td><td>DType</td><td>Nulls</td></tr>
      ${d.columns.map((c) => `<tr><td>${esc(c.name)}</td><td class="trace-muted">${esc(c.dtype)}</td><td class="trace-muted">${c.nulls}</td></tr>`).join('')}</table>`;
  } catch (e) { body.innerHTML = `<div class="trace-muted">${esc(e.message)}</div>`; }
}