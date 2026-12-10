// Top bar: app name + dataset pill, theme + Inspector buttons, view tabs.
import { get, set } from './state.js';
import { I } from './icons.js';
import { esc } from './markdown.js';
import { toggleTheme } from './theme.js';
import { api } from './api.js';
import { renameModal, confirmModal } from './modals.js';

export function renderTopbar() {
  const s = get();
  const ds = s.activeChat && s.activeChat.dataset;
  let dot = '#9a9893', label = 'No dataset — upload a CSV or Excel file';
  if (s.streaming && s.stage === 'Indexing…') { dot = '#d9b36c'; label = 'Indexing…'; }
  else if (ds) { dot = '#8fbf8f'; label = `${ds.filename} · ${ds.rows} rows · ${ds.cols} cols`; }

  const themeIcon = document.documentElement.dataset.theme === 'light' ? I.sun : I.moon;
  const tabs = ['Chat', 'Overview', 'Charts'].map((t) =>
    `<button class="tab ${s.view === t ? 'active' : ''}" data-view="${t}">${t}</button>`).join('');

  document.getElementById('topbar').innerHTML = `
    <div class="tb-left">
      <span class="tb-title">${esc(s.config.app_name)}</span>
      <span class="ds-pill"><span class="ds-dot" style="background:${dot}"></span>${esc(label)}</span>
      ${s.activeChat ? `<span class="tb-title" style="font-size:16px">${esc(s.activeChat.title)}</span>
        <button class="ghost-btn" id="tb-menu" aria-label="Chat menu">${I.more}</button>` : ''}
    </div>
    <div class="tb-right">
      <button class="icon-btn" id="tb-theme" aria-label="Toggle theme">${themeIcon}</button>
      <button class="outline-btn" id="tb-insp" aria-label="Toggle inspector">${I.lines} Inspector</button>
    </div>`;
  document.getElementById('topbar').insertAdjacentHTML('afterend', '');
  const strip = `<div class="tabstrip">${tabs}</div>`;
  let view = document.getElementById('view');
  if (!view.previousElementSibling || !view.previousElementSibling.classList.contains('tabstrip')) {
    view.insertAdjacentHTML('beforebegin', strip);
  } else {
    view.previousElementSibling.outerHTML = strip;
  }

  document.getElementById('tb-theme').onclick = toggleTheme;
  document.getElementById('tb-insp').onclick = () => set({ prefs: { ...s.prefs, inspector_open: !s.prefs.inspector_open } });
  document.querySelectorAll('.tab').forEach((b) => (b.onclick = () => set({ view: b.dataset.view })));
  document.getElementById('tb-menu')?.addEventListener('click', (e) => {
    const id = s.activeChat.id;
    renameModal(s.activeChat.title, (v) => api.patchChat(id, { title: v }).then(() => location.reload()));
  });
}