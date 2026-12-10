// Bootstrap: load config/prefs/chats, subscribe, route views, global events.
import { get, set, subscribe } from './state.js';
import { api } from './api.js';
import { applyTheme } from './theme.js';
import { renderSidebar, refreshChats, openChat } from './sidebar.js';
import { renderTopbar } from './topbar.js';
import { renderComposer, uploadFile } from './composer.js';
import { renderChat } from './chatview.js';
import { renderEmpty } from './emptystate.js';
import { renderInspector } from './inspector.js';
import { renderOverview } from './overview.js';
import { renderCharts } from './charts.js';
import { toast } from './toast.js';

function route(s) {
  if (s.view === 'Overview' && s.activeChat && s.activeChat.dataset) return renderOverview();
  if (s.view === 'Charts' && s.activeChat && s.activeChat.dataset) return renderCharts();
  if (s.activeChat && (s.activeChat.dataset || (s.activeChat.messages || []).length)) return renderChat();
  return renderEmpty();
}

function renderAll(s) {
  renderSidebar();
  renderTopbar();
  renderComposer();
  renderInspector();
  route(s);
}

async function boot() {
  try {
    const [config, prefs] = await Promise.all([api.config(), api.prefs()]);
    applyTheme(prefs.theme || 'dark');
    set({ config, prefs: { theme: 'dark', sidebar_collapsed: false, inspector_open: false, ...prefs } });
    await refreshChats();
  } catch (e) { toast('Startup error: ' + e.message); }

  subscribe((s) => {
    if (!boot.done) return;
    renderAll(s);
  });
  boot.done = true;
  renderAll(get());

  // Global shortcuts.
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); document.getElementById('sd-q')?.focus(); }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'i') { e.preventDefault(); const s = get(); set({ prefs: { ...s.prefs, inspector_open: !s.prefs.inspector_open } }); }
  });

  // Whole-window drag & drop.
  const overlay = document.getElementById('drop-overlay');
  let drag = 0;
  window.addEventListener('dragenter', (e) => { e.preventDefault(); drag++; overlay.hidden = false; });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('dragleave', () => { drag--; if (drag <= 0) overlay.hidden = true; });
  window.addEventListener('drop', async (e) => {
    e.preventDefault(); drag = 0; overlay.hidden = true;
    const f = e.dataTransfer.files[0];
    if (!f) return;
    const s = get();
    try { const id = s.activeChat?.id || (await api.createChat()).id; await uploadFile(f, id, !!s.activeChat?.dataset, ''); }
    catch (err) { toast('Upload failed: ' + err.message); }
  });

  // Re-render charts on theme change; open chat after dataset ready.
  window.addEventListener('themechange', () => { if (get().view === 'Charts') renderCharts(); renderTopbar(); });
  window.addEventListener('datasetready', (e) => openChat(e.detail));
}

boot();