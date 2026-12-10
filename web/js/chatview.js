// Chat view: render messages + stream answers over SSE.
import { get, set } from './state.js';
import { api } from './api.js';
import { postSSE } from './sse.js';
import { I } from './icons.js';
import { md, esc } from './markdown.js';
import { toast } from './toast.js';
import { openChat, refreshChats } from './sidebar.js';

let live = null;
let raf = null;

export function renderChat() {
  const s = get();
  const view = document.getElementById('view');
  if (!s.activeChat) { view.innerHTML = ''; return; }
  const nearBottom = view.scrollHeight - view.scrollTop - view.clientHeight < 120;
  const msgs = s.messages.map(renderMsg).join('');
  const liveHtml = live ? `<div class="msg assistant"><div class="status-line"><span class="spinner"></span>${esc(live.stage || 'Generating…')}</div><div class="body">${md(live.content)}</div></div>` : '';
  view.innerHTML = msgs + liveHtml;
  if (nearBottom || s.streaming) view.scrollTop = view.scrollHeight;
}

function renderMsg(m) {
  if (m.role === 'divider') return `<div class="msg"><div class="trace-muted" style="text-align:center">${esc(m.content)}</div></div>`;
  if (m.role === 'user') return `<div class="msg user"><div class="bubble">${esc(m.content)}</div></div>`;
  const badge = sourceBadge(m.source_type);
  const actions = `<div class="msg-actions">${badge}
    <button data-act="copy" aria-label="Copy">Copy</button>
    <button data-act="regen" aria-label="Regenerate">Regenerate</button>
    <button data-act="inspect" aria-label="How I found this">How I found this</button></div>`;
  return `<div class="msg assistant" data-id="${m.id || ''}"><div class="body">${md(m.content)}</div>${actions}</div>`;
}

function sourceBadge(t) {
  const map = { dataset: ['#6c9bd1', 'Dataset'], 'pandas+dataset': ['#8fbf8f', 'Pandas'],
    web: ['#de7b5a', 'Web'], 'dataset+web': ['#d9b36c', 'Dataset + Web'] };
  const [c, l] = map[t] || ['#9a9893', 'Answer'];
  return `<span class="source-pill"><span class="ds-dot" style="background:${c}"></span>${l}</span>`;
}

function schedule() {
  if (raf) return;
  raf = requestAnimationFrame(() => { raf = null; renderChat(); });
}

export async function sendMessage(text) {
  const s = get();
  if (!s.activeChat) { toast('Create or open a chat first.'); return; }
  const chat = s.activeChat;
  set({ messages: [...s.messages, { role: 'user', content: text }], streaming: true, stage: 'Retrieving…' });
  live = { content: '', stage: 'Retrieving…' };
  renderChat();
  try {
    await postSSE(`/api/chats/${chat.id}/messages`, { content: text }, (ev, d) => {
      if (ev === 'stage') { live.stage = d.label; set({ stage: d.label }); }
      else if (ev === 'token') { live.content += d.text; schedule(); }
      else if (ev === 'trace') live.trace = d;
      else if (ev === 'sources') live.sources = d;
      else if (ev === 'title') chat.title = d.title;
      else if (ev === 'error') toast(d.message);
    });
  } catch (e) { toast('Stream failed: ' + e.message); }
  live = null;
  set({ streaming: false, stage: '' });
  await openChat(chat.id);
  refreshChats();
}

export function stopStreaming() {
  const id = get().activeChat?.id;
  if (id) api.stop(id).catch(() => {});
}

// Message action delegation (copy / regenerate / inspect).
document.addEventListener('click', (e) => {
  const act = e.target.closest('[data-act]')?.dataset.act;
  if (!act) return;
  const msgEl = e.target.closest('.msg.assistant');
  const s = get();
  if (act === 'copy') { navigator.clipboard?.writeText(msgEl.querySelector('.body').innerText); toast('Copied'); }
  if (act === 'regen') { const last = [...s.messages].reverse().find((m) => m.role === 'user'); if (last) sendMessage(last.content); }
  if (act === 'inspect') {
    const idx = [...document.querySelectorAll('.msg.assistant')].indexOf(msgEl);
    const asst = s.messages.filter((m) => m.role === 'assistant');
    set({ prefs: { ...s.prefs, inspector_open: true }, inspectMsg: asst[idx] || asst[asst.length - 1] || null });
  }
});