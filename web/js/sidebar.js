// Sidebar: header, New chat, search, chat list (badge + hover menu), footer.
import { get, set } from './state.js';
import { api } from './api.js';
import { I } from './icons.js';
import { esc } from './markdown.js';
import { renameModal, confirmModal } from './modals.js';
import { toast } from './toast.js';

let searchTimer = null;

export async function refreshChats() {
  const q = get().search;
  try { set({ chats: await api.listChats(q) }); } catch (e) { toast('Could not load chats: ' + e.message); }
}

function title(c) {
  if (c.title && c.title !== 'New chat') return c.title;
  if (c.dataset_name) return c.dataset_name.replace(/\.[^.]+$/, '');
  return 'New chat';
}

export function renderSidebar() {
  const s = get();
  const el = document.getElementById('sidebar');
  const hadFocus = document.activeElement && document.activeElement.id === 'sd-q';
  const caret = hadFocus ? document.activeElement.selectionStart : null;
  el.classList.toggle('collapsed', s.prefs.sidebar_collapsed);
  const rows = s.chats.map((c) => `
    <div class="chat-row ${s.activeChat && s.activeChat.id === c.id ? 'active' : ''}" data-id="${c.id}">
      <button class="title" data-act="open">${c.pinned ? I.pin : ''}${esc(title(c))}</button>
      <span class="chat-badge">${I.doc}${c.file_count || 0}</span>
      <button class="ghost-btn menu-btn" data-act="menu" aria-label="Chat menu">${I.more}</button>
    </div>`).join('') || '<div class="trace-muted" style="padding:8px 14px">No chats yet</div>';

  const initial = (s.config.user_name || 't').trim().slice(0, 1).toUpperCase() || 'T';
  const kb = s.activeChat && s.activeChat.dataset ? (s.streaming ? 'Indexing…' : 'Ready') : 'No dataset';

  el.innerHTML = `
    <div class="sd-header">
      <span class="ico">${I.spark}</span><span class="wordmark">${esc(s.config.app_name)}</span>
      <div class="sd-actions">
        <button class="ghost-btn" data-act="panel" aria-label="Toggle sidebar">${I.panel}</button>
        <button class="ghost-btn" data-act="collapse" aria-label="Collapse sidebar">${I.chevron}</button>
      </div>
    </div>
    <div class="new-chat"><button class="btn-primary" data-act="new">${I.plus} New chat</button></div>
    <div class="sd-search">${I.search}<input id="sd-q" placeholder="Search chats" value="${esc(s.search)}" /></div>
    <div class="chat-list" id="chat-list">${rows}</div>
    <div class="sd-footer">
      <div class="avatar">${esc(initial)}</div>
      <div><div class="kb-line">Knowledge base: ${kb}</div>
      <div class="model-line">${esc(s.config.model)}</div></div>
    </div>`;

  el.querySelector('[data-act="new"]').onclick = newChat;
  el.querySelector('[data-act="collapse"]').onclick = () => set({ prefs: { ...s.prefs, sidebar_collapsed: true } });
  el.querySelector('[data-act="panel"]').onclick = () => set({ prefs: { ...s.prefs, sidebar_collapsed: false } });
  const qi = el.querySelector('#sd-q');
  qi.oninput = () => { s.search = qi.value; clearTimeout(searchTimer); searchTimer = setTimeout(refreshChats, 200); };
  el.querySelector('#chat-list').onclick = onListClick;
  el.querySelector('#chat-list').onkeydown = onListKey;
  if (hadFocus) { const n = el.querySelector('#sd-q'); n.focus(); if (caret != null) n.setSelectionRange(caret, caret); }
}

async function newChat() {
  try {
    const { id } = await api.createChat();
    await openChat(id);
    await refreshChats();
  } catch (e) { toast('New chat failed: ' + e.message); }
}

export async function openChat(id) {
  try {
    const chat = await api.getChat(id);
    set({ activeChat: chat, messages: chat.messages || [], view: 'Chat', inspectMsg: null });
    await refreshChats();
  } catch (e) { toast('Open failed: ' + e.message); }
}

function onListClick(e) {
  const row = e.target.closest('.chat-row');
  if (!row) return;
  const id = row.dataset.id;
  const act = e.target.closest('[data-act]')?.dataset.act;
  if (act === 'open') openChat(id);
  else if (act === 'menu') openMenu(row, id);
}

function openMenu(row, id) {
  row.querySelector('.menu-btn')?.removeAttribute('data-open');
  const c = get().chats.find((x) => x.id === id);
  const menu = document.createElement('div');
  menu.className = 'chat-badge';
  menu.style.cssText = 'position:absolute;right:8px;flex-direction:column;gap:4px;padding:6px;cursor:auto';
  menu.innerHTML = `<button class="ghost-btn" data-m="rename" aria-label="Rename">${I.doc} Rename</button>
    <button class="ghost-btn" data-m="pin" aria-label="Pin">${I.pin} ${c.pinned ? 'Unpin' : 'Pin'}</button>
    <button class="ghost-btn" data-m="delete" aria-label="Delete">${I.x} Delete</button>`;
  row.style.position = 'relative';
  row.appendChild(menu);
  menu.onclick = async (ev) => {
    const m = ev.target.closest('[data-m]')?.dataset.m;
    menu.remove();
    if (m === 'rename') renameModal(title(c), (v) => api.patchChat(id, { title: v }).then(refreshChats).then(() => get().activeChat?.id === id && openChat(id)));
    if (m === 'pin') { await api.patchChat(id, { pinned: !c.pinned }); await refreshChats(); }
    if (m === 'delete') confirmModal('Delete chat?', 'This cannot be undone.', async () => {
      await api.deleteChat(id); await refreshChats();
      if (get().activeChat?.id === id) set({ activeChat: null, messages: [] });
    });
  };
}

function onListKey(e) {
  const rows = [...document.querySelectorAll('.chat-row')];
  const i = rows.indexOf(document.activeElement.closest('.chat-row'));
  if (e.key === 'ArrowDown') { e.preventDefault(); rows[Math.min(i + 1, rows.length - 1)]?.querySelector('.title').focus(); }
  if (e.key === 'ArrowUp') { e.preventDefault(); rows[Math.max(i - 1, 0)]?.querySelector('.title').focus(); }
  if (e.key === 'F2' && i >= 0) { e.preventDefault(); const id = rows[i].dataset.id; const c = get().chats.find((x) => x.id === id); renameModal(title(c), (v) => api.patchChat(id, { title: v }).then(refreshChats)); }
  if (e.key === 'Delete' && i >= 0) { e.preventDefault(); const id = rows[i].dataset.id; confirmModal('Delete chat?', 'This cannot be undone.', async () => { await api.deleteChat(id); await refreshChats(); }); }
}