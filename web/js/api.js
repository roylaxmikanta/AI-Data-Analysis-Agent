// Fetch wrappers for the JSON API.
async function req(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch (e) {}
    throw new Error(detail);
  }
  return r.json();
}
const json = (body) => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

export const api = {
  config: () => req('/api/config'),
  prefs: () => req('/api/prefs'),
  putPrefs: (p) => req('/api/prefs', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(p) }),
  listChats: (q) => req('/api/chats' + (q ? '?q=' + encodeURIComponent(q) : '')),
  createChat: () => req('/api/chats', { method: 'POST' }),
  getChat: (id) => req('/api/chats/' + id),
  patchChat: (id, body) => req('/api/chats/' + id, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  deleteChat: (id) => req('/api/chats/' + id, { method: 'DELETE' }),
  dataset: (id) => req('/api/chats/' + id + '/dataset'),
  overview: (id) => req('/api/chats/' + id + '/overview'),
  charts: (id) => req('/api/chats/' + id + '/charts'),
  stop: (id) => req('/api/chats/' + id + '/stop', { method: 'POST' }),
};