// Central store with subscribe().
const state = {
  config: { app_name: 'AI Data Analyst', model: '', user_name: 'there', max_upload_mb: 50 },
  prefs: { theme: 'dark', sidebar_collapsed: false, inspector_open: false },
  chats: [],
  activeChat: null,
  messages: [],
  view: 'Chat',
  streaming: false,
  stage: '',
  inspectMsg: null,
  search: '',
};

const subs = [];
export function get() { return state; }
export function set(patch) { Object.assign(state, patch); emit(); }
export function subscribe(fn) { subs.push(fn); return () => { const i = subs.indexOf(fn); if (i >= 0) subs.splice(i, 1); }; }
function emit() { subs.forEach((f) => { try { f(state); } catch (e) { console.error(e); } }); }