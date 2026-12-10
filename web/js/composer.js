// Composer: auto-growing textarea, + attach, file chip, model, send/stop.
import { get, set } from './state.js';
import { api } from './api.js';
import { I } from './icons.js';
import { esc } from './markdown.js';
import { postSSEForm } from './sse.js';
import { toast } from './toast.js';
import { sendMessage, stopStreaming } from './chatview.js';

let attached = null; // {file, name, rows, cols}

export function renderComposer() {
  const s = get();
  const has = !!(s.activeChat && s.activeChat.dataset);
  const chip = attached
    ? `<span class="file-chip">${I.doc}<span class="badge">${esc(attached.name.split('.').pop().toUpperCase())}</span>${esc(attached.name)}${attached.rows != null ? ` <span class="trace-muted">${attached.rows}×${attached.cols}</span>` : ''}<button class="x" id="chip-x" aria-label="Remove file">${I.x}</button></span>`
    : '';
  const el = document.getElementById('composer');
  el.innerHTML = `<div class="composer-card">
    <textarea id="c-text" rows="1" placeholder="${has ? 'Ask anything about your data…' : 'Upload a dataset to start asking questions'}"></textarea>
    <div class="composer-row">
      <button class="square-btn" id="c-attach" aria-label="Attach file">${I.plus}</button>
      ${chip}
      <span class="spacer"></span>
      <span class="model-tag">${esc(s.config.model)}</span>
      <button class="send-btn ${s.streaming ? 'stop' : ''}" id="c-send" ${!has && !attached ? 'disabled' : ''} aria-label="${s.streaming ? 'Stop' : 'Send'}">${s.streaming ? I.stop : I.send}</button>
    </div>
  </div>
  <input type="file" id="c-file" accept=".csv,.xlsx,.xls,.xml" hidden />`;

  const ta = el.querySelector('#c-text');
  ta.oninput = () => { ta.style.height = 'auto'; ta.style.height = Math.min(ta.scrollHeight, 192) + 'px'; };
  ta.onkeydown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); doSend(); }
    if (e.key === 'Escape' && s.streaming) stopStreaming();
  };
  el.querySelector('#c-send').onclick = () => (s.streaming ? stopStreaming() : doSend());
  el.querySelector('#c-attach').onclick = () => el.querySelector('#c-file').click();
  el.querySelector('#c-file').onchange = (e) => { if (e.target.files[0]) pickFile(e.target.files[0]); };
  document.getElementById('chip-x')?.addEventListener('click', () => { attached = null; renderComposer(); });
}

function doSend() {
  const ta = document.getElementById('c-text');
  const text = (ta.value || '').trim();
  if (!text) return;
  if (attached) { uploadFile(attached.file, get().activeChat?.id, true, text); attached = null; return; }
  sendMessage(text);
}

async function pickFile(file) {
  const s = get();
  if (s.activeChat && s.activeChat.dataset) {
    attached = { file, name: file.name };
    renderComposer();
    return;
  }
  // No dataset yet → create a chat and upload.
  try { const { id } = await api.createChat(); await uploadFile(file, id, false, ''); }
  catch (e) { toast('Upload failed: ' + e.message); }
}

// Upload with SSE progress. Used by empty state + composer.
export async function uploadFile(file, chatId, replace, text) {
  const fd = new FormData();
  fd.append('file', file);
  fd.append('replace', replace ? 'true' : 'false');
  const setStage = (label) => { set({ stage: label, streaming: true }); };
  try {
    await postSSEForm(`/api/chats/${chatId}/upload`, fd, (ev, d) => {
      if (ev === 'stage') setStage(d.label);
      else if (ev === 'done') { set({ streaming: false, stage: '' }); toast('Dataset ready'); attached = null; window.dispatchEvent(new CustomEvent('datasetready', { detail: chatId })); if (text) sendMessage(text); }
      else if (ev === 'error') { set({ streaming: false, stage: '' }); toast(d.message); }
    });
  } catch (e) { set({ streaming: false, stage: '' }); toast('Upload failed: ' + e.message); }
}