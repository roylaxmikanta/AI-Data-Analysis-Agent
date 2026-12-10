// Empty state: glowing sparkle, serif heading, dashed drop-zone.
import { get } from './state.js';
import { api } from './api.js';
import { I } from './icons.js';
import { esc } from './markdown.js';
import { uploadFile } from './composer.js';
import { toast } from './toast.js';

export function renderEmpty() {
  const s = get();
  const stage = s.streaming ? (s.stage || 'Reading file…') : '';
  document.getElementById('view').innerHTML = `
    <div class="empty">
      <div class="spark">${I.spark}</div>
      <h1>Ask anything about your data</h1>
      <p>Add a CSV or Excel file to start a chat, then ask questions.</p>
      <div class="dropzone" id="dz">
        <div>${I.doc}</div>
        <div class="dz-title">Upload a file to start a chat</div>
        <div class="dz-sub">click or drag &amp; drop · CSV, XLSX, XML</div>
        ${stage ? `<div class="trace-muted" style="margin-top:10px">${esc(stage)}</div><div class="progress"><i></i></div>` : ''}
      </div>
      <input type="file" id="e-file" accept=".csv,.xlsx,.xls,.xml" hidden />
    </div>`;
  const dz = document.getElementById('dz');
  const fi = document.getElementById('e-file');
  dz.onclick = () => fi.click();
  fi.onchange = (e) => { if (e.target.files[0]) start(e.target.files[0]); };
  dz.ondragover = (e) => { e.preventDefault(); dz.style.borderColor = 'var(--accent)'; };
  dz.ondragleave = () => { dz.style.borderColor = 'var(--bd)'; };
  dz.ondrop = (e) => { e.preventDefault(); dz.style.borderColor = 'var(--bd)'; if (e.dataTransfer.files[0]) start(e.dataTransfer.files[0]); };
}

async function start(file) {
  try {
    const { id } = await api.createChat();
    await uploadFile(file, id, false, '');
  } catch (e) { toast('Upload failed: ' + e.message); }
}