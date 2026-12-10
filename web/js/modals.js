// Modal dialogs: rename + confirm.
import { esc } from './markdown.js';

function shell(inner) {
  const root = document.getElementById('modals');
  root.innerHTML = `<div class="modal-bg"><div class="modal">${inner}</div></div>`;
  return root;
}

export function renameModal(current, onSave) {
  const root = shell(
    `<h3>Rename chat</h3>
     <input id="m-rename" value="${esc(current)}" />
     <div class="modal-actions">
       <button class="btn-ghost" id="m-cancel">Cancel</button>
       <button class="btn-primary" id="m-save" style="width:auto;padding:0 16px">Save</button>
     </div>`
  );
  const close = () => { root.innerHTML = ''; };
  root.querySelector('#m-cancel').onclick = close;
  root.querySelector('#m-save').onclick = () => {
    const v = root.querySelector('#m-rename').value.trim();
    if (v) { close(); onSave(v); }
  };
  root.querySelector('#m-rename').focus();
}

export function confirmModal(title, msg, onConfirm) {
  const root = shell(
    `<h3>${esc(title)}</h3><p class="trace-muted">${esc(msg)}</p>
     <div class="modal-actions">
       <button class="btn-ghost" id="m-cancel">Cancel</button>
       <button class="btn-primary" id="m-ok" style="width:auto;padding:0 16px">Delete</button>
     </div>`
  );
  const close = () => { root.innerHTML = ''; };
  root.querySelector('#m-cancel').onclick = close;
  root.querySelector('#m-ok').onclick = () => { close(); onConfirm(); };
}