// Markdown render + sanitise.
export function md(text) {
  const raw = window.marked ? marked.parse(text || '') : (text || '');
  return window.DOMPurify ? DOMPurify.sanitize(raw) : raw;
}

// Escape plain text (for user bubbles / attributes).
export function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));
}