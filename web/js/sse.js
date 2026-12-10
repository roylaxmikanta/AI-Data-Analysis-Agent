// POST + ReadableStream SSE parser (EventSource can't POST).
function parse(buf, onEvent) {
  let idx;
  while ((idx = buf.indexOf('\n\n')) >= 0) {
    const chunk = buf.slice(0, idx);
    buf = buf.slice(idx + 2);
    let ev = 'message', data = '';
    chunk.split('\n').forEach((l) => {
      if (l.startsWith('event:')) ev = l.slice(6).trim();
      else if (l.startsWith('data:')) data += l.slice(5).trim();
    });
    if (data) { try { onEvent(ev, JSON.parse(data)); } catch (e) { onEvent(ev, data); } }
  }
  return buf;
}

export async function postSSE(url, body, onEvent) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok || !r.body) throw new Error('SSE failed: ' + r.status);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf = parse(buf + dec.decode(value, { stream: true }), onEvent);
  }
}

export async function postSSEForm(url, formData, onEvent) {
  const r = await fetch(url, { method: 'POST', body: formData });
  if (!r.ok || !r.body) throw new Error('SSE failed: ' + r.status);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf = parse(buf + dec.decode(value, { stream: true }), onEvent);
  }
}