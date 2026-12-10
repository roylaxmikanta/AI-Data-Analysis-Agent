// Theme apply/persist (mirrors server prefs).
import { api } from './api.js';

export function applyTheme(t) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('theme', t); } catch (e) {}
}

export async function toggleTheme() {
  const cur = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
  const next = cur === 'dark' ? 'light' : 'dark';
  applyTheme(next);
  try { await api.putPrefs({ theme: next }); } catch (e) {}
  window.dispatchEvent(new CustomEvent('themechange', { detail: next }));
}