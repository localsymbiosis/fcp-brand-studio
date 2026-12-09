// entrance animations (obcine.css .ob-enter) run once per page load
document.documentElement.classList.add('ob-enter');
setTimeout(() => document.documentElement.classList.remove('ob-enter'), 1200);
// Shared helpers for obCINE screens.
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const api = async (url, body) => {
  const r = await fetch(url, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};
const fmtDur = s => s >= 3600 ? `${Math.floor(s/3600)}h ${Math.round(s%3600/60)}m` : s >= 60 ? `${Math.floor(s/60)}m ${String(Math.round(s%60)).padStart(2,'0')}s` : `${Math.round(s)}s`;
function toast(msg, ms = 2800) { let e = $('#toast'); if (!e) { e = document.createElement('div'); e.id = 'toast'; e.className = 'toast'; document.body.appendChild(e); }
  e.textContent = msg; e.style.display = 'block'; clearTimeout(e._t); e._t = setTimeout(() => e.style.display = 'none', ms); }

// Header: logo + optional Project / Edit / Export stepper.
function topbar({step = 0, slug = null, right = ''} = {}) {
  const base = slug ? '/p/' + encodeURIComponent(slug) + '/' : null;
  const s = (n, label, href) => {
    const cls = n === step ? 'on' : n < step ? 'done' : '';
    const inner = `<span class="n">${n}</span>${label}`;
    return href && n !== step ? `<a class="${cls}" href="${href}">${inner}</a>` : `<span class="step ${cls}">${inner}</span>`;
  };
  const steps = step ? `<div class="steps">${s(1, 'Project', '/')}<i class="rule"></i>${s(2, 'Edit', base)}<i class="rule"></i>${s(3, 'Export', base && base + 'export')}</div>` : '';
  return `<header class="topbar"><a class="brand" href="/" title="All projects"><img class="mark" src="/player/assets/obcine-mark-light.png" alt="">
    <img class="word" src="/player/assets/obcine-word-light.png" alt="obCINE"></a><span class="spacer"></span>${steps}<span class="spacer"></span>${right}</header>`;
}

// Load a brand kit's font files so previews use the real typeface.
function kitFontCSS(kit) {
  if (!kit) return '';
  return ['heading', 'body'].map(k => kit.fonts?.[k]?.file
    ? `@font-face { font-family: "kit-${k}"; src: url("/kits/${encodeURIComponent(kit.id)}/${encodeURIComponent(kit.fonts[k].file)}"); }` : '').join('\n');
}
function kitFont(kit, role) {
  const f = kit?.fonts?.[role] || kit?.fonts?.body;
  if (!f) return '-apple-system, "Helvetica Neue", sans-serif';
  return `${f.file ? `"kit-${kit.fonts[role] ? role : 'body'}", ` : ''}"${f.family}", -apple-system, sans-serif`;
}
function applyKitFonts(kit) {
  let st = $('#kit-fonts'); if (!st) { st = document.createElement('style'); st.id = 'kit-fonts'; document.head.appendChild(st); }
  st.textContent = kitFontCSS(kit);
}
