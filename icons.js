const drawings = {
  back: '<path d="M15 5l-7 7 7 7"/>',
  menu: '<path d="M4 7h16M4 12h16M4 17h10"/>',
  home: '<path d="m3 11 9-8 9 8M5 10v10h14V10m-9 10v-6h4v6"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  gallery: '<rect x="3" y="3" width="7" height="7" rx="1.2"/><rect x="14" y="3" width="7" height="7" rx="1.2"/><rect x="3" y="14" width="7" height="7" rx="1.2"/><rect x="14" y="14" width="7" height="7" rx="1.2"/>',
  settings: '<path d="M4 6h16M4 12h16M4 18h16"/><circle fill="var(--background)" cx="8" cy="6" r="2"/><circle fill="var(--background)" cx="15" cy="12" r="2"/><circle fill="var(--background)" cx="10" cy="18" r="2"/>',
  search: '<circle cx="10.5" cy="10.5" r="6"/><path d="m15 15 5 5"/>',
  pin: '<path d="m15 3 6 6-3 1-3 4-1 4-8-8 4-1 4-3 1-3ZM9 15l-5 5"/>',
  chevron: '<path d="m9 6 6 6-6 6"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>',
  grip: '<path stroke-width="2.5" d="M9 6h.01m6 0h.01M9 12h.01m6 0h.01M9 18h.01m6 0h.01"/>',
  edit: '<path d="m13 6 5 5M4 20l5-1L21 7l-5-5L4 14l-1 6h1Z"/>',
  trash: '<path d="M4 6h16m-10 0V3h4v3m4 0-1 14H7L6 6m4 4v6m4-6v6"/>',
  roundtable: '<circle cx="12" cy="12" r="5"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2m0-14-2 2M7 17l-2 2"/>',
  more: '<circle cx="5" cy="12" r="1" fill="currentColor"/><circle cx="12" cy="12" r="1" fill="currentColor"/><circle cx="19" cy="12" r="1" fill="currentColor"/>',
  pause: '<path stroke-width="2.8" d="M9 5.5v13m6-13v13"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2"/>',
  loader: '<path d="M21 12a9 9 0 1 1-9-9"/>',
  'file-clock': '<path d="M12 21H5V3h9l4 4v4m-4-8v5h5"/><circle cx="17" cy="17" r="5"/><path d="M17 14.5V17l1.5 1"/>',
  'alert-circle': '<circle cx="12" cy="12" r="9"/><path d="M12 7v6m0 4h.01"/>',
  'check-circle': '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
  file: '<path d="M19 21H5V3h9l5 5v13ZM14 3v6h5M8 13h8m-8 4h6"/>',
  bookmark: '<path d="M6 4h12v17l-6-4-6 4z"/>',
  play: '<path fill="currentColor" stroke-width="1.2" d="m8 5 11 7-11 7z"/>',
  step: '<path fill="currentColor" stroke-width="1.15" d="m5 6 10 6-10 6z"/><path d="M18 6v12"/>',
  lanes: '<path d="M4 5h16M4 12h16M4 19h16"/><path stroke-width="3" d="M8 5h3m3 7h3m-8 7h3"/>',
  filter: '<path d="M4 5h16l-6 7v5l-4 2v-7z"/>',
  erase: '<path d="M20 19H9l-5-5a2 2 0 0 1 0-3l6-6a2 2 0 0 1 3 0l5 5a2 2 0 0 1 0 3l-6 6m-5-9 7 7"/>',
  student: '<path d="m2 9 10-5 10 5-10 5L2 9Zm5 2.5V17c3 2.5 7 2.5 10 0v-5.5M22 9v7"/>',
  teacher: '<rect x="3" y="4" width="18" height="12" rx="1.5"/><path d="M12 16v4m-4 0h8M7 12l3-3 3 2 3-3"/>',
  conversation: '<path d="M20 14a3 3 0 0 1-3 3h-6l-5 4v-4a3 3 0 0 1-3-3V7a3 3 0 0 1 3-3h11a3 3 0 0 1 3 3z"/><path d="M7 9h9m-9 4h6"/>',
  expand: '<path d="M14 4h6v6m0-6-6 6M10 20H4v-6m0 6 6-6"/>',
  shrink: '<path d="M20 4l-6 6m0-6v6h6M4 20l6-6m-6 0h6v6"/>',
  scheduler: '<circle cx="12" cy="5" r="2.4"/><circle cx="5" cy="18" r="2.4"/><circle cx="19" cy="18" r="2.4"/><path d="M11 7 6 16m7-9 5 9m-10.5 2h9"/>',
  down: '<path d="M12 4v15m-5-5 5 5 5-5"/>',
  up: '<path d="M12 20V5m-5 5 5-5 5 5"/>',
  right: '<path d="M4 12h15m-5-5 5 5-5 5"/>',
  left: '<path d="M20 12H5m5-5-5 5 5 5"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  check: '<path d="m5 12 4.5 4.5L19 7"/>',
  target: '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3"/>',
  send: '<path d="m3 11 17-7-7 17-2.5-7.5L3 11zm7.5 2.5L20 4"/>',
  hand: '<path d="M7 12V7a1.5 1.5 0 0 1 3 0v4-6a1.5 1.5 0 0 1 3 0v6-5a1.5 1.5 0 0 1 3 0v6-3a1.5 1.5 0 0 1 3 0v5a7 7 0 0 1-7 7h-.5a6 6 0 0 1-5-2.7l-2.2-3.2a1.6 1.6 0 0 1 2.4-2.1l2 1.9"/>',
};

export function icon(name) {
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${drawings[name]}</svg>`;
}

export function fillIcons(container) {
  container.querySelectorAll('[data-icon]').forEach(element => { element.innerHTML = icon(element.dataset.icon); });
}

