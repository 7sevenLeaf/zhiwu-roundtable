import { t } from './store.js';

const storageKey = 'roundtable:layout:v1';

function readPreferences() {
  try { return JSON.parse(localStorage.getItem(storageKey)) ?? {}; }
  catch { return {}; }
}

export function installLayout({ app, panes, console, divider, button, captureReading, restoreReading, onResize, icon }) {
  const saved = readPreferences();
  const preferences = {
    portrait: typeof saved.portrait === 'number' ? saved.portrait : 0.35,
  };
  let full = false;
  let keyboard = null;
  let drag;
  let transitionAnchor;
  let transitionTimer;
  const collapsed = () => full || Boolean(keyboard);

  const store = () => {
    try { localStorage.setItem(storageKey, JSON.stringify(preferences)); }
    catch { /* Layout still works when storage is blocked. */ }
  };

  function limits() {
    const dividerSize = Number.parseFloat(getComputedStyle(panes).getPropertyValue('--divider-size'));
    const total = Math.max(1, panes.clientHeight - dividerSize);
    const consoleMin = Math.min(195, total * 0.43);
    const chatMin = Math.min(170, total * 0.46);
    return { total, min: consoleMin / total, max: 1 - chatMin / total };
  }

  function resize(nextRatio = preferences.portrait, remember = false, preservePosition = true) {
    if (collapsed() || !panes.clientWidth) return;
    const { total, min, max } = limits();
    const ratio = Math.max(min, Math.min(max, nextRatio));
    const size = `${Math.round(total * ratio)}px`;
    const previous = panes.style.getPropertyValue('--console-size');
    const anchor = preservePosition && previous && previous !== size ? captureReading() : null;
    panes.style.setProperty('--console-size', size);
    if (anchor) restoreReading(anchor);
    divider.setAttribute('aria-valuemin', Math.round(min * 100));
    divider.setAttribute('aria-valuemax', Math.round(max * 100));
    divider.setAttribute('aria-valuenow', Math.round(ratio * 100));
    divider.setAttribute('aria-valuetext', t(`发言泳道占 ${Math.round(ratio * 100)}%`, `Swimlanes use ${Math.round(ratio * 100)}%`));
    if (remember) preferences.portrait = ratio;
    onResize();
  }

  function render() {
    const anchor = captureReading();
    renderExpansion();
    const label = full ? t('恢复双区布局', 'Restore split view') : t('展开会谈记录', 'Expand conversation');
    button.setAttribute('aria-pressed', String(full));
    button.setAttribute('aria-label', label);
    button.title = label;
    button.innerHTML = icon(full ? 'shrink' : 'expand');
    resize(preferences.portrait, false, false);
    if (anchor) restoreReading(anchor);
    return anchor;
  }

  function renderExpansion() {
    const hidden = collapsed();
    app.classList.toggle('conversation-only', hidden);
    console.inert = hidden;
    divider.inert = hidden;
    button.hidden = Boolean(keyboard);
  }

  function setKeyboard(bounds) {
    if (bounds?.height === keyboard?.height && bounds?.top === keyboard?.top) return;
    const anchor = captureReading();
    const changed = Boolean(bounds) !== Boolean(keyboard);
    keyboard = bounds;
    if (changed) {
      clearTimeout(transitionTimer);
      transitionAnchor = null;
      app.classList.remove('changing-layout');
      app.classList.toggle('keyboard-open', Boolean(keyboard));
      renderExpansion();
    }
    if (keyboard) {
      app.style.setProperty('--visual-height', `${keyboard.height}px`);
      app.style.setProperty('--visual-top', `${keyboard.top}px`);
    } else {
      app.style.removeProperty('--visual-height');
      app.style.removeProperty('--visual-top');
      resize(preferences.portrait, false, false);
    }
    if (anchor) restoreReading(anchor);
    onResize();
  }

  function finishTransition() {
    clearTimeout(transitionTimer);
    if (transitionAnchor) restoreReading(transitionAnchor);
    transitionAnchor = null;
    app.classList.remove('changing-layout');
    onResize();
  }

  function setFull(enabled, animate = true) {
    if (enabled === full) return;
    clearTimeout(transitionTimer);
    app.classList.toggle('changing-layout', animate);
    full = enabled;
    transitionAnchor = render();
    if (animate) transitionTimer = setTimeout(finishTransition, 235);
    else finishTransition();
  }

  new ResizeObserver(() => resize()).observe(panes);
  panes.addEventListener('transitionend', event => {
    if (event.target === panes && app.classList.contains('changing-layout')) finishTransition();
  });
  button.addEventListener('click', () => setFull(!full));

  divider.addEventListener('pointerdown', event => {
    if (event.button !== 0 || drag) return;
    drag = { pointerId: event.pointerId, offset: event.clientY - divider.getBoundingClientRect().top };
    divider.setPointerCapture(event.pointerId);
    app.classList.add('resizing');
  });
  divider.addEventListener('pointermove', event => {
    if (drag?.pointerId !== event.pointerId) return;
    const position = event.clientY - panes.getBoundingClientRect().top;
    resize((position - drag.offset) / limits().total, true);
  });
  function finishDrag(event) {
    if (drag?.pointerId !== event.pointerId) return;
    drag = null;
    app.classList.remove('resizing');
    store();
  }
  divider.addEventListener('lostpointercapture', finishDrag);
  divider.addEventListener('pointerup', finishDrag);
  divider.addEventListener('pointercancel', finishDrag);
  divider.addEventListener('keydown', event => {
    if (!['ArrowUp', 'ArrowDown', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const current = Number(divider.getAttribute('aria-valuenow')) / 100;
    const next = { ArrowUp: current - 0.025, ArrowDown: current + 0.025, Home: 0, End: 1 };
    resize(next[event.key], true);
    store();
  });

  return { render, setFull, setKeyboard, get full() { return full; }, get collapsed() { return collapsed(); } };
}

export function watchKeyboard(input, onChange) {
  const viewport = window.visualViewport;
  if (!viewport) return;
  let open = false;
  let frame;
  let closeTimer;

  function update() {
    frame = null;
    // The body stays at 100dvh when the keyboard shrinks only the visual viewport.
    const unobscuredHeight = document.body.clientHeight;
    const fractionHidden = (unobscuredHeight - viewport.height) / unobscuredHeight;
    const editing = document.activeElement === input;
    const unzoomed = Math.abs(viewport.scale - 1) < 0.02;
    // Hysteresis keeps small viewport changes during browser chrome or IME animations from toggling the layout.
    const obscured = unzoomed && (editing || open) && fractionHidden > (open ? 0.06 : 0.12);
    if (obscured) {
      clearTimeout(closeTimer);
      closeTimer = null;
      open = true;
      onChange({ height: viewport.height, top: viewport.offsetTop });
    } else if (open && closeTimer == null) {
      // Rotation can briefly report the full viewport before updated keyboard bounds arrive.
      closeTimer = setTimeout(() => {
        closeTimer = null;
        open = false;
        onChange(null);
      }, 64);
    }
  }

  function schedule() {
    if (frame == null) frame = requestAnimationFrame(update);
  }

  viewport.addEventListener('resize', schedule);
  viewport.addEventListener('scroll', schedule);
  window.addEventListener('resize', schedule);
  input.addEventListener('focus', schedule);
  input.addEventListener('blur', schedule);
}

