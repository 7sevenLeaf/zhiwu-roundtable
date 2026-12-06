import { agentById } from './data.js';
import { fillIcons, icon } from './icons.js';
import { installLayout, watchKeyboard } from './layout.js';
import { reportActionLabel, reportState, statusPresentation } from './reports.js';
import { sessionRuntime } from './session-runtime.js';
import { installShell } from './shell.js';
import { participantCount, saveDemo, t } from './store.js';
import { watchTimelineGestures } from './timeline-gestures.js';
import { avatar, ChatView, color, element, role, TimelineView } from './views.js';

const app = element('app');
const filters = new Set();
const chat = new ChatView(agentId => openProfile(agentById[agentId], { inSession: true, allowControl: true }));
const timeline = new TimelineView({ profile: openAgent, filter: toggleFilter, message: openMessage });
const runtime = sessionRuntime((changedRecord, change) => {
  if (changedRecord === record) onSessionChange(change);
  if (change.type !== 'update' || change.message.status === 'complete') shell?.updateSessionStatus(changedRecord);
});
let shell;
let session;
let record;
let roster = [];
let bookmark;
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const smooth = () => motion.matches ? 'instant' : 'smooth';
let consoleFollow = true;
let consoleUpdatePending = false;
let consoleBehindSidebar = false;
let chatBehindSidebar = false;
let filterDraft = null;
let chatFollow = true;
let selecting = false;
let candidate = null;
let resizeFrame;
let visibleCount = 0;
let chatIntentUntil = 0;
let lastChatTop = 0;

const progress = element('progress');
const more = element('more');
const popover = element('popover');
const schedulerState = element('scheduler-state');
const schedulerControls = element('scheduler-controls');
const consoleLive = element('console-live');
const chatLive = element('chat-live');
const bookmarkButton = element('reading-bookmark');
const reportButton = element('session-report');
const filterToggle = element('filter-toggle');
const filterTools = element('filter-tools');
const filterTotal = element('filter-total');
const filterDraftCount = element('filter-draft-count');
const filterClear = element('filter-clear');
const dialog = element('sheet-dialog');
const sheet = element('sheet');
const sheetContent = element('sheet-content');
const sheetActions = element('sheet-actions');
const draft = element('draft');
let activeSheet = null;
let sheetOpener;
let sheetAnimation;

fillIcons(document);

const copyFields = [['en', null], ['enLabel', 'aria-label'], ['enPlaceholder', 'placeholder']];
const staticCopy = copyFields.flatMap(([key, attribute]) => {
  const selector = key.replace(/[A-Z]/g, letter => `-${letter.toLowerCase()}`);
  return [...document.querySelectorAll(`[data-${selector}]`)].map(node => ({
    node, attribute, zh: attribute ? node.getAttribute(attribute) : node.textContent, en: node.dataset[key],
  }));
});
function localizeStaticCopy() {
  for (const { node, attribute, zh, en } of staticCopy) {
    if (attribute) node.setAttribute(attribute, t(zh, en));
    else node.textContent = t(zh, en);
  }
}

const sidebarOpen = () => element('workspace').classList.contains('sidebar-open');
const chatShouldFollow = () => chatFollow && activeSheet?.type !== 'preview' && !sidebarOpen();

const layout = installLayout({
  app, panes: element('panes'), console: element('console'), divider: element('divider'), button: element('layout'), icon,
  captureReading: () => {
    chatIntentUntil = 0;
    return !session || app.hidden || chatShouldFollow() ? null : chat.anchor();
  },
  restoreReading: anchor => chat.restore(anchor),
  onResize: refreshViewport,
});

function refreshViewport() {
  cancelAnimationFrame(resizeFrame);
  resizeFrame = requestAnimationFrame(() => {
    if (!session || app.hidden || sidebarOpen()) return;
    followIfEnabled(session.active?.agentId, 'instant');
    if (chatShouldFollow()) chat.latest();
    updateConsoleLive();
  });
}

function isVisible(message) {
  return !filters.size || filters.has(message.agentId);
}

function readable(message) {
  return message.status !== 'thinking' && isVisible(message);
}

function updateChatMeta() {
  const count = element('chat-count');
  count.textContent = t(`${visibleCount} 条发言`, `${visibleCount} turns`);
  count.toggleAttribute('data-filtered', filters.size > 0);
  count.title = roster.filter(agent => filters.has(agent.id)).map(agent => agent.name).join(' · ');
  element('empty').hidden = visibleCount !== 0;
  element('empty').textContent = filters.size
    ? t('所选参与者还没有发言。', 'The selected agents have yet to speak.')
    : session.stage === 'ended' ? t('会谈结束前没有发言。', 'The session ended before anyone spoke.')
      : t('会谈正在开始，发言将在这里显示。', 'Messages will appear as the discussion begins.');
}

function rebuildChat() {
  const anchor = chatShouldFollow() ? null : chat.anchor();
  const messages = session.messages.filter(readable);
  chat.reset(messages, session.messages);
  chat.markNewMessages(bookmark?.used ? bookmark.id : null);
  visibleCount = messages.length;
  updateChatMeta();
  if (chatShouldFollow()) chat.latest();
  else chat.restore(anchor);
}

function renderFilterTools() {
  const editing = filterDraft !== null;
  filterToggle.hidden = editing;
  filterToggle.disabled = selecting;
  filterToggle.setAttribute('aria-expanded', String(editing));
  filterToggle.setAttribute('aria-label', filters.size
    ? t(`筛选，已选 ${filters.size} 位`, `Filter, ${filters.size} selected`) : t('筛选', 'Filter'));
  filterToggle.toggleAttribute('data-active', filters.size > 0);
  filterTotal.hidden = !filters.size;
  filterTotal.textContent = filters.size;
  filterTools.hidden = !editing;
  if (editing) {
    const count = String(filterDraft.size);
    if (filterDraftCount.textContent !== count) filterDraftCount.textContent = count;
    filterClear.disabled = !filterDraft.size;
  }
}

function toggleFilter(agentId) {
  if (!filterDraft) return;
  if (filterDraft.has(agentId)) filterDraft.delete(agentId);
  else filterDraft.add(agentId);
  renderState();
}

function finishFilter(apply) {
  if (!filterDraft) return;
  const changed = apply && (filters.size !== filterDraft.size || [...filters].some(id => !filterDraft.has(id)));
  if (changed) {
    filters.clear();
    for (const id of filterDraft) filters.add(id);
    rebuildChat();
  }
  filterDraft = null;
  renderState();
  filterToggle.focus({ preventScroll: true });
}

function clearFilters() {
  if (!filters.size) return;
  filters.clear();
  rebuildChat();
  renderState();
}

filterToggle.addEventListener('click', () => {
  if (selecting) return;
  filterDraft = new Set(filters);
  renderState();
  element('filter-done').focus({ preventScroll: true });
});
filterClear.addEventListener('click', () => {
  filterDraft.clear();
  renderState();
  element('filter-done').focus({ preventScroll: true });
});
element('filter-done').addEventListener('click', () => finishFilter(true));
element('filter-cancel').addEventListener('click', () => finishFilter(false));

function updateConsoleLive() {
  consoleLive.hidden = consoleFollow || !session;
  if (consoleLive.hidden) return;
  const agent = agentById[session.active?.agentId];
  const direction = timeline.activeDirection(session.active);
  const label = direction && agent
    ? `${agent.name} ${session.stage === 'thinking' ? t('思考中', 'is thinking') : t('发言中', 'is speaking')}`
    : '';
  const markup = `${icon(direction || 'right')}${label ? `<span class="offscreen-agent">${label}</span><span class="live-separator"></span>` : ''}<span>${t('回到实时', 'Back to live')}</span>`;
  if (consoleLive.dataset.markup !== markup) {
    consoleLive.dataset.markup = markup;
    consoleLive.innerHTML = markup;
  }
}

function pauseConsole() {
  if (!consoleFollow) return;
  consoleFollow = false;
  timeline.scroll.scrollTo({ left: timeline.scroll.scrollLeft, top: timeline.scroll.scrollTop, behavior: 'instant' });
  updateConsoleLive();
}

function followIfEnabled(agentId, behavior) {
  if (!consoleFollow || layout.collapsed) return;
  if (sidebarOpen()) {
    consoleBehindSidebar = true;
    return;
  }
  if (consoleInteracting()) {
    consoleUpdatePending = true;
    return;
  }
  timeline.follow(agentId, behavior);
}

function followConsole() {
  consoleFollow = true;
  timeline.follow(session.active?.agentId ?? session.messages.at(-1)?.agentId, smooth());
  updateConsoleLive();
}

function setChatFollow(enabled) {
  chatFollow = enabled;
  chatLive.hidden = enabled;
  element('chat-status').classList.toggle('browsing', !enabled);
  element('chat-status-text').textContent = enabled ? t('实时跟随', 'Following live') : t('浏览历史', 'Browsing history');
}

function noteChatIntent() { chatIntentUntil = Date.now() + 1200; }

timeline.scroll.addEventListener('scroll', updateConsoleLive, { passive: true });
const consoleInteracting = watchTimelineGestures(timeline.scroll, {
  onBrowse: pauseConsole,
  onRelease() {
    if (!consoleUpdatePending || consoleInteracting()) return;
    consoleUpdatePending = false;
    requestAnimationFrame(() => {
      if (session) followIfEnabled(session.active?.agentId ?? session.messages.at(-1)?.agentId, smooth());
    });
  },
});

chat.scroll.addEventListener('wheel', event => {
  if (event.deltaY >= 0 || chat.scroll.scrollTop <= 0) return;
  noteChatIntent();
  setChatFollow(false);
}, { passive: true });
chat.scroll.addEventListener('touchmove', noteChatIntent, { passive: true });
chat.scroll.addEventListener('pointerdown', event => {
  if (event.target === chat.scroll) noteChatIntent();
});
chat.scroll.addEventListener('keydown', event => {
  if (['ArrowUp', 'PageUp', 'Home'].includes(event.key) && chat.scroll.scrollTop > 0) setChatFollow(false);
});
chat.scroll.addEventListener('scroll', () => {
  const top = chat.scroll.scrollTop;
  if (chatFollow && Date.now() < chatIntentUntil && top < lastChatTop - 1) setChatFollow(false);
  lastChatTop = top;
}, { passive: true });

consoleLive.addEventListener('click', followConsole);
chatLive.addEventListener('click', () => {
  chatIntentUntil = 0;
  setChatFollow(true);
  chat.latest(smooth());
});

function updateScheduler() {
  const agent = agentById[session.active?.agentId];
  const waiting = !session.auto && !session.locked && session.stage !== 'paused' && Boolean(session.active);
  const labels = {
    selecting: t('正在选择发言者', 'Selecting speaker'),
    thinking: t(`${agent?.name ?? ''} 正在思考`, `${agent?.name ?? ''} is thinking`),
    speaking: t(`${agent?.name} 正在发言`, `${agent?.name} is speaking`),
    completed: t('发言完成', 'Turn completed'),
    paused: t('会谈已暂停', 'Session paused'),
    ended: t('会谈已结束', 'Session ended'),
  };
  const label = selecting
    ? candidate ? t(`下一位：${agentById[candidate].name}`, `Next: ${agentById[candidate].name}`) : t('请点击一位参与者的头像', 'Tap a participant’s avatar')
    : `${labels[session.stage]}${session.ending ? t(' · 本轮结束会谈', ' · Ending after this turn')
      : waiting ? t(' · 本轮后暂停', ' · Pausing after this turn') : ''}`;
  if (schedulerState.textContent !== label) schedulerState.textContent = label;
  const scheduler = element('scheduler');
  scheduler.dataset.stage = session.stage;
  if (agent) color(scheduler, agent);
  else scheduler.style.removeProperty('--agent-color');
  const controlKey = session.stage === 'ended' ? 'ended' : selecting ? (candidate ? 'candidate' : 'choosing')
    : session.stage === 'paused' ? 'manual' : 'active';
  if (schedulerControls.dataset.controls !== controlKey) {
    schedulerControls.dataset.controls = controlKey;
    schedulerControls.innerHTML = {
      candidate: manualConfirmation(false),
      choosing: manualConfirmation(true),
      manual: `<button type="button" data-action="resume" aria-label="${t('继续自动推进', 'Resume auto progress')}">${icon('play')}<span>${t('继续', 'Resume')}</span></button>
        <button type="button" data-action="step" aria-label="${t('单步推进', 'Advance one turn')}">${icon('step')}<span>${t('单步', 'Step')}</span></button>
        <button type="button" data-action="select" aria-label="${t('指定发言者', 'Select speaker')}">${icon('target')}<span>${t('指定', 'Select')}</span></button>`,
      active: '<span class="scheduler-light" aria-hidden="true"><i></i><i></i><i></i></span>',
      ended: '',
    }[controlKey];
  }
  const selectSpeaker = schedulerControls.querySelector('[data-action="select"]');
  if (selectSpeaker) selectSpeaker.disabled = filterDraft !== null;
  progress.hidden = session.stage === 'ended';
  progress.disabled = session.ending;
  more.hidden = session.locked;
  if (session.locked) closePopover();
  if (progress.dataset.auto !== String(session.auto)) {
    progress.dataset.auto = session.auto;
    const action = session.auto ? t('暂停自动推进', 'Pause auto progress') : t('恢复自动推进', 'Resume auto progress');
    progress.setAttribute('aria-label', action);
    progress.setAttribute('aria-pressed', String(session.auto));
    progress.title = action;
    progress.innerHTML = `${icon(session.auto ? 'pause' : 'play')}<span>${session.auto ? t('自动推进', 'Auto progress') : t('继续推进', 'Resume')}</span>`;
  }
}

function manualConfirmation(disabled) {
  return `<button type="button" data-action="cancel">${t('取消', 'Cancel')}</button>
    <button type="button" class="confirm" data-action="confirm" ${disabled ? 'disabled' : ''}>${t('确认', 'Confirm')}</button>`;
}

function resetSelection() {
  selecting = false;
  candidate = null;
}

progress.addEventListener('click', () => {
  resetSelection();
  session.setAuto(!session.auto);
});
schedulerControls.addEventListener('click', event => {
  const action = event.target.closest('[data-action]')?.dataset.action;
  if (action === 'select' && !filterDraft) {
    selecting = true;
    candidate = null;
    renderState();
  }
  if (action === 'cancel') { resetSelection(); renderState(); }
  if (action === 'resume' || action === 'step') {
    resetSelection();
    if (action === 'resume') session.setAuto(true);
    else session.step();
  }
  if (action === 'confirm' && candidate) {
    const agentId = candidate;
    resetSelection();
    session.step(agentId);
  }
});

function updateComposer() {
  const composer = element('composer');
  const status = element('chat-status');
  const controlled = session.locked ? null : session.controlled;
  composer.hidden = !controlled;
  status.hidden = Boolean(controlled || record.endedAt);
  composer.querySelector('[type=submit]').disabled = !session.canSend || !draft.value.trim();
  if (composer.dataset.controlled === (controlled ?? '')) return;
  composer.dataset.controlled = controlled ?? '';
  draft.value = '';
  composer.querySelector('[type=submit]').disabled = true;
  if (controlled) {
    const agent = agentById[controlled];
    color(composer, agent);
    element('composer-identity').innerHTML = `<span class="filter-dot"></span> ${t(`以 <strong>${agent.name}</strong> 的身份发言`, `Speaking as <strong>${agent.name}</strong>`)}`;
  }
  if (chatShouldFollow()) requestAnimationFrame(() => { if (chatShouldFollow()) chat.latest(); });
}

watchKeyboard(draft, layout.setKeyboard);

element('composer').querySelector('[type=submit]').addEventListener('pointerdown', event => {
  if (document.activeElement === draft) event.preventDefault();
});

draft.addEventListener('input', () => {
  element('composer').querySelector('[type=submit]').disabled = !session.canSend || !draft.value.trim();
});
draft.addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    element('composer').requestSubmit();
  }
});
element('composer').addEventListener('submit', event => {
  event.preventDefault();
  if (!session.send(draft.value)) return;
  draft.value = '';
  event.currentTarget.querySelector('[type=submit]').disabled = true;
});
element('release').addEventListener('click', () => session.releaseControl());

function renderState() {
  updateScheduler();
  updateComposer();
  renderFilterTools();
  timeline.renderState(session, filters, filterDraft, selecting, candidate);
  updateConsoleLive();
  const state = reportState(record);
  reportButton.hidden = !record.endedAt;
  if (record.endedAt && reportButton.dataset.state !== state) {
    const [, glyph] = statusPresentation(record);
    reportButton.dataset.state = state;
    reportButton.setAttribute('aria-disabled', String(!['completed', 'failed'].includes(state)));
    reportButton.innerHTML = `${icon(glyph)}<span>${reportActionLabel(record)}</span>`;
  }
}

function onSessionChange({ type, message }) {
  if (type === 'ended') {
    resetSelection();
    updateChatMeta();
  }
  if (type === 'reset') {
    timeline.reset(session.messages);
    rebuildChat();
    followIfEnabled(undefined, 'instant');
  }

  if (message) {
    if (type === 'add') {
      timeline.add(message);
      followIfEnabled(session.active?.agentId ?? message.agentId, smooth());
    } else {
      timeline.update(message);
    }

    if (readable(message)) {
      const exists = chat.has(message.id);
      const beforeLaterTurn = message.turn < session.messages.at(-1).turn;
      const anchor = beforeLaterTurn && !chatShouldFollow() ? chat.anchor() : null;
      chat.update(message, session.messages[message.turn - 2]);
      if (!exists) {
        visibleCount += 1;
        updateChatMeta();
      }
      if (chatShouldFollow()) chat.latest();
      else {
        if (chatFollow && sidebarOpen()) chatBehindSidebar = true;
        if (anchor) chat.restore(anchor);
      }
    }

    if (activeSheet?.message === message) {
      sheetContent.querySelector('.preview-text').textContent = message.text;
    }
  }

  renderState();
}

function openAgent(agentId) {
  if (selecting) {
    if (agentId !== session.controlled) candidate = agentId;
    renderState();
  } else {
    openProfile(agentById[agentId], { inSession: true, allowControl: true });
  }
}

function openMessage(message, preview) {
  if (preview || !isVisible(message)) openPreview(message);
  else locate(message);
}

function locate(message) {
  if (!isVisible(message)) {
    setChatFollow(false);
    clearFilters();
  }
  chatIntentUntil = 0;
  setChatFollow(false);
  chat.locate(message.id, smooth(), bookmark ? 52 : 12);
}

function showSheet(type, { agent, message, title, kicker, markup, setup, action, onAction, back }) {
  closePopover();
  const opening = !dialog.open;
  const returning = dialog.classList.contains('closing');
  const start = returning ? getComputedStyle(sheet).transform : null;
  if (returning) sheetAnimation?.cancel();
  sheet.style.removeProperty('--drag-offset');
  dialog.classList.remove('closing');
  dialog.dataset.sheet = type;
  activeSheet = { type, message };
  const backButton = element('sheet-back');
  backButton.hidden = !back;
  backButton.onclick = back ?? null;
  sheetContent.replaceChildren();
  sheetActions.replaceChildren();

  const heading = document.createElement('div');
  heading.className = 'sheet-heading';
  if (agent) {
    color(sheet, agent);
    heading.append(avatar(agent, 'profile'));
  } else {
    sheet.style.removeProperty('--agent-color');
    sheet.style.removeProperty('--agent-tint-light');
    sheet.classList.remove('agent-accent');
  }
  const headingText = document.createElement('div');
  headingText.className = 'sheet-heading-text';
  headingText.innerHTML = `<div class="sheet-kicker"></div><div class="sheet-title-line"><h2 id="sheet-title"></h2>${agent ? role(agent) : ''}</div>`;
  headingText.querySelector('.sheet-kicker').textContent = kicker ?? '';
  headingText.querySelector('h2').textContent = title;
  heading.append(headingText);
  sheetContent.append(heading);
  const body = document.createElement('div');
  body.className = 'sheet-body';
  if (markup) body.innerHTML = markup;
  sheetContent.append(body);
  setup?.(body);

  sheetActions.hidden = !action;
  if (action) {
    const button = document.createElement('button');
    button.className = action.danger ? 'primary-button danger-button' : 'primary-button';
    button.type = 'button';
    button.innerHTML = `${action.icon ? icon(action.icon) : ''}<span>${action.label}</span>`;
    button.disabled = Boolean(action.disabled);
    button.addEventListener('click', onAction);
    sheetActions.append(button);
  }

  if (opening) {
    sheetOpener = document.activeElement;
    dialog.showModal();
  }
  (back ? backButton : element('sheet-close')).focus({ preventScroll: true });
  sheetContent.scrollTop = 0;
  if (opening || returning) animateSheet(start ?? sheetOutside(), 'none', 210, 'cubic-bezier(.2,.72,.3,1)');
}

function openProfile(agent, { inSession = false, allowControl = false, back } = {}) {
  allowControl = allowControl && !session.locked;
  const controlled = allowControl && session.controlled === agent.id;
  const unavailable = allowControl && Boolean(session.controlled && !controlled);
  const messages = inSession ? session.messages.filter(message => message.agentId === agent.id && message.status !== 'thinking') : [];
  function detail(label, value) { return `<div><dt>${label}</dt><dd>${value}</dd></div>`; }
  showSheet('profile', {
    agent, title: agent.name, kicker: t('人物档案', 'Agent profile'), back,
    markup: `<p class="profile-description">${agent.description}</p>
      <dl class="profile-details">${detail(t('学术背景', 'Background'), agent.background)}${detail(t('专长', 'Expertise'), agent.expertise)}</dl>
      ${inSession ? `<section class="profile-stats"><h3>${t('本场参与', 'In this session')}</h3>
        <dl class="profile-details">${detail(t('发言轮次', 'Turns'), messages.length)}
          ${detail(t('用户发言', 'Human turns'), messages.filter(message => message.source === 'human').length)}</dl>
      </section>` : ''}
      ${unavailable ? `<p class="sheet-note">${t(`当前由你控制 ${agentById[session.controlled].name}。归还后可接管这位参与者。`, `Release control of ${agentById[session.controlled].name} before taking over this agent.`)}</p>` : ''}`,
    action: allowControl ? { icon: 'hand', label: controlled ? t('归还控制权', 'Release control') : t(`接管 ${agent.name}`, `Take over ${agent.name}`), disabled: unavailable } : null,
    onAction: () => {
      if (controlled) session.releaseControl();
      else session.takeControl(agent.id);
      closeSheet();
    },
  });
}

function openSessionInfo() {
  showSheet('info', {
    title: record.title, kicker: t('会谈信息', 'Session info'),
    setup(body) {
      const count = document.createElement('p');
      count.className = 'muted';
      count.textContent = `${participantCount(roster.length)} · ${t(`上限 ${record.roundLimit} 轮`, `${record.roundLimit}-turn limit`)}`;
      const list = document.createElement('ul');
      list.className = 'info-list';
      for (const agent of roster) {
        const item = document.createElement('li');
        const button = document.createElement('button');
        button.type = 'button';
        color(button, agent);
        button.append(avatar(agent, 'chat'));
        button.insertAdjacentHTML('beforeend', `<span class="info-name">${agent.name}</span>${role(agent)}${icon('chevron')}`);
        button.addEventListener('click', () => openProfile(agent, { inSession: true, back: openSessionInfo }));
        item.append(button);
        list.append(item);
      }
      body.append(count, list);
    },
  });
}
element('session-info').addEventListener('click', openSessionInfo);

function openPreview(message, showOriginal) {
  const agent = agentById[message.agentId];
  showSheet('preview', {
    agent, message, title: agent.name, kicker: t(`发言预览 · 第 ${message.turn} 轮`, `Message preview · Turn ${message.turn}`),
    markup: '<p class="preview-text"></p>',
    action: { icon: 'target', label: showOriginal ? t('定位原始发言', 'Locate original message') : t('在会谈记录中定位', 'Show in conversation') },
    onAction: () => closeSheet(showOriginal ?? (() => locate(message))),
  });
  sheetContent.querySelector('.preview-text').textContent = message.text;
}

function closeSheet(afterClose) {
  if (!dialog.open || dialog.classList.contains('closing')) return;
  dialog.classList.add('closing');
  const animation = animateSheet(getComputedStyle(sheet).transform, sheetOutside(), 180, 'ease-in');
  animation.finished.then(() => {
    const chatTop = chat.scroll.scrollTop;
    const consoleTop = timeline.scroll.scrollTop;
    const consoleLeft = timeline.scroll.scrollLeft;
    dialog.close();
    animation.cancel();
    dialog.classList.remove('closing');
    sheet.style.removeProperty('--drag-offset');
    activeSheet = null;
    if (sheetOpener?.isConnected) sheetOpener.focus({ preventScroll: true });
    if (chat.scroll.scrollTop !== chatTop) chat.scroll.scrollTop = chatTop;
    if (timeline.scroll.scrollTop !== consoleTop || timeline.scroll.scrollLeft !== consoleLeft) {
      timeline.scroll.scrollTo({ top: consoleTop, left: consoleLeft, behavior: 'instant' });
    }
    afterClose?.();
  }, () => {});
}

let sheetDrag;
const grab = element('sheet-grab');
function sheetOutside() {
  return 'translateY(100%)';
}
function animateSheet(from, to, duration, easing) {
  sheetAnimation?.cancel();
  sheetAnimation = sheet.animate([{ transform: from }, { transform: to }], {
    duration: motion.matches ? 0 : duration, easing, fill: dialog.classList.contains('closing') ? 'forwards' : 'none',
  });
  return sheetAnimation;
}
grab.addEventListener('pointerdown', event => {
  if (event.button !== 0 || dialog.classList.contains('closing')) return;
  const offset = Math.max(0, sheet.getBoundingClientRect().top + sheet.offsetHeight - dialog.getBoundingClientRect().bottom);
  sheetAnimation?.cancel();
  sheet.style.setProperty('--drag-offset', `${offset}px`);
  sheetDrag = { id: event.pointerId, y: event.clientY, offset };
  grab.setPointerCapture(event.pointerId);
});
grab.addEventListener('pointermove', event => {
  if (sheetDrag?.id !== event.pointerId) return;
  sheet.style.setProperty('--drag-offset', `${Math.max(0, sheetDrag.offset + event.clientY - sheetDrag.y)}px`);
});
grab.addEventListener('pointerup', event => {
  if (sheetDrag?.id !== event.pointerId) return;
  if (event.clientY - sheetDrag.y > 56) closeSheet();
  else settleSheet();
  sheetDrag = null;
});
function settleSheet() {
  const start = getComputedStyle(sheet).transform;
  sheet.style.removeProperty('--drag-offset');
  animateSheet(start, 'none', 150, 'ease-out');
}
grab.addEventListener('pointercancel', event => {
  if (sheetDrag?.id !== event.pointerId) return;
  sheetDrag = null;
  if (!dialog.classList.contains('closing')) settleSheet();
});
dialog.addEventListener('cancel', event => { event.preventDefault(); closeSheet(); });
dialog.addEventListener('click', event => { if (event.target === dialog) closeSheet(); });
element('sheet-close').addEventListener('click', () => closeSheet());

function closePopover(restoreFocus = false) {
  if (popover.hidden) return;
  popover.hidden = true;
  more.setAttribute('aria-expanded', 'false');
  if (restoreFocus) more.focus({ preventScroll: true });
}

more.addEventListener('click', () => {
  if (!popover.hidden) { closePopover(); return; }
  popover.hidden = false;
  more.setAttribute('aria-expanded', 'true');
});
element('end-session').addEventListener('click', () => {
  if (session.locked) return;
  closePopover(true);
  showSheet('end', {
    title: t('结束这场会谈？', 'End this session?'),
    markup: `<p>${t('当前发言会先完成，然后停止会谈。会谈结束后将根据已发生的发言生成报告。此操作无法撤销。', 'The current turn will finish, then the session will end. A report will use the recorded discussion. Ending is permanent.')}</p>`,
    action: { label: t('确认结束', 'Confirm end'), danger: true, icon: 'stop' },
    onAction: () => { session.end(); closeSheet(); },
  });
});
document.addEventListener('click', event => {
  if (!event.target.closest('.more-anchor')) closePopover();
});
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || dialog.open || sidebarOpen()) return;
  if (!popover.hidden) closePopover(true);
  else if (filterDraft && !layout.collapsed) finishFilter(false);
});

function leaveNeedsConfirmation() {
  return record && (!record.endedAt || ['generating', 'not-started'].includes(reportState(record)));
}

function confirmLeave(proceed) {
  const running = (session.auto || session.active) && !session.locked;
  const generating = Boolean(record.endedAt);
  const name = agentById[session.controlled]?.name;
  const copy = generating
    ? t('离开后，报告会继续生成。', 'Report generation continues after you leave.')
    : session.ending
      ? t('本轮完成后，会谈将结束并生成报告。', 'The current turn will finish and report generation will begin.')
      : name
        ? running
          ? t(`继续会谈会把 ${name} 交还给 AI。选择暂停会保留你的控制权。`, `Continuing returns ${name} to AI control. Pausing preserves your control.`)
          : t(`会谈暂停后，你仍然控制 ${name}。`, `You will keep control of ${name} while the session is paused.`)
        : running
          ? t('可以让会谈继续，也可以在当前轮完成后暂停。', 'You can keep the session running or pause after the current turn.')
          : t('离开后保持暂停，可在下次回来时继续。', 'The session will stay paused and can resume when you return.');
  const leave = mode => closeSheet(() => {
    if (mode === 'continue' && !session.locked) {
      session.releaseControl();
      session.setAuto(true);
    }
    if (mode === 'pause') session.setAuto(false);
    proceed();
  });
  showSheet('leave', {
    title: t('离开当前会谈？', 'Leave this session?'),
    markup: `<p>${copy}</p>`,
    setup(body) {
      const options = document.createElement('div');
      options.className = 'leave-options';
      options.innerHTML = running
        ? `<button type="button" class="primary-button" data-leave="continue">${t('继续会谈并离开', 'Keep running and leave')}</button>
           <button type="button" class="shell-button" data-leave="pause">${t('暂停会谈并离开', 'Pause and leave')}</button>`
        : `<button type="button" class="primary-button" data-leave="leave">${t('确认离开', 'Leave session')}</button>`;
      options.insertAdjacentHTML('beforeend', `<button type="button" class="shell-button" data-leave="cancel">${t('取消', 'Cancel')}</button>`);
      options.addEventListener('click', event => {
        const mode = event.target.closest('[data-leave]')?.dataset.leave;
        if (mode === 'cancel') closeSheet();
        else if (mode) leave(mode);
      });
      body.append(options);
    },
  });
}

function leaveSession() {
  if (!record) return;
  closePopover();
  draft.blur();
  layout.setKeyboard(null);
  consoleBehindSidebar = false;
  chatBehindSidebar = false;
  record.leftAfter = session.messages.findLast(message => message.status !== 'thinking')?.id ?? null;
  runtime.room(record).view = { filters: [...filters], full: layout.full, draft: draft.value };
  record.snapshot = session.snapshot();
  saveDemo();
  bookmark = null;
  record = null;
  session = null;
}

function updateBookmark() {
  bookmarkButton.hidden = !bookmark;
  if (!bookmark) return;
  const label = bookmark.used ? t('离开后的首条消息', 'First message since you left')
    : t(`${bookmark.count} 条新消息`, `${bookmark.count} new message${bookmark.count === 1 ? '' : 's'}`);
  bookmarkButton.innerHTML = `${icon('bookmark')}<span>${label}</span>`;
}

bookmarkButton.addEventListener('click', () => {
  const message = session.messages.find(item => item.id === bookmark?.id);
  if (!message) return;
  bookmark.used = true;
  updateBookmark();
  setChatFollow(false);
  if (!isVisible(message)) clearFilters();
  chat.markNewMessages(bookmark.id);
  locate(message);
});

reportButton.addEventListener('click', () => {
  if (reportState(record) === 'completed') shell.openReport(record.id);
  else if (reportState(record) === 'failed') runtime.generate(record);
});

function locateById(id) {
  const message = session.messages.find(item => item.id === id);
  if (message) locate(message);
}

function mountSession(next) {
  element('session-title').textContent = next.title;
  const info = element('session-participants');
  const limit = document.createElement('span');
  limit.className = 'session-limit';
  limit.textContent = ` · ${t(`上限 ${next.roundLimit} 轮`, `${next.roundLimit}-turn limit`)}`;
  info.replaceChildren(participantCount(next.ids.length), limit);
  const titleTrigger = element('session-info');
  titleTrigger.setAttribute('aria-label', t(`会谈信息：${next.title}，${participantCount(next.ids.length)}`, `Session info: ${next.title}, ${participantCount(next.ids.length)}`));
  document.title = `${next.title} · Roundtable`;
  if (next === record) return;
  record = next;
  const room = runtime.room(next);
  const view = room.view;
  session = room.engine;
  roster = next.ids.map(id => agentById[id]);
  const newMessages = Object.hasOwn(next, 'leftAfter')
    ? session.messages.slice(session.messages.findIndex(message => message.id === next.leftAfter) + 1)
      .filter(message => message.status !== 'thinking') : [];
  bookmark = newMessages.length ? { id: newMessages[0].id, count: newMessages.length, used: false } : null;
  updateBookmark();
  filters.clear();
  view?.filters.forEach(id => filters.add(id));
  filterDraft = null;
  consoleUpdatePending = false;
  consoleFollow = true;
  setChatFollow(true);
  resetSelection();
  chatIntentUntil = 0;
  delete progress.dataset.auto;
  delete schedulerControls.dataset.controls;
  delete element('composer').dataset.controlled;
  delete reportButton.dataset.state;
  timeline.setRoster(roster);
  timeline.reset(session.messages);
  chat.reset([], []);
  layout.setFull(view?.full ?? false, false);
  rebuildChat();
  renderState();
  layout.render();
  if (view && session.controlled && !session.locked) {
    draft.value = view.draft;
    element('composer').querySelector('[type=submit]').disabled = !session.canSend || !draft.value.trim();
  }
  timeline.scroll.scrollTop = 0;
  followIfEnabled(session.active?.agentId ?? session.messages.at(-1)?.agentId, 'instant');
  session.start();
}

localizeStaticCopy();
shell = installShell({
  mountSession, leaveSession, leaveNeedsConfirmation, confirmLeave, showSheet, closeSheet, openProfile,
  openPreview, locateById, retryReport: runtime.generate, removeSession: runtime.remove,
  dismissPopover() {
    if (popover.hidden) return false;
    closePopover(true);
    return true;
  },
  languageChanged: localizeStaticCopy,
  onSidebarClose() {
    if (!session) return;
    if (consoleBehindSidebar) followIfEnabled(session.active?.agentId ?? session.messages.at(-1)?.agentId, smooth());
    if (chatBehindSidebar && chatShouldFollow()) chat.latest();
    consoleBehindSidebar = false;
    chatBehindSidebar = false;
  },
});
runtime.start();
window.addEventListener('pagehide', runtime.checkpoint);

