import { Chart } from './chart.js';
import { mentors, seedMap, mockFollowUp, mockForkSession, mockNewSession } from './fixtures.js';
import { appendSession, completionLocked, continueInput, createDevelopmentMap, focusNodes, nodeColor, restoreFocus, saveCompletionNote, setTaskState, states } from './model.js';
import { createMapRepository, loadLocal, saveLocal } from './storage.js';
import { completionNote, recommendationContent, setLanguage, t } from './i18n.js';

const icons = {
  brand: '<circle cx="6.5" cy="15.5" r="2"/><circle cx="17.5" cy="7" r="2"/><path d="M8.2 14.3l7.6-6M8.5 15.7h6.3l2.3-3"/>',
  compass: '<circle cx="12" cy="12" r="8"/><path d="m15 9-2 4-4 2 2-4z"/>',
  filter: '<path d="M4 7h16M7 12h10m-7 5h4"/><circle cx="8" cy="7" r="1.6" fill="currentColor"/><circle cx="15" cy="12" r="1.6" fill="currentColor"/>',
  overview: '<path d="M9 4H4v5m11-5h5v5m0 6v5h-5m-6 0H4v-5"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
  latest: '<path d="M5 12h11m-4-4 4 4-4 4m7-10v12"/>',
  target: '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2.5"/>',
  minus: '<path d="M6 12h12"/>',
  plus: '<path d="M6 12h12m-6-6v12"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  back: '<path d="M19 12H5m6-6-6 6 6 6"/>',
  arrow: '<path d="M5 12h14m-6-6 6 6-6 6"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  branch: '<circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="7" r="2"/><path d="M6 7v10m0-2a8 8 0 0 0 9.8-6.4"/>',
  lock: '<rect x="6" y="10" width="12" height="10" rx="2"/><path d="M9 10V7a3 3 0 0 1 6 0v3"/>',
  note: '<path d="M5 4h14v12l-4 4H5zM8 9h8m-8 4h5"/>',
  info: '<circle cx="12" cy="12" r="8"/><path d="M12 11v5m0-8v.1"/>',
};

const icon = name => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + icons[name] + '</svg>';
const $ = selector => document.querySelector(selector);
const text = (selector, value) => { $(selector).textContent = value; };
const escape = value => String(value ?? '').replace(/[&<>"']/g, ch => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[ch]);

const seed = seedMap();
const maps = createMapRepository(seed);
const requestedMapId = new URLSearchParams(location.search).get('map');
let map = requestedMapId ? maps.get(requestedMapId) : null;
let selected = map?.id === seed.id ? 's2-1' : null;
let comparisonSession = null;
let mapSelection = selected;
let filter = map ? restoreFocus(map, loadLocal(map.id, 'focus', null)) : null;
let filterType = filter?.type ?? 'origin';
let scope = filter?.scope ?? 'full';
let targets = new Set(filter?.targets);
let sessionTimer;
let sessionEntry = {};
let independentSession = null;
let noteEditing = false;

const motion = matchMedia('(prefers-reduced-motion: reduce)');
const detail = $('#detail');
const focusPanel = $('#focus-panel');
const focusToggle = $('#focus-toggle');
const continueDialog = $('#continue-dialog');
const resultsDialog = $('#session-results');
const overlapDialog = $('#overlap-dialog');
const chart = new Chart($('#stage'), {
  select: selectNode,
  compare: showComparison,
  chooseOverlap,
  viewChanged: view => saveLocal(map.id, 'viewport', view),
  zoomDisplay: zoom => text('#zoom-level', Math.round(zoom * 100) + '%'),
});

function announce(message) {
  text('#announcement', message);
}

const mapLink = id => '?map=' + encodeURIComponent(id);
const originLabel = origin => t(origin.label, { index: origin.index });
const mapTitle = (title, sourceTitle) => t(title, { title: sourceTitle && t(sourceTitle) });

function renderMaps() {
  text('title', t('Maps · RoundTable'));
  $('#maps-list').innerHTML = maps.list().map(({ id, title, sessionCount, sourceTitle }) => {
    const type = t(sourceTitle ? 'Forked map' : 'Independent map');
    const sessions = t(sessionCount === 1 ? '{count} session' : '{count} sessions', { count: sessionCount });
    return '<li><a href="' + mapLink(id) + '"><span><strong>' + escape(mapTitle(title, sourceTitle))
      + '</strong><small>' + type + ' · ' + sessions + '</small>'
      + (sourceTitle ? '<small>' + escape(t('Source: {title}', { title: t(sourceTitle) })) + '</small>' : '')
      + '</span>' + icon('arrow') + '</a></li>';
  }).join('');
}

function renderChart(animate = false, extra = {}) {
  chart.update({
    map, selected, session: comparisonSession, focus: focusNodes(map, filter), ...extra,
  }, animate);
}

function updateView(animate = false, extra = {}) {
  const session = map.sessions.find(item => item.id === comparisonSession);
  text('#view-title', t(session ? 'Decision Frontier' : 'Development Map'));
  text('#view-description', session
    ? 'S' + session.index + ' · ' + t(session.topic)
    : t('Select a session on the axis to compare its recommendations.'));
  $('#back').hidden = !session;
  $('#map-tools').classList.toggle('tools-hidden', Boolean(session));
  $('#map-tools').inert = Boolean(session);
  focusToggle.hidden = Boolean(session);
  $('#map-legend').hidden = Boolean(session);
  $('#frontier-legend').hidden = !session;
  renderChart(animate, extra);
  renderDetail();
}

function showComparison(sessionId) {
  if (!map.sessions.some(session => session.id === sessionId)) return;
  mapSelection = selected;
  comparisonSession = sessionId;
  if (!map.nodes.some(node => node.id === selected && node.sessionId === sessionId)) selected = null;
  noteEditing = false;
  closeFocus(false);
  updateView(true);
  $('#back').focus({ preventScroll: true });
  announce(t('Decision Frontier for {session}.', { session: sessionId.toUpperCase() }));
}

function returnToMap() {
  const sessionId = comparisonSession;
  comparisonSession = null;
  selected = mapSelection;
  noteEditing = false;
  updateView(true);
  chart.sessionButtons.get(sessionId)?.focus({ preventScroll: true });
  announce(t('Development Map.'));
}

function selectNode(nodeId) {
  selected = nodeId;
  noteEditing = false;
  renderChart();
  renderDetail();
  if (matchMedia('(max-width: 850px)').matches) {
    const detailTop = detail.getBoundingClientRect().top;
    if (detailTop > innerHeight * .56) detail.scrollIntoView({ block: 'start', behavior: motion.matches ? 'instant' : 'smooth' });
  }
}

function chooseOverlap(ids) {
  const options = ids.map(id => map.nodes.find(node => node.id === id));
  $('#overlap-options').innerHTML = options.map(node =>
    '<button class="button overlap-option" data-pick="' + node.id + '"><i class="origin-dot" style="--origin:' + nodeColor(map, node)
    + '"></i><span>' + escape(t(node.title)) + '</span><small>' + t(node.state) + '</small></button>'
  ).join('');
  overlapDialog.showModal();
}

function renderDetail() {
  const node = map.nodes.find(item => item.id === selected);
  if (!node) {
    detail.innerHTML = '<div class="detail-empty"><div class="empty-icon">' + icon('target')
      + '</div><h2>' + t('Recommendation details') + '</h2><p>'
      + t('Select a node to view its mentor, scores, and task state.') + '</p></div>';
    return;
  }

  const source = node.role === 'source';
  const label = source ? t('Source') : originLabel(map.origins[node.originId]);
  const index = source ? 0 : map.sessions.find(item => item.id === node.sessionId).index;
  const mentor = mentors[node.mentorId];
  const { priority, benefit, time } = node.evaluation;
  const locked = completionLocked(map, node.id);
  detail.innerHTML = `
    <header class="detail-top">
      <span class="detail-meta"><i class="origin-dot" style="--origin:${nodeColor(map, node)}"></i> ${label} <span class="meta-separator"></span> S${index}</span>
      <button class="icon-button" data-detail="close" aria-label="${t('Close recommendation')}">${icon('close')}</button>
    </header>
    <div class="detail-body">
      <h2>${escape(t(node.title))}</h2>
      <p class="mentor" title="${t(mentor.specialty)}">${t('Mentor')} · ${mentor.name}</p>
      <p class="recommendation">${escape(recommendationContent(node))}</p>
      <dl class="metrics">
        <div><dt>${t('Priority')}</dt><dd>${priority}<small>/100</small></dd></div>
        <div><dt>${t('Expected benefit')}</dt><dd>${benefit}<small>/100</small></dd></div>
        <div><dt>${t('Time estimate')}</dt><dd>${time.estimated}<small> ${t('h')}</small></dd><span>${t('{min}–{max} h range', { min: time.minimum, max: time.maximum })}</span></div>
      </dl>

      <section class="task-section" aria-labelledby="task-heading">
        <div class="task-heading"><h3 id="task-heading">${t('Task state')}</h3>${locked ? '<span class="lock-label">' + icon('lock') + ' ' + t('Locked') + '</span>' : ''}</div>
        <div class="task-states" role="group" aria-labelledby="task-heading">
          ${states.map(state => '<button type="button" data-state-value="' + state + '" aria-pressed="' + (state === node.state)
            + '"' + (locked && state !== node.state ? ' disabled' : '') + '>' + t(state) + '</button>').join('')}
        </div>
        ${locked ? '<p class="field-hint lock-hint">' + t('This task has follow-up sessions.') + '</p>' : ''}
        ${node.state === 'Completed' ? renderNote(node) : ''}
      </section>
    </div>
    ${source ? '' : `<footer class="detail-actions">
      <button type="button" class="button focus-path" data-detail="focus">${icon('branch')} <span></span></button>
      <button type="button" class="button" data-detail="new-session">${icon('plus')} ${t('New Session')}</button>
      ${node.state === 'Completed' ? '<button class="button primary" data-detail="continue">' + t('Continue Session') + ' ' + icon('arrow') + '</button>' : ''}
    </footer>`}
  `;
  renderPathToggle();
}

function renderNote(node) {
  const note = completionNote(node, seed);
  if (noteEditing) {
    return `<form id="note-form" class="completion-note">
      <label for="completion-note">${t('Completion note')} <small>${t('Optional')}</small></label>
      <textarea id="completion-note" rows="3">${escape(note)}</textarea>
      <div class="note-actions"><button type="button" class="text-button" data-detail="cancel-note">${t('Cancel')}</button><button class="button primary" type="submit">${t('Save note')}</button></div>
    </form>`;
  }
  return `<div class="completion-note">
    <div class="note-heading"><span>${icon('note')} ${t('Completion note')}</span>
    <button class="text-button" data-detail="note">${t(note ? 'Edit' : 'Add note')}</button></div>
    ${note ? '<p>' + escape(note) + '</p>' : '<small>' + t('Optional') + '</small>'}
  </div>`;
}

function persistGraph(next, taskId) {
  if (!maps.save(next, taskId)) {
    announce(t('This browser couldn’t save your changes. You can try again.'));
    return false;
  }
  map = maps.get(next.id);
  return true;
}

function openFocus() {
  if (comparisonSession) return;
  focusPanel.hidden = false;
  focusToggle.setAttribute('aria-expanded', 'true');
  renderFocus();
}

function closeFocus(returnFocus) {
  focusPanel.hidden = true;
  focusToggle.setAttribute('aria-expanded', 'false');
  if (returnFocus) focusToggle.focus({ preventScroll: true });
}

function syncFilter() {
  const multi = filterType === 'origin' || filterType === 'path';
  filter = multi && !targets.size ? null : { type: filterType, scope, targets: [...targets] };
  saveLocal(map.id, 'focus', filter);
  renderChart();
  renderFocus();
}

function isPathTarget(nodeId) {
  return filter?.type === 'path' && filter.targets.includes(nodeId);
}

function renderPathToggle() {
  const button = detail.querySelector('[data-detail="focus"]');
  if (!button) return;
  const active = isPathTarget(selected);
  button.setAttribute('aria-pressed', String(active));
  button.querySelector('span').textContent = t(active ? 'Unfocus path' : 'Focus path');
}

function renderFocus() {
  renderPathToggle();
  const count = focusNodes(map, filter)?.size;
  const badge = $('#filter-count');
  badge.hidden = count === undefined;
  badge.textContent = count ?? '';
  focusToggle.classList.toggle('filter-active', Boolean(filter));
  text('#focus-summary', count === undefined ? t('All recommendations') : t('{count} highlighted', { count }));
  $('#clear-focus').disabled = !filter;
  for (const button of $('#focus-types').querySelectorAll('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.filter === filterType));
  }
  const options = $('#focus-options');
  if (focusPanel.hidden) return;
  if (filterType === 'current' || filterType === 'completed') {
    options.innerHTML = '<p class="filter-explainer">' + t(filterType === 'current'
      ? 'Highlights Current tasks and their ancestors.'
      : 'Highlights every Completed task.') + '</p>';
    return;
  }
  const path = filterType === 'path';
  const items = path
    ? map.nodes.filter(node => node.role !== 'source').map(node => [node.id, t(node.title), nodeColor(map, node), node.sessionId.toUpperCase()])
    : Object.entries(map.origins).map(([id, origin]) => [id, originLabel(origin), origin.color, '']);
  // Preserve a filter target's keyboard focus and the list's scroll position across updates.
  const scroll = options.querySelector('.filter-items')?.scrollTop ?? 0;
  const focusKey = options.contains(document.activeElement) ? document.activeElement.dataset.target : null;
  const scopeFocused = document.activeElement.id === 'path-scope';
  options.innerHTML = (path ? '<label class="scope-label" for="path-scope">' + t('Path scope') + '</label>'
    + '<select id="path-scope"><option value="ancestors">' + t('Ancestors') + '</option><option value="descendants">' + t('Descendants') + '</option><option value="full">' + t('Full Path') + '</option></select>' : '')
    + '<div class="filter-items">' + items.map(([id, label, color, session]) =>
      '<label><input type="checkbox" data-target="' + id + '"' + (targets.has(id) ? ' checked' : '')
      + '><i class="origin-dot" style="--origin:' + color + '"></i><span>' + escape(label) + '</span><small>' + session + '</small></label>'
    ).join('') + '</div>';
  if (path) $('#path-scope').value = scope;
  options.querySelector('.filter-items').scrollTop = scroll;
  if (focusKey) options.querySelector('[data-target="' + focusKey + '"]')?.focus({ preventScroll: true });
  if (scopeFocused) $('#path-scope')?.focus({ preventScroll: true });
}

detail.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  const node = map.nodes.find(item => item.id === selected);
  if (button.dataset.stateValue) {
    const state = button.dataset.stateValue;
    const latest = maps.get(map.id);
    if (completionLocked(latest, node.id) && state !== 'Completed') {
      map = latest;
      renderDetail();
      return;
    }
    const next = setTaskState(latest, node.id, state);
    if (!persistGraph(next, node.id)) return;
    noteEditing = false;
    renderChart();
    renderDetail();
    renderFocus();
    detail.querySelector('[data-state-value="' + state + '"]').focus({ preventScroll: true });
    announce(t('{title} marked {state}.', { title: t(node.title), state: t(state) }));
    return;
  }
  switch (button.dataset.detail) {
    case 'close': {
      const plotted = chart.buttons.get(selected);
      selected = null;
      noteEditing = false;
      renderChart();
      renderDetail();
      (plotted?.tabIndex === 0 ? plotted : comparisonSession ? $('#back') : focusToggle).focus();
      break;
    }
    case 'focus':
      if (isPathTarget(node.id)) {
        targets.delete(node.id);
      } else {
        if (filterType !== 'path') targets.clear();
        filterType = 'path';
        scope = 'full';
        targets.add(node.id);
      }
      syncFilter();
      break;
    case 'continue':
      openSession({ parent: node });
      break;
    case 'new-session':
      openSession({ source: node });
      break;
    case 'note':
    case 'cancel-note':
      noteEditing = button.dataset.detail === 'note';
      renderDetail();
      detail.querySelector(noteEditing ? '#completion-note' : '[data-detail="note"]').focus();
      break;
  }
});

detail.addEventListener('submit', event => {
  event.preventDefault();
  const node = map.nodes.find(item => item.id === selected);
  const value = $('#completion-note').value;
  if (value.trim() !== (completionNote(node, seed) ?? '')) {
    const latest = maps.get(map.id);
    if (!persistGraph(saveCompletionNote(latest, selected, value), selected)) return;
  }
  noteEditing = false;
  renderDetail();
  detail.querySelector('[data-detail="note"]').focus();
  announce(t('Completion note saved.'));
});

function openSession({ parent, source } = {}) {
  sessionEntry = { parentId: parent?.id, sourceNodeId: source?.id };
  text('#continue-title', t(parent ? 'Continue Session' : 'New Session'));
  let description = t('What would you like to discuss in this session?');
  let input = '';
  if (parent) {
    description = t('Follow up on “{title}”. Review and edit the initial input before starting.', { title: t(parent.title) });
    input = continueInput({ content: recommendationContent(parent), note: completionNote(parent, seed) }, t);
  } else if (source) {
    description = t('Start an independent discussion about “{title}”. Review and edit the initial input before starting.', { title: t(source.title) });
    input = [t('I’m working on this recommendation:'), recommendationContent(source),
      t('Help me work through the obstacle and decide what to try next.')].join('\n\n');
  }
  text('#continue-source', description);
  $('#initial-input').value = input;
  continueDialog.showModal();
}

function showIndependentSession(session) {
  independentSession = session;
  $('#map-save-error').hidden = true;
  text('#session-results-copy', t(session.sourceNodeId
    ? 'Create a forked map with the source reference and all of this session’s recommendations.'
    : 'Create a new map with all of this session’s recommendations.'));
  $('#session-recommendations').innerHTML = session.suggestions.map(suggestion =>
    '<li><h3>' + escape(t(suggestion.title)) + '</h3><p>' + escape(recommendationContent(suggestion)) + '</p></li>'
  ).join('');
  resultsDialog.showModal();
}

$('#new-session').addEventListener('click', () => openSession());
$('#create-map').addEventListener('click', () => {
  if (!independentSession) return;
  const newMap = createDevelopmentMap(independentSession, maps.get(map.id));
  if (!maps.save(newMap)) {
    $('#map-save-error').hidden = false;
    return;
  }
  resultsDialog.close();
  location.assign(mapLink(newMap.id));
});
resultsDialog.addEventListener('close', () => { independentSession = null; });

$('#continue-form').addEventListener('submit', event => {
  event.preventDefault();
  const field = $('#initial-input');
  const initialInput = field.value.trim();
  if (!initialInput || sessionTimer) return;
  const { parentId, sourceNodeId } = sessionEntry;
  $('#start-session').disabled = true;
  text('#start-label', t('Generating suggestions…'));
  sessionTimer = setTimeout(() => {
    sessionTimer = undefined;
    if (!continueDialog.open) return;
    if (!parentId) {
      const id = crypto.randomUUID();
      continueDialog.close();
      showIndependentSession(sourceNodeId ? mockForkSession(id, initialInput, sourceNodeId) : mockNewSession(id, initialInput));
      return;
    }
    const latest = maps.get(map.id);
    const parent = latest.nodes.find(node => node.id === parentId);
    if (parent?.state !== 'Completed' || !persistGraph(appendSession(latest, parentId, mockFollowUp(latest, parent, initialInput)))) {
      continueDialog.close();
      map = latest;
      updateView();
      return;
    }
    continueDialog.close();
    comparisonSession = null;
    updateView(true, { animateNew: true });
    chart.navigate('latest');
    // Keep the follow-up visible on phones after starting from the detail panel.
    $('#view-title').scrollIntoView({ block: 'nearest', behavior: motion.matches ? 'instant' : 'smooth' });
    announce(t('Session S{index} added with new recommendations.', { index: map.sessions.length }));
  }, 550);
});

continueDialog.addEventListener('close', () => {
  clearTimeout(sessionTimer);
  sessionTimer = undefined;
  $('#start-session').disabled = false;
  text('#start-label', t('Start mock session'));
});

$('#back').addEventListener('click', () => returnToMap());
$('#map-tools').addEventListener('click', event => {
  const button = event.target.closest('[data-nav]');
  if (button) chart.navigate(button.dataset.nav);
});
focusToggle.addEventListener('click', () => focusPanel.hidden ? openFocus() : closeFocus(false));
$('#focus-done').addEventListener('click', () => closeFocus(true));
$('#clear-focus').addEventListener('click', () => {
  targets.clear();
  filter = null;
  saveLocal(map.id, 'focus', null);
  renderChart();
  renderFocus();
  $('#focus-types [data-filter="' + filterType + '"]').focus();
});
$('#focus-types').addEventListener('click', event => {
  const type = event.target.dataset.filter;
  if (!type) return;
  if (type !== filterType) targets = new Set();
  filterType = type;
  syncFilter();
});
$('#focus-options').addEventListener('change', event => {
  const { target } = event;
  if (target.id === 'path-scope') scope = target.value;
  if (target.dataset.target) {
    if (target.checked) targets.add(target.dataset.target);
    else targets.delete(target.dataset.target);
  }
  syncFilter();
});

overlapDialog.addEventListener('click', event => {
  const button = event.target.closest('[data-pick]');
  if (!button) return;
  overlapDialog.close();
  selectNode(button.dataset.pick);
});

document.addEventListener('click', event => {
  if (!focusPanel.hidden && !event.target.closest('.focus-anchor, [data-detail="focus"], #language-toggle')) closeFocus(false);
  const closer = event.target.closest('[data-close]');
  if (closer) document.getElementById(closer.dataset.close).close();
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !focusPanel.hidden && !document.querySelector('dialog[open]')) closeFocus(true);
});

const localizedText = [...document.querySelectorAll('[data-i18n]')].map(element => [element, element.textContent]);
const localizedAria = [...document.querySelectorAll('[data-i18n-aria]')].map(element => [element, element.getAttribute('aria-label')]);
const languageButtons = document.querySelectorAll('[data-language]');

function renderLanguage(language, chartOptions) {
  const draft = $('#completion-note')?.value;
  const node = draft === undefined ? null : map.nodes.find(item => item.id === selected);
  const edited = node && draft !== (completionNote(node, seed) ?? '');
  document.documentElement.lang = setLanguage(language);
  for (const [element, message] of localizedText) element.textContent = t(message);
  for (const [element, message] of localizedAria) element.setAttribute('aria-label', t(message));
  for (const button of languageButtons) {
    button.setAttribute('aria-pressed', String(button.dataset.language === document.documentElement.lang));
  }
  if (!map) {
    renderMaps();
    return;
  }
  text('#start-label', t('Start mock session'));
  const source = map.nodes.find(node => node.role === 'source');
  text('#map-title', mapTitle(map.title, source?.title));
  $('#origin-legend').innerHTML = Object.values(map.origins).map(origin =>
    '<span><i class="origin-dot" style="--origin:' + origin.color + '"></i>' + originLabel(origin) + '</span>'
  ).join('') + (source ? '<span class="reference-legend"><i></i>' + t('Source reference') + '</span>' : '');
  updateView(false, chartOptions);
  renderFocus();
  const field = $('#completion-note');
  if (edited && field) field.value = draft;
}

for (const element of document.querySelectorAll('[data-icon]')) element.innerHTML = icon(element.dataset.icon);
for (const button of languageButtons) {
  button.addEventListener('click', () => {
    const language = button.dataset.language;
    if (language === document.documentElement.lang) return;
    saveLocal(seed.id, 'language', language);
    renderLanguage(language);
  });
}
function refreshMaps() {
  if (map) {
    map = maps.get(map.id);
    if (map?.nodes.find(node => node.id === selected)?.state !== 'Completed') noteEditing = false;
  }
  renderLanguage(loadLocal(seed.id, 'language', 'en'));
}

window.addEventListener('pageshow', event => {
  if (event.persisted) refreshMaps();
});
window.addEventListener('storage', event => {
  if (event.key === maps.storageKey) refreshMaps();
});
window.addEventListener('pagehide', () => {
  if (map && chart.navigationFrame) saveLocal(map.id, 'viewport', chart.view);
});

$('#maps-page').hidden = Boolean(map);
$('#map-page').hidden = !map;
$('#new-session').hidden = !map;
renderLanguage(loadLocal(seed.id, 'language', 'en'), map ? { view: loadLocal(map.id, 'viewport', null) } : undefined);
