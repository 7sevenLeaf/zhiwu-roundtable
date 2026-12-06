import { agents, agentById } from './data.js';
import { icon } from './icons.js';
import { completedTurns, renderMarkdown, reportActionLabel, reportState, statusPresentation } from './reports.js';
import { backgrounds, createSession, defaultRoundLimit, defaultSlogan, demo, escapeHTML as html, saveDemo, t } from './store.js';
import { avatar, color, element, role } from './views.js';

const systemDark = matchMedia('(prefers-color-scheme: dark)');

export function applyPreferences() {
  const root = document.documentElement;
  root.lang = t('zh-CN', 'en');
  root.dataset.theme = demo.theme === 'system' ? (systemDark.matches ? 'dark' : 'light') : demo.theme;
  document.querySelector('meta[name=theme-color]').content = getComputedStyle(root).getPropertyValue('--background').trim();
}
systemDark.addEventListener('change', applyPreferences);

const iconButton = (name, label, action) => `<button type="button" class="icon-button" data-shell="${action}" aria-label="${label}"${action === 'sidebar' ? ' aria-expanded="false" aria-controls="sidebar"' : ''}>${icon(name)}</button>`;
const action = (name, label, glyph, primary = false) => `<button type="button" class="${primary ? 'primary-button' : 'shell-button'}" data-shell="${name}">${icon(glyph)}<span>${label}</span></button>`;
const sortedSessions = () => [...demo.sessions].sort((a, b) => b.date - a.date);
const freshDraft = () => ({ topic: '', ids: [], limit: defaultRoundLimit });
const screenNames = ['home', 'session', 'create', 'selection', 'gallery', 'settings', 'backgrounds', 'reports', 'report'];

export function installShell({
  mountSession, leaveSession, leaveNeedsConfirmation, confirmLeave, showSheet, closeSheet, openProfile, openPreview,
  locateById, retryReport, removeSession, dismissPopover, languageChanged, onSidebarClose,
}) {
  const workspace = element('workspace');
  const surface = element('page-surface');
  const sidebar = element('sidebar');
  const screens = element('screens');
  const dismiss = element('sidebar-dismiss');
  const sheetOpen = () => element('sheet-dialog').open;
  let route = { page: 'home' };
  let entry = { index: 0, from: null };
  let pendingPop;
  let approvedPop = false;
  let sidebarOpener;
  let search = '';
  let draft = freshDraft();
  let choices = [];
  let reportSearch = '';
  const reportPositions = new Map();

  const getRecord = id => demo.sessions.find(record => record.id === id);
  const leavesSession = next => route.page === 'session' && (next.page !== 'session' || next.id !== route.id);
  const sidebarIsOpen = () => workspace.classList.contains('sidebar-open');

  function normalize(next) {
    if (!screenNames.includes(next?.page)) return { page: 'home' };
    if (!['session', 'report'].includes(next.page)) return next;
    const record = getRecord(next.id);
    if (!record) return { page: next.page === 'report' ? 'reports' : 'home' };
    if (next.page === 'report' && reportState(record) !== 'completed') return { page: 'reports' };
    return next;
  }

  function renderRoute(next, messageId) {
    toggleSidebar(false, !leavesSession(next));
    if (route.page === 'report') reportPositions.set(route.id, screens.querySelector('.screen-scroll').scrollTop);
    if (leavesSession(next)) leaveSession();
    route = next;
    render();
    surface.querySelector(route.page === 'session' ? '#session-info' : '.screen-focus')?.focus({ preventScroll: true });
    if (messageId) locateById(messageId);
  }

  function navigate(next, { replace = false, force = false, messageId } = {}) {
    next = normalize(next);
    if (!replace && next.page === route.page && next.id === route.id) {
      toggleSidebar(false);
      if (messageId) locateById(messageId);
      return;
    }
    function proceed() {
      if (!replace) entry = { index: entry.index + 1, from: route };
      history[replace ? 'replaceState' : 'pushState']({ ...entry, roundtable: next }, '');
      renderRoute(next, messageId);
    }
    if (!force && leavesSession(next) && leaveNeedsConfirmation()) confirmLeave(proceed);
    else proceed();
  }

  function back() {
    if (entry.from?.page && entry.index > 0) history.back();
    else if (route.page !== 'home') navigate({ page: 'home' }, { replace: true });
  }

  window.addEventListener('popstate', event => {
    if (pendingPop) {
      const resume = pendingPop;
      pendingPop = null;
      resume();
      return;
    }
    const next = normalize(event.state?.roundtable);
    const index = event.state?.index ?? entry.index - 1;
    const delta = index - entry.index;
    const commit = () => {
      entry = { index, from: event.state?.from ?? null };
      renderRoute(next);
    };
    if (approvedPop) {
      approvedPop = false;
      commit();
      return;
    }
    const dismissOverlay = sheetOpen() ? closeSheet
      : sidebarIsOpen() ? () => toggleSidebar(false)
      : dismissPopover() ? () => {} : null;
    if (!dismissOverlay && !(leavesSession(next) && leaveNeedsConfirmation())) {
      commit();
      return;
    }
    const confirm = () => dismissOverlay ? dismissOverlay() : confirmLeave(() => {
      approvedPop = true;
      history.go(delta);
    });
    if (delta) {
      pendingPop = confirm;
      history.go(-delta);
    } else {
      history.replaceState({ ...entry, roundtable: route }, '');
      if (dismissOverlay) dismissOverlay();
      else confirmLeave(commit);
    }
  });

  function toggleSidebar(open, restore = true) {
    if (workspace.classList.contains('sidebar-open') === open) return;
    workspace.classList.toggle('sidebar-open', open);
    sidebar.inert = !open;
    for (const child of [screens, element('app')]) child.inert = open;
    dismiss.hidden = !open;
    for (const trigger of surface.querySelectorAll('[aria-controls="sidebar"]')) {
      trigger.setAttribute('aria-expanded', String(open));
    }
    if (open) {
      sidebarOpener = document.activeElement;
      renderSidebar();
      sidebar.querySelector('[data-shell="close-sidebar"]').focus({ preventScroll: true });
    } else if (restore) {
      sidebarOpener?.focus({ preventScroll: true });
      onSidebarClose();
    }
  }

  function sessionRow(record) {
    return `<div class="session-row">
      <button type="button" class="session-link" data-shell="open-session" data-id="${record.id}" title="${html(record.title)}"${record.id === route.id ? ' aria-current="page"' : ''}>${html(record.title)}</button>
      <span class="session-state-icon" data-session-status="${record.id}">${statusIcon(record)}</span>
      <button type="button" class="icon-button session-options" data-shell="session-options" data-id="${record.id}" aria-label="${html(t(`${record.title} 的选项`, `Options for ${record.title}`))}">${icon('more')}</button>
    </div>`;
  }

  function statusIcon(record) {
    const [state, glyph, label] = statusPresentation(record);
    return `<span data-state="${state}" role="img" aria-label="${label}" title="${label}">${icon(glyph)}</span>`;
  }

  function renderHistory() {
    const query = search.trim().toLocaleLowerCase();
    const matching = sortedSessions().filter(record => [record.title, record.topic].some(str => str.toLocaleLowerCase().includes(query)));
    const now = new Date();
    const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    const week = new Date(now.getFullYear(), now.getMonth(), now.getDate() - 6).getTime();
    const group = (label, records) => records.length
      ? `<section class="sidebar-group"><h2>${label}</h2>${records.map(sessionRow).join('')}</section>` : '';
    const regular = matching.filter(record => !record.pinned);
    element('sidebar-history').innerHTML =
      (group(t('已置顶', 'Pinned'), matching.filter(record => record.pinned))
      + group(t('今天', 'Today'), regular.filter(record => record.date >= today))
      + group(t('过去 7 天', 'Past 7 days'), regular.filter(record => record.date >= week && record.date < today))
      + group(t('更早', 'Earlier'), regular.filter(record => record.date < week)))
      || `<p class="muted sidebar-empty">${query ? t('没有匹配的会谈。', 'No matching sessions.') : t('还没有会谈。', 'No sessions yet.')}</p>`;
  }

  function renderSidebar() {
    sidebar.setAttribute('aria-label', t('会谈导航', 'Session navigation'));
    sidebar.innerHTML = `<header class="sidebar-header"><button type="button" class="sidebar-brand" data-shell="home">${icon('roundtable')} Roundtable</button>
      ${iconButton('close', t('关闭侧栏', 'Close sidebar'), 'close-sidebar')}</header>
      <div class="sidebar-nav">
        ${action('new', t('新建会谈', 'New session'), 'plus')}
        ${action('gallery', t('Agent 图鉴', 'Agent Gallery'), 'gallery')}
      </div>
      <label class="search-field">${icon('search')}<input id="session-search" type="search" autocomplete="off" spellcheck="false" placeholder="${t('搜索会谈', 'Search sessions')}" aria-label="${t('搜索会谈', 'Search sessions')}"></label>
      <div id="sidebar-history" class="sidebar-history"></div>
      <footer class="sidebar-footer">${action('settings', t('设置', 'Settings'), 'settings')}</footer>`;
    element('session-search').value = search;
    renderHistory();
  }

  function renderHome() {
    return `<header class="shell-header">${iconButton('menu', t('打开侧栏', 'Open sidebar'), 'sidebar')}</header>
      <section class="home-intro">
        <h1 class="screen-focus" tabindex="-1">Roundtable</h1>
        <p>${html(demo.slogan)}</p>
      </section>
      <div class="home-actions">
        ${action('new', t('开启会谈', 'Start a session'), 'plus')}
        ${action('reports', t('会谈报告', 'Session reports'), 'file')}
      </div>`;
  }

  function screenHeader(title) {
    return `<header class="shell-header sub-header">${iconButton('back', t('返回', 'Back'), 'back')}
      <h1 class="screen-focus" tabindex="-1">${title}</h1>${iconButton('menu', t('打开侧栏', 'Open sidebar'), 'sidebar')}</header>`;
  }

  function renderCreation() {
    return `${screenHeader(t('新建会谈', 'New session'))}
      <form class="screen-form" id="creation-form">
        <div class="screen-scroll"><div class="screen-content creation-content">
          <label class="field-label" for="topic">${t('会谈主题', 'Discussion topic')}</label>
          <input id="topic" class="field-input" type="text" maxlength="100" required placeholder="${t('例如：怎样选一个好的研究问题？', 'e.g. What makes a good research question?')}" value="${html(draft.topic)}">
          <label class="field-label round-limit-label" for="round-limit">${t('轮数上限', 'Turn limit')}</label>
          <select id="round-limit" class="field-input">
            ${[3, 6, 12, 20, 30, 50].map(limit => `<option value="${limit}" ${draft.limit === limit ? 'selected' : ''}>${t(`${limit} 轮`, `${limit} turns`)}</option>`).join('')}
          </select>
          <div class="creation-heading">
            <h2>${t('参与者', 'Participants')} <small>${draft.ids.length}</small></h2>
            <button type="button" class="quiet-button" data-shell="selection">${icon(draft.ids.length ? 'edit' : 'plus')}${draft.ids.length ? t('修改参与者', 'Edit participants') : t('添加参与者', 'Add participants')}</button>
          </div>
          <p id="order-hint" class="muted">${draft.ids.length > 1
            ? t('按住右侧手柄拖动，调整发言泳道的顺序。', 'Press and drag a handle to change the swimlane order.')
            : t('选择参与者，邀请他们加入讨论。', 'Choose agents to join the discussion.')}</p>
          <ol id="selected-roster" class="roster"></ol>
        </div></div>
        <footer class="screen-footer"><button type="submit" class="primary-button" id="start-session" ${draft.topic.trim() && draft.ids.length ? '' : 'disabled'}>${t('开始会谈', 'Start session')}${icon('right')}</button></footer>
      </form>`;
  }

  function renderRoster(focusId) {
    const list = element('selected-roster');
    list.replaceChildren();
    for (const id of draft.ids) {
      const agent = agentById[id];
      const item = document.createElement('li');
      item.dataset.agent = id;
      color(item, agent);
      item.append(avatar(agent, 'chat'));
      const copy = document.createElement('span');
      copy.className = 'roster-name';
      copy.innerHTML = `<strong>${agent.name}</strong> ${role(agent)}`;
      item.append(copy);
      const handle = document.createElement('button');
      handle.type = 'button';
      handle.className = 'icon-button reorder-handle';
      handle.setAttribute('aria-label', t(`调整 ${agent.name} 的顺序，使用上下方向键`, `Reorder ${agent.name} with the arrow keys`));
      handle.innerHTML = icon('grip');
      handle.disabled = draft.ids.length < 2;
      item.append(handle);
      list.append(item);
      if (id === focusId) handle.focus({ preventScroll: true });
    }
  }

  function renderGrid(selection) {
    const title = selection ? t('选择参与者', 'Select participants') : t('Agent 图鉴', 'Agent Gallery');
    return `${screenHeader(title)}
      <div class="screen-scroll"><div class="screen-content"><div id="agent-grid" class="agent-grid"></div></div></div>
      ${selection ? `<footer class="screen-footer"><button type="button" class="primary-button" id="confirm-selection" data-shell="confirm-selection"></button></footer>` : ''}`;
  }

  function populateGrid(selection) {
    for (const agent of agents) {
      const card = document.createElement('article');
      card.className = 'agent-card';
      color(card, agent);
      card.innerHTML = `<button type="button" class="agent-card-main" data-shell="${selection ? 'toggle-agent' : 'profile'}" data-id="${agent.id}">
        ${selection ? `<span class="selected-mark">${icon('check')}</span>` : ''}
        <strong>${agent.name}</strong>${role(agent)}
        </button>${selection ? `<button type="button" class="agent-profile-link" data-shell="profile" data-id="${agent.id}" aria-label="${t(`查看 ${agent.name} 的档案`, `View ${agent.name}'s profile`)}">${icon('info')}${t('查看档案', 'View profile')}</button>` : ''}`;
      const button = card.firstElementChild;
      button.prepend(avatar(agent, 'tile'));
      if (!selection) button.setAttribute('aria-label', t(`查看 ${agent.name} 的档案`, `View ${agent.name}'s profile`));
      element('agent-grid').append(card);
    }
    if (selection) syncChoices();
  }

  function syncChoices() {
    for (const button of screens.querySelectorAll('[data-shell="toggle-agent"]')) {
      button.setAttribute('aria-pressed', String(choices.includes(button.dataset.id)));
    }
    element('confirm-selection').textContent = t(`确认选择 · 已选 ${choices.length} 位`, `Confirm selection · ${choices.length} selected`);
  }

  function renderSettings() {
    const option = (value, label, current) => `<option value="${value}" ${value === current ? 'selected' : ''}>${label}</option>`;
    return `${screenHeader(t('设置', 'Settings'))}
      <div class="screen-scroll"><div class="screen-content settings-list">
        <h2 class="settings-heading">${t('外观', 'Appearance')}</h2>
        <label class="setting-row"><span>${t('主题', 'Theme')}</span><select id="theme-select">
          ${option('system', t('跟随系统', 'System default'), demo.theme)}
          ${option('light', t('浅色', 'Light'), demo.theme)}
          ${option('dark', t('深色', 'Dark'), demo.theme)}
        </select></label>
        <button type="button" class="setting-row" data-shell="backgrounds">
          <span>${t('首页背景', 'Home background')}</span>
          <span class="setting-value"><i class="wallpaper-thumb" data-wallpaper="${demo.background}"></i>${backgroundName(demo.background)}</span>${icon('chevron')}
        </button>
        <button type="button" class="setting-row" data-shell="slogan">
          <span>${t('首页标语', 'Home slogan')}</span><span class="setting-value slogan-value">${html(demo.slogan)}</span>${icon('chevron')}
        </button>
        <h2 class="settings-heading">${t('通用', 'General')}</h2>
        <label class="setting-row"><span>${t('界面语言', 'Interface language')}</span><select id="language-select">
          ${option('zh', '简体中文', demo.language)}${option('en', 'English', demo.language)}
        </select></label>
        <button type="button" class="setting-row" data-shell="about"><span>${t('关于 Roundtable', 'About Roundtable')}</span>${icon('chevron')}</button>
        <div class="setting-row"><span>${t('版本', 'Version')}</span><span class="muted">0.4.0 · Demo</span></div>
      </div></div>`;
  }

  function backgroundName(id) {
    const preset = backgrounds.find(item => item.id === id);
    return t(preset.zh, preset.en);
  }

  function renderBackgrounds() {
    return `${screenHeader(t('首页背景', 'Home background'))}
      <div class="screen-scroll"><div class="screen-content wallpaper-content">
        <p class="muted wallpaper-current">${t('当前背景', 'Current background')} <strong id="current-wallpaper">${backgroundName(demo.background)}</strong></p>
        <div class="wallpaper-grid">
          ${backgrounds.map(item => `<button type="button" data-shell="set-wallpaper" data-id="${item.id}" aria-pressed="${item.id === demo.background}">
            <span class="wallpaper-preview" data-wallpaper="${item.id}"><i>${icon('check')}</i></span>
            <span>${backgroundName(item.id)}</span>
          </button>`).join('')}
        </div>
      </div></div>`;
  }

  function editSlogan() {
    let input;
    const save = value => {
      demo.slogan = value.trim() || defaultSlogan;
      saveDemo();
      closeSheet(() => {
        screens.querySelector('.slogan-value').textContent = demo.slogan;
      });
    };
    showSheet('slogan', {
      title: t('首页标语', 'Home slogan'),
      markup: `<label class="field-label" for="slogan-edit">${t('自定义标语（最多 60 字符）', 'Custom slogan (up to 60 characters)')}</label>
        <input id="slogan-edit" class="field-input" type="text" maxlength="60">
        <button type="button" class="quiet-button" id="reset-slogan">${t('恢复默认标语', 'Restore default slogan')}</button>`,
      setup(body) {
        input = body.querySelector('input');
        input.value = demo.slogan;
        body.querySelector('#reset-slogan').onclick = () => save(defaultSlogan);
        input.addEventListener('keydown', event => {
          if (event.key === 'Enter' && !event.isComposing) save(input.value);
        });
      },
      action: { label: t('保存标语', 'Save slogan') }, onAction: () => save(input.value),
    });
  }

  function reportMeta(record) {
    const date = new Intl.DateTimeFormat(document.documentElement.lang, { dateStyle: 'medium' }).format(record.endedAt);
    const turns = completedTurns(record);
    return `<time datetime="${new Date(record.endedAt).toISOString()}">${date}</time><span aria-hidden="true">·</span><span>${t(`完成 ${turns} 轮`, `${turns} completed turns`)}</span>`;
  }

  function reportCards() {
    const query = reportSearch.trim().toLocaleLowerCase();
    const records = demo.sessions.filter(record => record.endedAt &&
      [record.title, record.topic, record.report?.summary ?? ''].some(value => value.toLocaleLowerCase().includes(query)))
      .sort((a, b) => b.endedAt - a.endedAt);
    if (!records.length) return `<div class="report-empty"><h2>${query ? t('没有匹配的报告', 'No matching reports') : t('还没有会谈报告', 'No reports yet')}</h2>
      <p>${query ? t('试试搜索会谈标题或主题。', 'Try a session title or topic.') : t('会谈结束后，报告会出现在这里。', 'Reports appear here after sessions end.')}</p></div>`;
    return records.map(record => {
      const state = reportState(record);
      const heading = `<h2>${html(record.title)}</h2><p class="report-meta">${reportMeta(record)}</p>`;
      if (state === 'completed') return `<button type="button" class="report-card" data-shell="open-report" data-id="${record.id}">
        ${heading}<p class="report-summary">${html(record.report.summary || t('会谈在产生发言前结束。', 'The session ended before anyone spoke.'))}</p>
      </button>`;
      return `<article class="report-card" data-state="${state}">${heading}${state === 'failed'
        ? `<button type="button" class="quiet-button" data-shell="retry-report" data-id="${record.id}">${reportActionLabel(record)}</button>`
        : `<p class="report-state" role="status">${reportActionLabel(record)}</p>`}</article>`;
    }).join('');
  }

  function renderReports() {
    return `${screenHeader(t('会谈报告', 'Session reports'))}
      <div class="screen-scroll"><div class="screen-content reports-content">
        <label class="search-field">${icon('search')}<input id="report-search" type="search" autocomplete="off"
          placeholder="${t('搜索报告', 'Search reports')}" aria-label="${t('搜索报告', 'Search reports')}" value="${html(reportSearch)}"></label>
        <div class="report-list" id="report-list">${reportCards()}</div>
      </div></div>`;
  }

  function renderReport(record) {
    return `${screenHeader(t('会谈报告', 'Session report'))}
      <div class="screen-scroll"><article class="screen-content report-document">
        <header class="report-document-title"><p class="report-meta">${reportMeta(record)}</p>
          <h2>${html(record.title)}</h2>
          <button type="button" class="quiet-button" data-shell="open-session" data-id="${record.id}">${t('查看完整会谈', 'View full discussion')}${icon('right')}</button>
        </header>
        <div class="report-prose">${renderMarkdown(record)}</div>
      </article></div>`;
  }

  function render() {
    const { page, id } = route;
    const inSession = page === 'session';
    screens.hidden = inSession;
    element('app').hidden = !inSession;
    if (inSession) {
      mountSession(demo.sessions.find(record => record.id === id));
      return;
    }
    document.title = 'Roundtable';
    screens.dataset.page = page;
    if (page === 'home') screens.dataset.wallpaper = demo.background;
    else delete screens.dataset.wallpaper;
    screens.innerHTML = {
      home: renderHome, create: renderCreation, selection: () => renderGrid(true),
      gallery: () => renderGrid(false), settings: renderSettings, backgrounds: renderBackgrounds,
      reports: renderReports, report: () => renderReport(getRecord(id)),
    }[page]();
    if (page === 'create') renderRoster();
    if (page === 'selection' || page === 'gallery') populateGrid(page === 'selection');
    if (page === 'report') screens.querySelector('.screen-scroll').scrollTop = reportPositions.get(id) ?? 0;
  }

  function sessionOptions(record) {
    showSheet('history', {
      title: record.title, kicker: t('会谈选项', 'Session options'),
      setup(body) {
        body.innerHTML = `<div class="sheet-menu">
          ${action('rename', t('重命名', 'Rename'), 'edit')}
          ${action('pin', record.pinned ? t('取消置顶', 'Unpin') : t('置顶', 'Pin'), 'pin')}
          ${action('delete', t('删除会谈', 'Delete session'), 'trash')}
        </div>`;
        body.addEventListener('click', event => {
          const name = event.target.closest('[data-shell]')?.dataset.shell;
          if (name === 'rename') rename(record);
          if (name === 'delete') confirmDelete(record);
          if (name === 'pin') {
            record.pinned = !record.pinned;
            saveDemo();
            closeSheet(() => refreshHistory(record.id));
          }
        });
      },
    });
  }

  function refreshHistory(id) {
    if (route.page === 'home') render();
    renderHistory();
    (sidebar.querySelector(`[data-id="${id}"].session-options`) ?? sidebar.querySelector('[data-shell="close-sidebar"]'))?.focus({ preventScroll: true });
  }

  function rename(record) {
    let input;
    const submit = () => {
      const title = input.value.trim();
      if (!title) { input.focus(); return; }
      record.title = title;
      saveDemo();
      if (route.id === record.id) mountSession(record);
      closeSheet(() => refreshHistory(record.id));
    };
    showSheet('rename', {
      title: t('重命名会谈', 'Rename session'), back: () => sessionOptions(record),
      markup: `<label class="field-label" for="rename-title">${t('显示标题', 'Display title')}</label><input class="field-input" id="rename-title" maxlength="100">`,
      setup(body) {
        input = body.querySelector('input');
        input.value = record.title;
        input.addEventListener('keydown', event => {
          if (event.key === 'Enter' && !event.isComposing) submit();
        });
      },
      action: { label: t('保存标题', 'Save title') }, onAction: submit,
    });
  }

  function confirmDelete(record) {
    showSheet('delete', {
      title: t('删除这场会谈？', 'Delete this session?'), back: () => sessionOptions(record),
      markup: `<p>${t('这场会谈、原始发言和关联报告将一并删除。此操作无法撤销。', 'The session, original messages, and its linked report will be deleted permanently.')}</p>`,
      action: { label: t('确认删除', 'Confirm deletion'), icon: 'trash', danger: true },
      onAction() {
        closeSheet(() => {
          if (route.id === record.id) navigate({ page: route.page === 'report' ? 'reports' : 'home' }, { replace: true, force: true });
          removeSession(record);
          demo.sessions = demo.sessions.filter(item => item !== record);
          reportPositions.delete(record.id);
          saveDemo();
          refreshHistory(record.id);
          if (route.page === 'reports') element('report-list').innerHTML = reportCards();
        });
      },
    });
  }

  surface.addEventListener('click', dispatch);
  sidebar.addEventListener('click', dispatch);
  dismiss.addEventListener('click', () => toggleSidebar(false));
  element('session-sidebar').addEventListener('click', () => toggleSidebar(true));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !element('sheet-dialog').open) toggleSidebar(false);
  });

  function dispatch(event) {
    const button = event.target.closest('[data-shell]');
    if (!button) return;
    const { shell, id } = button.dataset;
    if (shell === 'sidebar' || shell === 'close-sidebar') toggleSidebar(shell === 'sidebar');
    if (shell === 'back') back();
    if (['home', 'gallery', 'settings', 'backgrounds', 'reports'].includes(shell)) navigate({ page: shell });
    if (shell === 'new') { draft = freshDraft(); navigate({ page: 'create' }); }
    if (shell === 'selection') {
      choices = [...draft.ids];
      navigate({ page: 'selection' });
    }
    if (shell === 'toggle-agent') {
      choices = choices.includes(id) ? choices.filter(choice => choice !== id) : [...choices, id];
      syncChoices();
    }
    if (shell === 'confirm-selection') { draft.ids = [...choices]; back(); }
    if (shell === 'profile') openProfile(agentById[id]);
    if (shell === 'open-session') navigate({ page: 'session', id });
    if (shell === 'open-report') navigate({ page: 'report', id });
    if (shell === 'retry-report') retryReport(getRecord(id));
    if (shell === 'citation') {
      const activeId = route.id;
      const message = getRecord(activeId).snapshot.messages.find(item => item.id === id && item.status === 'complete');
      if (message) openPreview(message, () => navigate({ page: 'session', id: activeId }, { messageId: id }));
    }
    if (shell === 'slogan') editSlogan();
    if (shell === 'set-wallpaper') {
      demo.background = id;
      saveDemo();
      element('current-wallpaper').textContent = backgroundName(id);
      for (const option of screens.querySelectorAll('[data-shell="set-wallpaper"]')) {
        option.setAttribute('aria-pressed', String(option === button));
      }
    }
    if (shell === 'session-options') sessionOptions(demo.sessions.find(record => record.id === id));
    if (shell === 'about') showSheet('about', {
      title: 'Roundtable', kicker: t('关于', 'About'),
      markup: `<p class="profile-description">${t('在一张圆桌上汇集不同背景的 Agent。你可以观察讨论，也可以接管一位参与者加入对话。此演示使用本地模拟。', 'Bring agents with different backgrounds to one table. Observe the discussion or take control of an agent and participate. This demo runs a local simulation.')}</p>`,
    });
  }

  sidebar.addEventListener('input', event => {
    if (event.target.id !== 'session-search') return;
    search = event.target.value;
    renderHistory();
  });
  screens.addEventListener('input', event => {
    if (event.target.id === 'report-search') {
      reportSearch = event.target.value;
      element('report-list').innerHTML = reportCards();
    }
    if (event.target.id !== 'topic') return;
    draft.topic = event.target.value;
    element('start-session').disabled = !draft.topic.trim() || !draft.ids.length;
  });
  screens.addEventListener('submit', event => {
    if (event.target.id !== 'creation-form') return;
    event.preventDefault();
    const topic = draft.topic.trim();
    if (!topic || !draft.ids.length) return;
    const record = createSession(topic, draft.ids, draft.limit);
    navigate({ page: 'session', id: record.id }, { replace: true });
    draft = freshDraft();
  });
  screens.addEventListener('change', event => {
    if (event.target.id === 'round-limit') { draft.limit = Number(event.target.value); return; }
    if (event.target.id === 'theme-select') demo.theme = event.target.value;
    else if (event.target.id === 'language-select') demo.language = event.target.value;
    else return;
    saveDemo();
    applyPreferences();
    if (event.target.id === 'language-select') {
      languageChanged();
      render();
      element('language-select').focus();
    }
  });

  installReorder(screens, () => draft.ids, renderRoster);
  sidebar.hidden = false;
  applyPreferences();
  const savedEntry = history.state;
  if (Number.isInteger(savedEntry?.index)) entry = { index: savedEntry.index, from: savedEntry.from };
  const opening = normalize(savedEntry?.roundtable);
  navigate(opening, { replace: true });
  return {
    openReport: id => navigate({ page: 'report', id }),
    updateSessionStatus(record) {
      const badge = sidebar.querySelector(`[data-session-status="${record.id}"]`);
      const [state] = statusPresentation(record);
      if (badge && badge.firstElementChild.dataset.state !== state) badge.innerHTML = statusIcon(record);
      if (route.page === 'reports' && record.endedAt) {
        const list = element('report-list');
        const focused = list.contains(document.activeElement) ? document.activeElement.dataset.id : null;
        list.innerHTML = reportCards();
        if (focused) (list.querySelector(`button[data-id="${focused}"]`) ?? element('report-search')).focus({ preventScroll: true });
      }
    },
  };
}

function installReorder(screens, ids, render) {
  let drag;
  function move(id, destination) {
    const order = ids();
    const from = order.indexOf(id);
    if (from < 0 || destination < 0 || destination >= order.length || from === destination) return;
    order.splice(destination, 0, order.splice(from, 1)[0]);
    render(id);
  }
  screens.addEventListener('keydown', event => {
    if (!event.target.matches('.reorder-handle') || !['ArrowUp', 'ArrowDown'].includes(event.key)) return;
    event.preventDefault();
    const id = event.target.closest('li').dataset.agent;
    move(id, ids().indexOf(id) + (event.key === 'ArrowUp' ? -1 : 1));
  });
  screens.addEventListener('pointerdown', event => {
    const handle = event.target.closest('.reorder-handle');
    if (!handle || handle.disabled || event.button !== 0 || drag) return;
    const row = handle.closest('li');
    const scroller = row.closest('.screen-scroll');
    handle.setPointerCapture(event.pointerId);
    drag = { row, scroller, pointer: event.pointerId, start: event.clientY,
      scrollTop: scroller.scrollTop, y: event.clientY, destination: ids().indexOf(row.dataset.agent) };
    drag.timer = setTimeout(() => {
      drag.active = true;
      row.classList.add('row-dragging');
      drag.frame = requestAnimationFrame(position);
    }, 260);
  });
  screens.addEventListener('contextmenu', event => {
    if (event.target.closest('.reorder-handle')) event.preventDefault();
  });
  function position() {
    const { row, scroller, y, start, scrollTop } = drag;
    const bounds = scroller.getBoundingClientRect();
    if (y > bounds.bottom - 28) scroller.scrollTop += 7;
    if (y < bounds.top + 28) scroller.scrollTop -= 7;
    row.style.setProperty('--drag-y', `${Math.max(bounds.top, Math.min(bounds.bottom, y)) - start + scroller.scrollTop - scrollTop}px`);
    const peers = [...row.parentElement.children];
    const listTop = row.parentElement.getBoundingClientRect().top;
    const distance = item => Math.abs(y - (listTop + item.offsetTop + item.offsetHeight / 2));
    const target = peers.reduce((closest, item) => distance(item) < distance(closest) ? item : closest);
    drag.destination = peers.indexOf(target);
    peers.forEach(item => item.classList.toggle('drop-target', item === target && item !== row));
    drag.frame = requestAnimationFrame(position);
  }
  screens.addEventListener('pointermove', event => {
    if (drag?.pointer !== event.pointerId) return;
    drag.y = event.clientY;
    if (!drag.active && Math.abs(drag.y - drag.start) > 12) clearTimeout(drag.timer);
  });
  function finish(event) {
    if (drag?.pointer !== event.pointerId) return;
    const { row, destination, timer, frame, active } = drag;
    drag = null;
    clearTimeout(timer);
    cancelAnimationFrame(frame);
    row.classList.remove('row-dragging');
    row.style.removeProperty('--drag-y');
    row.parentElement?.querySelector('.drop-target')?.classList.remove('drop-target');
    if (active && event.type === 'pointerup') move(row.dataset.agent, destination);
  }
  screens.addEventListener('pointerup', finish);
  screens.addEventListener('pointercancel', finish);
  screens.addEventListener('lostpointercapture', finish);
}
