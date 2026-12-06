import { agentById } from './data.js';
import { icon } from './icons.js';
import { t } from './store.js';

export function element(id) { return document.getElementById(id); }

export function avatar(agent, size) {
  const node = document.createElement('span');
  node.className = `avatar avatar-${size}`;
  node.setAttribute('aria-hidden', 'true');
  node.innerHTML = `<span>${agent.name[0]}</span><img alt="" src="./assets/${agent.id}.webp" draggable="false">`;
  node.querySelector('img').addEventListener('error', event => { event.currentTarget.hidden = true; });
  return node;
}

export function role(agent) {
  const label = agent.role === 'Teacher' ? t('教师', 'Teacher') : t('学生', 'Student');
  return `<span class="role-badge ${agent.role.toLowerCase()}">${label}</span>`;
}

export function color(node, agent) {
  node.classList.add('agent-accent');
  node.style.setProperty('--agent-color', agent.color);
  node.style.setProperty('--agent-tint-light', agent.tint);
}

function turnLabel(turn) {
  return String(turn).padStart(2, '0');
}

export class TimelineView {
  scroll = element('timeline');
  #grid = element('timeline-grid');
  #axis = element('axis');
  #rows = new Map();
  #cards = new Map();
  #latest;
  #filtering = false;

  constructor(actions) {
    this.actions = actions;
  }

  setRoster(roster) {
    this.#rows.clear();
    const lanes = element('lanes');
    lanes.replaceChildren();
    for (const agent of roster) {
      const row = document.createElement('div');
      row.className = 'lane-row';
      row.dataset.agent = agent.id;
      color(row, agent);
      row.innerHTML = `
        <div class="frozen lane-identity">
          <button type="button" class="avatar-button"></button>
          <span class="lane-name">
            <span class="agent-name">${agent.name}</span><span class="you" hidden>${t('你', 'You')}</span>
          </span>
          <span class="lane-check" aria-hidden="true">${icon('check')}</span>
        </div>
        <div class="lane-track" aria-hidden="true"></div>`;
      const avatarButton = row.querySelector('.avatar-button');
      const picture = avatar(agent, 'small');
      const badge = document.createElement('span');
      badge.className = `avatar-role ${agent.role.toLowerCase()}`;
      badge.innerHTML = icon(agent.role.toLowerCase());
      picture.append(badge);
      avatarButton.append(picture);
      row.addEventListener('click', event => {
        if (this.#filtering) this.actions.filter(agent.id);
        else if (event.target.closest('.avatar-button')) this.actions.profile(agent.id);
      });
      this.#rows.set(agent.id, row);
      lanes.append(row);
    }
  }

  reset(messages) {
    for (const card of this.#cards.values()) card.remove();
    for (const tick of this.#axis.querySelectorAll('.axis-turn')) tick.remove();
    this.#cards.clear();
    this.#latest = null;
    this.#grid.style.removeProperty('--turn-count');
    messages.forEach(message => this.add(message));
  }

  add(message) {
    const tick = document.createElement('span');
    tick.className = 'axis-turn';
    tick.textContent = turnLabel(message.turn);
    tick.title = t(`第 ${message.turn} 轮`, `Turn ${message.turn}`);
    this.#axis.append(tick);

    const card = document.createElement('div');
    card.className = 'turn-card latest';
    card.dataset.turn = message.turn;
    card.style.gridColumn = message.turn + 1;
    card.innerHTML = `
      <button type="button" class="turn-text" aria-label="${t(`查看第 ${message.turn} 轮`, `Go to turn ${message.turn}`)}"><span class="turn-preview"></span></button>
      <button type="button" class="turn-more" aria-label="${t(`预览第 ${message.turn} 轮`, `Preview turn ${message.turn}`)}">${icon('more')}</button>`;
    card.addEventListener('click', event => {
      if (this.#filtering || message.status === 'thinking') return;
      const control = event.target.closest('button');
      if (control) this.actions.message(message, control.classList.contains('turn-more'));
    });
    this.#cards.get(this.#latest)?.classList.remove('latest');
    this.#axis.querySelector('.axis-current')?.classList.remove('axis-current');
    tick.classList.add('axis-current');
    this.#latest = message.id;
    this.#grid.style.setProperty('--turn-count', message.turn);
    this.#rows.get(message.agentId).append(card);
    this.#cards.set(message.id, card);
    this.update(message);
  }

  update(message) {
    const card = this.#cards.get(message.id);
    const pending = message.status === 'thinking';
    const button = card.querySelector('.turn-text');
    const preview = button.firstElementChild;
    const more = card.querySelector('.turn-more');
    card.classList.toggle('thinking-card', pending);
    card.dataset.status = message.status;
    button.disabled = pending && !this.#filtering;
    more.disabled = pending && !this.#filtering;
    button.tabIndex = more.tabIndex = this.#filtering ? -1 : 0;
    if (pending) {
      preview.innerHTML = `<span class="thinking-dots" aria-label="${t('思考中', 'Thinking')}"><i></i><i></i><i></i></span>`;
    } else {
      preview.textContent = message.text;
    }
  }

  renderState(session, filters, filterDraft, selecting, candidate) {
    const filtering = filterDraft !== null;
    const selected = filterDraft ?? filters;
    if (this.#filtering !== filtering) {
      this.#filtering = filtering;
      this.scroll.classList.toggle('filter-selecting', filtering);
      for (const card of this.#cards.values()) {
        for (const button of card.querySelectorAll('button')) {
          button.tabIndex = filtering ? -1 : 0;
          button.disabled = !filtering && card.dataset.status === 'thinking';
        }
      }
    }
    for (const [id, row] of this.#rows) {
      const active = session.active?.agentId === id;
      const controlled = session.controlled === id;
      row.classList.toggle('filtered-in', selected.has(id));
      row.classList.toggle('filtered-out', selected.size > 0 && !selected.has(id));
      row.classList.toggle('speaking', active && session.stage === 'speaking');
      row.classList.toggle('thinking', active && session.stage === 'thinking');
      row.classList.toggle('controlled', controlled);
      row.classList.toggle('candidate', candidate === id);
      row.querySelector('.you').hidden = !controlled;
      const button = row.querySelector('.avatar-button');
      const agent = agentById[id];
      button.disabled = selecting && controlled;
      if (filtering) button.setAttribute('aria-pressed', String(selected.has(id)));
      else button.removeAttribute('aria-pressed');
      button.setAttribute('aria-label', filtering
        ? t(`筛选 ${agent.name}`, `Filter ${agent.name}`)
        : selecting
        ? t(`选择 ${agent.name} 发言`, `Select ${agent.name} to speak`)
        : t(`${agent.name} 的资料`, `${agent.name}'s profile`));
      button.title = button.getAttribute('aria-label');
    }
  }

  #verticalDirection(agentId) {
    const row = this.#rows.get(agentId);
    if (!row) return '';
    const rect = row.getBoundingClientRect();
    const bounds = this.scroll.getBoundingClientRect();
    const axis = this.#axis.offsetHeight;
    if (rect.top < bounds.top + axis - 1) return 'up';
    if (rect.bottom > bounds.top + this.scroll.clientTop + this.scroll.clientHeight + 1) return 'down';
    return '';
  }

  activeDirection(message) {
    if (!message) return '';
    const vertical = this.#verticalDirection(message.agentId);
    if (vertical) return vertical;
    const card = this.#cards.get(message.id)?.getBoundingClientRect();
    if (!card) return '';
    const axisLabel = this.#axis.querySelector('.axis-label').getBoundingClientRect();
    const visibleRight = this.scroll.getBoundingClientRect().left + this.scroll.clientLeft + this.scroll.clientWidth;
    if (card.left < axisLabel.right - 1) return 'left';
    if (card.right > visibleRight + 1) return 'right';
    return '';
  }

  follow(agentId, behavior = 'smooth') {
    const row = this.#rows.get(agentId);
    const direction = this.#verticalDirection(agentId);
    let top = this.scroll.scrollTop;
    if (row && direction) {
      const rect = row.getBoundingClientRect();
      const bounds = this.scroll.getBoundingClientRect();
      top += direction === 'up'
        ? rect.top - bounds.top - this.#axis.offsetHeight
        : rect.bottom - bounds.top - this.scroll.clientTop - this.scroll.clientHeight;
    }
    this.scroll.scrollTo({ left: this.scroll.scrollWidth, top, behavior });
  }

}

export class ChatView {
  scroll = element('chat-scroll');
  #list = element('messages');
  #nodes = new Map();
  #highlightTimeout;
  #separator = document.createElement('div');

  markNewMessages(id) {
    const node = this.#nodes.get(id);
    this.#separator.remove();
    if (!node) return;
    this.#separator.className = 'new-message-divider';
    this.#separator.setAttribute('role', 'separator');
    this.#separator.textContent = t('离开后的新消息', 'New messages since you left');
    node.before(this.#separator);
  }

  constructor(openAgent) { this.openAgent = openAgent; }

  #node(message) {
    const agent = agentById[message.agentId];
    const node = document.createElement('article');
    node.className = `message ${message.source}`;
    node.dataset.id = message.id;
    node.dataset.turn = message.turn;
    node.setAttribute('role', 'listitem');
    color(node, agent);
    const picture = document.createElement('button');
    picture.type = 'button';
    picture.className = 'message-avatar';
    picture.setAttribute('aria-label', t(`${agent.name} 的资料`, `${agent.name}'s profile`));
    picture.addEventListener('click', () => this.openAgent(agent.id));
    picture.append(avatar(agent, 'chat'));
    const body = document.createElement('div');
    body.className = 'message-body';
    body.innerHTML = `
      <div class="message-byline">
        <span class="message-name">${agent.name}</span>
        ${role(agent)}
        ${message.source === 'human' ? `<span class="human-tag">${t('你', 'You')}</span>` : ''}
      </div>
      <div class="bubble"><span class="bubble-text"></span><span class="stream-caret" aria-hidden="true"></span>
        <span class="message-turn">${t(`第 ${turnLabel(message.turn)} 轮`, `Turn ${turnLabel(message.turn)}`)}</span>
      </div>`;
    node.append(picture, body);
    return node;
  }

  has(id) { return this.#nodes.has(id); }

  update(message, previous) {
    let node = this.#nodes.get(message.id);
    if (!node) {
      node = this.#node(message);
      const next = Array.from(this.#list.children).find(item => Number(item.dataset.turn) > message.turn);
      this.#list.insertBefore(node, next ?? null);
      this.#nodes.set(message.id, node);
    }
    node.classList.toggle('grouped', previous?.agentId === message.agentId && previous.source === message.source);
    node.querySelector('.bubble-text').textContent = message.text;
    node.classList.toggle('streaming', message.status === 'streaming');
  }

  reset(messages, allMessages) {
    this.#nodes.clear();
    this.#list.replaceChildren();
    messages.forEach(message => this.update(message, allMessages[message.turn - 2]));
  }

  anchor() {
    const top = this.scroll.getBoundingClientRect().top;
    const node = Array.from(this.#list.children).find(item => item.dataset.id && item.getBoundingClientRect().bottom > top + 10);
    return node ? { id: node.dataset.id, turn: Number(node.dataset.turn), offset: node.getBoundingClientRect().top - top } : null;
  }

  restore(anchor) {
    if (!anchor) return;
    const node = this.#nodes.get(anchor.id)
      ?? Array.from(this.#list.children).find(item => Number(item.dataset.turn) >= anchor.turn)
      ?? this.#list.lastElementChild;
    if (!node) return;
    const offset = node.getBoundingClientRect().top - this.scroll.getBoundingClientRect().top;
    this.scroll.scrollTop += offset - anchor.offset;
  }

  latest(behavior = 'instant') {
    this.scroll.scrollTo({ top: this.scroll.scrollHeight, behavior });
  }

  locate(id, behavior, inset = 12) {
    const node = this.#nodes.get(id);
    if (!node) return;
    const target = node.previousElementSibling === this.#separator ? this.#separator : node;
    const offset = target.getBoundingClientRect().top - this.scroll.getBoundingClientRect().top;
    this.scroll.scrollTo({ top: this.scroll.scrollTop + offset - inset, behavior });
    this.#list.querySelector('.highlighted')?.classList.remove('highlighted');
    node.classList.add('highlighted');
    clearTimeout(this.#highlightTimeout);
    this.#highlightTimeout = setTimeout(() => node.classList.remove('highlighted'), 1700);
  }
}

