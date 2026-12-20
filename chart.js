import { nodeColor, paretoFrontier, relationships } from './model.js';
import { t } from './i18n.js';

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const ticks = [0, 25, 50, 75, 100];
const checkmark = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m3.5 8 3 3 6-6"/></svg>';

export class Chart {
  constructor(stage, callbacks) {
    this.stage = stage;
    this.callbacks = callbacks;
    this.grid = stage.querySelector('#grid');
    this.relationships = stage.querySelector('#relationships');
    this.comparison = stage.querySelector('#comparison');
    this.marks = stage.querySelector('#marks');
    this.sessionTicks = stage.querySelector('#session-ticks');
    this.buttons = new Map();
    this.sessionButtons = new Map();
    this.sourceTick = document.createElement('span');
    this.sourceTick.className = 'source-tick';
    this.sourceTick.innerHTML = '<span class="session-number">S0</span><span class="session-topic"></span>';
    stage.querySelector('#session-ticks').prepend(this.sourceTick);
    this.pointers = new Map();
    new ResizeObserver(() => {
      if (this.map) this.render();
    }).observe(stage);
    this.bindGestures();
  }

  geometry() {
    const width = this.stage.clientWidth;
    const height = this.stage.clientHeight;
    const compact = width < 540;
    const left = compact ? 38 : 52;
    const right = width - (compact ? 21 : 32);
    const top = 43;
    const bottom = height - 77;
    const slots = compact ? Math.max(2.15, (right - left) / 107) : (width < 725 ? 4 : 5);
    const count = this.map.sessions.length + Number(Boolean(this.map.sourceNodeId));
    const xScale = (right - left) / Math.min(slots, count);
    return { width, height, left, right, top, bottom, count, xScale, yScale: (bottom - top) / 100 };
  }

  bounds(view, g) {
    const count = g.count;
    const minimum = Math.min(1, (g.right - g.left) / (count * g.xScale));
    const zoom = clamp(view.zoom, minimum, 3.5);
    const halfX = Math.min(count / 2, (g.right - g.left) / (2 * g.xScale * zoom));
    const halfY = Math.min(50, 50 / zoom);
    return { x: clamp(view.x, halfX, count - halfX), y: clamp(view.y, halfY, 100 - halfY), zoom };
  }

  update(data, animate = false) {
    if (this.navigationFrame) {
      cancelAnimationFrame(this.navigationFrame);
      this.navigationFrame = null;
      this.callbacks.viewChanged(this.view);
    }
    const previousSession = this.session;
    Object.assign(this, data);
    if (!this.view) {
      const g = this.geometry();
      this.view = this.bounds({ x: 0, y: 50, zoom: 1 }, g);
    }
    const switching = previousSession !== this.session && animate;
    this.stage.classList.toggle('animate-positions', animate);
    if (switching && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      this.grid.animate([{ opacity: .25 }, { opacity: 1 }], { duration: 300 });
    }
    this.render();
  }

  setView(view, animate = false) {
    const g = this.geometry();
    const target = this.bounds(view, g);
    if (!animate || matchMedia('(prefers-reduced-motion: reduce)').matches) {
      this.update({ view: target });
      this.callbacks.viewChanged(target);
      return;
    }

    const initial = this.bounds(this.view, g);
    this.update({ view: initial });
    const started = performance.now();
    const step = now => {
      const progress = Math.min(1, (now - started) / 350);
      const fraction = 1 - (1 - progress) ** 3;
      const mix = key => initial[key] + (target[key] - initial[key]) * fraction;
      this.view = this.bounds({ x: mix('x'), y: mix('y'), zoom: mix('zoom') }, g);
      this.render();
      if (progress < 1) this.navigationFrame = requestAnimationFrame(step);
      else {
        this.navigationFrame = null;
        this.callbacks.viewChanged(this.view);
      }
    };
    this.navigationFrame = requestAnimationFrame(step);
  }

  zoomAt(factor, x, y) {
    const g = this.geometry();
    const view = this.bounds(this.view, g);
    const zoom = this.bounds({ ...view, zoom: view.zoom * factor }, g).zoom;
    const multiplier = 1 / view.zoom - 1 / zoom;
    this.setView({
      zoom,
      x: view.x + (x - (g.left + g.right) / 2) * multiplier / g.xScale,
      y: view.y - (y - (g.top + g.bottom) / 2) * multiplier / g.yScale,
    });
  }

  navigate(action) {
    const g = this.geometry();
    const view = this.bounds(this.view, g);
    const count = g.count;
    const width = g.right - g.left;
    if (action === 'in' || action === 'out') {
      this.setView({ ...view, zoom: view.zoom * (action === 'in' ? 1.25 : .8) }, true);
    } else if (action === 'overview') {
      this.setView({ x: count / 2, y: 50, zoom: Math.min(1, width / (count * g.xScale)) }, true);
    } else if (action === 'latest') {
      this.setView({ x: count, y: 50, zoom: Math.max(1, Math.min(view.zoom, 1.4)) }, true);
    }
  }

  render() {
    const g = this.geometry();
    if (g.right <= g.left || g.bottom <= g.top) return;
    const { x, y, zoom } = this.bounds(this.view, g);
    const offset = this.map.sourceNodeId ? 1 : 0;
    const mapX = index => (g.left + g.right) / 2 + (index + offset - .5 - x) * g.xScale * zoom;
    const mapY = priority => (g.top + g.bottom) / 2 + (y - priority) * g.yScale * zoom;
    const frontierY = benefit => g.top + (100 - benefit) * g.yScale;
    const indexes = new Map(this.map.sessions.map(session => [session.id, session.index]));
    const compare = this.session ? this.map.nodes.filter(node => node.sessionId === this.session) : [];
    const maximum = Math.max(1, ...compare.map(node => node.evaluation.time.estimated));
    const rawStep = maximum / 5;
    const unit = 10 ** Math.floor(Math.log10(rawStep));
    const step = ([1, 2, 2.5, 5, 10].find(value => value * unit >= rawStep) ?? 10) * unit;
    const timeMax = Math.ceil(maximum / step) * step;
    const frontierX = hours => g.left + hours / timeMax * (g.right - g.left);
    const positions = new Map(this.map.nodes.map(node => {
      const comparing = this.session && this.session === node.sessionId;
      return [node.id, {
        x: comparing ? frontierX(node.evaluation.time.estimated) : mapX(node.role === 'source' ? 0 : indexes.get(node.sessionId)),
        y: comparing ? frontierY(node.evaluation.benefit) : mapY(node.evaluation.priority),
      }];
    }));
    this.stage.style.setProperty('--plot-left', g.left + 'px');
    this.stage.style.setProperty('--plot-right', (g.width - g.right) + 'px');
    this.stage.classList.toggle('frontier-mode', Boolean(this.session));
    this.callbacks.zoomDisplay(zoom);

    this.drawGrid(g, mapX, this.session ? frontierY : mapY, frontierX, timeMax, step);
    this.drawSessions(g, mapX, g.xScale * zoom);

    if (this.session) this.drawComparison(compare, positions);
    else this.drawRelationships(positions);

    this.drawMarks(g, positions, compare, g.xScale * zoom);
  }

  drawGrid(g, mapX, y, timeX, timeMax, step) {
    const { left, right, top, bottom } = g;
    const lines = [];
    for (const value of ticks) {
      const lineY = y(value);
      if (lineY < top - 1 || lineY > bottom + 1) continue;
      lines.push('<line class="gridline" x1="' + left + '" y1="' + lineY + '" x2="' + right + '" y2="' + lineY + '"/>');
      lines.push('<text class="axis-number" text-anchor="end" x="' + (left - 10) + '" y="' + (lineY + 4) + '">' + value + '</text>');
    }
    if (this.session) {
      for (let t = 0; t <= timeMax + step / 10; t += step) {
        const lineX = timeX(t);
        lines.push('<path class="gridline vertical" d="M' + lineX + ',' + top + 'V' + bottom + '"/>');
        lines.push('<text class="axis-number" text-anchor="middle" x="' + lineX + '" y="' + (bottom + 25) + '">' + Number(t.toPrecision(8)) + '</text>');
      }
    } else {
      const first = this.map.sourceNodeId ? 0 : 1;
      for (let index = first; index <= this.map.sessions.length; index++) {
        const lineX = mapX(index);
        if (lineX >= left && lineX <= right) lines.push('<path class="gridline vertical" d="M' + lineX + ',' + top + 'V' + bottom + '"/>');
      }
    }
    lines.push('<path class="baseline" d="M' + left + ',' + top + 'V' + bottom + 'H' + right + '"/>');
    const mid = (left + right) / 2;
    lines.push('<text class="axis-title" x="' + left + '" y="22">' + t(this.session ? 'Expected benefit' : 'Priority') + '</text>');
    lines.push('<text class="axis-title" text-anchor="middle" x="' + mid + '" y="' + (bottom + 67) + '">' + t(this.session ? 'Estimated time cost (hours)' : 'Session index') + '</text>');
    this.grid.innerHTML = lines.join('');
  }

  drawSessions(g, mapX, separation) {
    const sourceX = mapX(0);
    this.sourceTick.hidden = !this.map.sourceNodeId || Boolean(this.session) || sourceX < g.left - 3 || sourceX > g.right + 3;
    this.sourceTick.style.left = sourceX + 'px';
    this.sourceTick.style.top = (g.bottom + 2) + 'px';
    this.sourceTick.querySelector('.session-topic').textContent = t('Source');
    this.sourceTick.classList.toggle('show-topic', separation >= 77 && g.width >= 680);
    for (const session of this.map.sessions) {
      let button = this.sessionButtons.get(session.id);
      if (!button) {
        button = document.createElement('button');
        button.className = 'session-tick';
        button.dataset.session = session.id;
        const label = document.createElement('span');
        label.className = 'session-number';
        label.textContent = 'S' + session.index;
        const topic = document.createElement('span');
        topic.className = 'session-topic';
        button.append(label, topic);
        button.addEventListener('click', () => this.callbacks.compare(session.id));
        this.sessionButtons.set(session.id, button);
        this.sessionTicks.append(button);
      }
      const topic = t(session.topic);
      const label = t('Compare S{index}: {topic}', { index: session.index, topic });
      button.title = label;
      button.setAttribute('aria-label', label);
      button.querySelector('.session-topic').textContent = topic;
      const x = mapX(session.index);
      button.style.left = x + 'px';
      button.style.top = (g.bottom + 2) + 'px';
      button.style.setProperty('--topic-width', Math.max(42, Math.min(130, separation - 8)) + 'px');
      button.classList.toggle('show-topic', separation >= 77 && g.width >= 680);
      button.hidden = Boolean(this.session) || x < g.left - 3 || x > g.right + 3;
    }
  }

  drawRelationships(positions) {
    const paths = [];
    const focusedOrigins = new Set(this.map.nodes.filter(node => this.focus?.has(node.id)).map(node => node.originId));
    for (const { type, from, to, originId } of relationships(this.map)) {
      const start = positions.get(from);
      const end = positions.get(to);
      const mid = (start.x + end.x) / 2;
      const active = type === 'reference' ? focusedOrigins.has(originId) : this.focus?.has(from) && this.focus.has(to);
      const klass = !this.focus ? '' : (active ? 'edge-active' : 'edge-dim');
      paths.push('<path class="edge ' + type + ' ' + klass + '" stroke="' + this.map.origins[originId].color
        + '" d="M' + start.x + ',' + start.y + ' C' + mid + ',' + start.y + ' ' + mid + ',' + end.y + ' ' + end.x + ',' + end.y + '"/>');
    }
    this.relationships.innerHTML = paths.join('');
  }

  drawComparison(nodes, positions) {
    const frontier = paretoFrontier(nodes);
    const points = frontier.map(node => positions.get(node.id));
    const segments = [...new Set(points.map(point => point.x + ',' + point.y))];
    const line = segments.length > 1
      ? '<polyline class="pareto-line" points="' + segments.join(' ') + '"/>'
      : segments.length === 1
        ? '<path class="pareto-line" d="M' + (points[0].x - 14) + ',' + points[0].y + 'h28"/>'
        : '';
    this.comparison.innerHTML = line;
  }

  drawMarks(g, positions, compare, separation) {
    const groups = new Map();
    const scope = this.session ? compare : this.map.nodes;
    const groupKey = point => point.x + ',' + point.y;
    for (const node of scope) {
      const key = groupKey(positions.get(node.id));
      const group = groups.get(key) ?? [];
      group.push(node);
      groups.set(key, group);
    }

    for (const node of this.map.nodes) {
      let button = this.buttons.get(node.id);
      const isNew = !button;
      if (isNew) {
        button = document.createElement('button');
        button.className = 'node';
        button.dataset.node = node.id;
        if (node.role === 'source') button.dataset.role = 'source';
        button.innerHTML = '<span class="node-dot">' + checkmark + '</span><span class="stack-count"></span><span class="node-label"></span>';
        button.addEventListener('click', () => {
          const ids = button.relatedIds;
          if (ids.length > 1) this.callbacks.chooseOverlap(ids);
          else this.callbacks.select(node.id);
        });
        this.buttons.set(node.id, button);
        this.marks.append(button);
        if (this.animateNew) button.classList.add('new-node');
      }

      const { x, y } = positions.get(node.id);
      const group = groups.get(groupKey({ x, y })) ?? [node];
      const shown = (!this.session || node.sessionId === this.session) && group[0] === node;
      const inside = x >= g.left - 7 && x <= g.right + 7 && y >= g.top - 7 && y <= g.bottom + 7;
      const active = group.some(item => item.id === this.selected);
      const dim = !this.session && Boolean(this.focus) && !group.some(item => this.focus.has(item.id));
      button.relatedIds = group.map(item => item.id);
      button.classList.toggle('suppressed', !shown || !inside);
      button.classList.toggle('dimmed', dim);
      button.classList.toggle('selected', active);
      button.classList.toggle('stacked', group.length > 1);
      button.classList.toggle('show-label', Boolean(this.session) || separation >= 69 || active);
      button.tabIndex = shown && inside ? 0 : -1;
      button.setAttribute('aria-hidden', String(!shown || !inside));
      button.dataset.state = (active && group.find(item => item.id === this.selected) || node).state;
      button.setAttribute('aria-label', group.length > 1
        ? t('{count} recommendations at this point', { count: group.length })
        : t('{title}, {state}', { title: t(node.title), state: t(node.state) }));
      button.setAttribute('aria-pressed', String(active));
      button.title = group.length > 1 ? button.getAttribute('aria-label') : t(node.title);
      button.style.transform = 'translate(' + x + 'px,' + y + 'px) translate(-50%, -50%)';
      button.style.setProperty('--label-width', Math.max(56, Math.min(126, this.session ? (g.width < 540 ? 85 : 120) : separation - 10)) + 'px');
      button.style.setProperty('--label-shift', clamp(x, 60, g.width - 60) - x + 'px');
      button.querySelector('.stack-count').textContent = group.length > 1 ? group.length : '';
      const activeNode = group.find(item => item.id === this.selected) ?? node;
      button.style.setProperty('--origin', nodeColor(this.map, activeNode));
      button.querySelector('.node-label').textContent = group.length > 1 && !active
        ? t('{count} recommendations', { count: group.length }) : t(activeNode.title);
    }
    this.animateNew = false;
  }

  bindGestures() {
    const stage = this.stage;
    let blockedClick = false;
    let dragging = false;

    stage.addEventListener('pointerdown', event => {
      if (this.session || event.button !== 0 || event.target.closest('.session-tick')) return;
      if (!this.pointers.size) blockedClick = false;
      this.pointers.set(event.pointerId, {
        x: event.clientX, y: event.clientY, startX: event.clientX, startY: event.clientY,
      });
    });

    stage.addEventListener('pointermove', event => {
      const pointer = this.pointers.get(event.pointerId);
      if (!pointer) return;
      const before = { ...pointer };
      pointer.x = event.clientX;
      pointer.y = event.clientY;
      const other = [...this.pointers.entries()].find(([id]) => id !== event.pointerId);
      if (!dragging && !other && Math.hypot(pointer.x - pointer.startX, pointer.y - pointer.startY) < 6) return;
      dragging = blockedClick = true;
      stage.classList.add('dragging');
      if (!stage.hasPointerCapture(event.pointerId)) stage.setPointerCapture(event.pointerId);
      const g = this.geometry();
      if (other) {
        const [, second] = other;
        const previous = Math.hypot(before.x - second.x, before.y - second.y);
        const next = Math.hypot(pointer.x - second.x, pointer.y - second.y);
        const rect = stage.getBoundingClientRect();
        if (previous > 3 && next > 3) {
          this.zoomAt(next / previous, (pointer.x + second.x) / 2 - rect.left, (pointer.y + second.y) / 2 - rect.top);
        }
      }
      const view = this.bounds(this.view, g);
      const delta = other ? .5 : 1;
      this.setView({
        ...view,
        x: view.x - (pointer.x - before.x) * delta / (g.xScale * view.zoom),
        y: view.y + (pointer.y - before.y) * delta / (g.yScale * view.zoom),
      });
    });

    const end = event => {
      this.pointers.delete(event.pointerId);
      if (!this.pointers.size) {
        dragging = false;
        stage.classList.remove('dragging');
      }
    };
    stage.addEventListener('pointerup', end);
    stage.addEventListener('pointercancel', end);
    stage.addEventListener('lostpointercapture', end);
    stage.addEventListener('pointerleave', event => {
      if (!stage.hasPointerCapture(event.pointerId)) end(event);
    });
    stage.addEventListener('click', event => {
      if (!blockedClick || !event.detail) return;
      blockedClick = false;
      event.stopImmediatePropagation();
      event.preventDefault();
    }, true);

    stage.addEventListener('wheel', event => {
      if (this.session) return;
      const g = this.geometry();
      const view = this.bounds(this.view, g);
      const factor = [1, 16, g.width][event.deltaMode] ?? 1;
      if (event.ctrlKey || event.metaKey) {
        event.preventDefault();
        const rect = stage.getBoundingClientRect();
        this.zoomAt(Math.exp(-event.deltaY * factor * .005), event.clientX - rect.left, event.clientY - rect.top);
      } else if (event.deltaX || event.shiftKey) {
        event.preventDefault();
        this.setView({ ...view, x: view.x + (event.deltaX || event.deltaY) * factor / (g.xScale * view.zoom) });
      }
    }, { passive: false });
  }
}
