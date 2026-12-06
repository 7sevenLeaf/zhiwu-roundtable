import { scriptedText, speakerOrder, topicReply } from './data.js';

export class Roundtable {
  active = null;

  #timer;
  #started = false;
  #orderIndex;
  #nextId;
  #scriptCounts;
  #onChange;
  #ids;
  #order;
  #topic;
  #scripted;
  #limit;
  ending = false;

  constructor(record, onChange) {
    const state = record.snapshot ?? {};
    this.messages = (state.messages ?? []).map(message => ({ ...message }));
    this.auto = !record.endedAt && (state.auto ?? true);
    this.ending = !record.endedAt && Boolean(state.ending);
    this.active = !record.endedAt ? this.messages.find(message => message.status !== 'complete') ?? null : null;
    this.stage = record.endedAt ? 'ended' : this.active
      ? this.active.status === 'thinking' ? 'thinking' : 'speaking'
      : this.auto ? 'selecting' : 'paused';
    this.controlled = record.endedAt ? null : state.controlled ?? null;
    this.#limit = record.roundLimit;
    this.#ids = record.ids;
    this.#order = speakerOrder.filter(id => record.ids.includes(id));
    this.#topic = record.topic;
    this.#scripted = record.scripted;
    this.#orderIndex = state.orderIndex ?? 0;
    this.#nextId = state.nextId ?? this.messages.length + 1;
    this.#scriptCounts = { ...state.scriptCounts };
    this.#onChange = onChange;
  }

  start() {
    if (this.#started || this.stage === 'ended') return;
    this.#started = true;
    if (this.active) {
      const active = this.active;
      this.#schedule(() => this.#stream(active), active.status === 'thinking' ? 1150 : 65);
      return;
    }
    if (this.ending || this.messages.length >= this.#limit) {
      this.#finish();
      return;
    }
    if (this.auto) this.#schedule(() => this.#begin(), this.messages.length ? 4300 : 750);
  }

  dispose() {
    clearTimeout(this.#timer);
  }

  snapshot() {
    const messages = this.messages.map(message => ({ ...message }));
    return { messages, auto: this.auto, controlled: this.controlled, orderIndex: this.#orderIndex,
      nextId: this.#nextId, ending: this.ending, scriptCounts: { ...this.#scriptCounts } };
  }

  get locked() { return this.ending || this.stage === 'ended'; }
  get canSend() { return !this.locked && Boolean(this.controlled) && this.messages.length < this.#limit; }

  end() {
    if (this.locked) return;
    this.ending = true;
    this.auto = false;
    if (this.active) this.#emit();
    else this.#finish();
  }

  #finish() {
    this.dispose();
    this.ending = false;
    this.auto = false;
    this.controlled = null;
    this.stage = 'ended';
    this.#emit('ended');
  }

  setAuto(enabled) {
    if (this.locked || enabled === this.auto) return;
    this.auto = enabled;
    if (!enabled && ['selecting', 'completed'].includes(this.stage)) {
      this.#pause();
    } else if (enabled && this.stage === 'paused') {
      this.#select();
    } else {
      this.#emit();
    }
  }

  step(agentId) {
    if (this.locked || this.stage !== 'paused' || this.auto || (agentId && (agentId === this.controlled || !this.#ids.includes(agentId)))) return;
    this.#begin(agentId);
  }

  takeControl(agentId) {
    if (this.locked || this.controlled || !this.#ids.includes(agentId)) return;
    this.controlled = agentId;
    if (this.active?.agentId !== agentId) {
      this.#emit();
      return;
    }
    if (this.stage === 'thinking') {
      const removed = this.active;
      this.messages = this.messages.filter(message => message !== removed);
      this.messages.forEach((message, index) => { message.turn = index + 1; });
      this.active = null;
      this.#emit('reset');
      if (this.auto) this.#select(850);
      else this.#pause();
      return;
    }
    this.active.fullText = this.active.text;
    this.#complete(this.active);
  }

  releaseControl() {
    if (!this.controlled) return;
    this.controlled = null;
    this.#emit();
  }

  send(text) {
    const content = text.trim();
    if (!this.canSend || !content) return false;
    const message = this.#append(this.controlled, content, 'human', 'complete');
    this.#emit('add', message);
    if (this.messages.length >= this.#limit) this.end();
    return true;
  }

  #emit(type = 'state', message = null) {
    this.#onChange({ type, message });
  }

  #schedule(callback, delay) {
    clearTimeout(this.#timer);
    this.#timer = setTimeout(() => {
      callback();
    }, delay);
  }

  #pause() {
    clearTimeout(this.#timer);
    this.stage = 'paused';
    this.#emit();
  }

  #select(delay = 1650) {
    this.stage = 'selecting';
    this.#emit();
    this.#schedule(() => this.#begin(), delay);
  }

  #nextSpeaker() {
    for (let i = 0; i < this.#order.length; i += 1) {
      const agentId = this.#order[this.#orderIndex++ % this.#order.length];
      if (agentId !== this.controlled) return agentId;
    }
    return null;
  }

  #append(agentId, fullText, source, status) {
    const message = {
      id: `turn-${this.#nextId++}`,
      turn: this.messages.length + 1,
      agentId, fullText, source, status,
      text: status === 'complete' ? fullText : '',
    };
    this.messages.push(message);
    return message;
  }

  #begin(agentId = this.#nextSpeaker()) {
    if (this.messages.length >= this.#limit) { this.#finish(); return; }
    if (!agentId) {
      this.auto = false;
      this.#pause();
      return;
    }
    const count = this.#scriptCounts[agentId] ?? 0;
    const text = this.#scripted
      ? scriptedText(agentId, count)
      : topicReply(agentId, count, this.#topic, !this.messages.length);
    const message = this.#append(agentId, text, 'ai', 'thinking');
    this.#scriptCounts[agentId] = count + 1;
    this.active = message;
    this.stage = 'thinking';
    this.#emit('add', message);
    this.#schedule(() => this.#stream(message), 1150);
  }

  #stream(message) {
    this.stage = 'speaking';
    message.status = 'streaming';
    const characters = Array.from(message.fullText);
    let cursor = Array.from(message.text).length;

    const tick = () => {
      cursor = Math.min(cursor + 3, characters.length);
      message.text = characters.slice(0, cursor).join('');
      if (cursor < characters.length) {
        this.#emit('update', message);
        this.#schedule(tick, 65);
        return;
      }

      this.#complete(message);
    };
    tick();
  }

  #complete(message) {
    message.status = 'complete';
    this.active = null;
    this.stage = 'completed';
    this.#emit('update', message);
    if (this.ending || this.messages.length >= this.#limit) this.#finish();
    else if (this.auto) this.#schedule(() => this.#select(), 650);
    else this.#pause();
  }
}
