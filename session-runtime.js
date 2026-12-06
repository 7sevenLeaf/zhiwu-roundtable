import { Roundtable } from './simulation.js';
import { buildReport, reportState } from './reports.js';
import { demo, saveDemo } from './store.js';

const generationTime = 2600;

export function sessionRuntime(onChange) {
  const rooms = new Map();
  const reports = new Map();

  function generate(record) {
    if (!record.endedAt || reports.has(record.id) || reportState(record) === 'completed') return;
    const failFirst = Boolean(record.report?.failFirst);
    record.report = { status: 'generating', failFirst };
    saveDemo();
    reports.set(record.id, setTimeout(() => {
      reports.delete(record.id);
      try { record.report = failFirst ? { status: 'failed' } : buildReport(record); }
      catch { record.report = { status: 'failed' }; }
      saveDemo();
      onChange(record, { type: 'report' });
    }, generationTime));
    onChange(record, { type: 'report' });
  }

  function room(record) {
    if (rooms.has(record.id)) return rooms.get(record.id);
    const engine = new Roundtable(record, change => {
      const state = `${engine.auto}:${engine.controlled}:${engine.ending}`;
      if (state !== entry.state || change.type === 'add' || change.type === 'reset' || change.message?.status === 'complete' || change.type === 'ended') {
        entry.state = state;
        record.snapshot = engine.snapshot();
        if (change.type === 'ended') {
          record.endedAt = Date.now();
          record.report = { status: 'not-started' };
        }
        saveDemo();
      }
      if (change.type === 'ended') generate(record);
      onChange(record, change);
    });
    const entry = { engine, state: '', view: null };
    rooms.set(record.id, entry);
    return entry;
  }

  function start() {
    for (const record of demo.sessions) {
      if (record.endedAt) {
        if (['generating', 'not-started'].includes(reportState(record))) generate(record);
      } else room(record).engine.start();
    }
  }

  function remove(record) {
    rooms.get(record.id)?.engine.dispose();
    rooms.delete(record.id);
    clearTimeout(reports.get(record.id));
    reports.delete(record.id);
  }

  function checkpoint() {
    for (const record of demo.sessions) {
      if (rooms.has(record.id)) record.snapshot = rooms.get(record.id).engine.snapshot();
    }
    saveDemo();
  }

  return { room, start, generate, remove, checkpoint };
}
