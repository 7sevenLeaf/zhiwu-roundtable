import assert from 'node:assert/strict';
import test from 'node:test';
import { mockFollowUp, mockForkSession, mockNewSession, seedMap } from './fixtures.js';
import { appendSession, completionLocked, continueInput, createDevelopmentMap, focusNodes, nodeColor, paretoFrontier, relationships, restoreFocus, saveCompletionNote, setTaskState, validEvaluation } from './model.js';
import { createMapRepository, saveLocal } from './storage.js';

test('seed map is a chronological forest of complete, session-relative evaluations', () => {
  const map = seedMap();
  const byId = new Map(map.nodes.map(node => [node.id, node]));
  assert.deepEqual(map.sessions.map(session => session.index), [1, 2, 3, 4, 5]);
  assert.deepEqual(map.nodes.filter(node => node.parentId === null).map(node => node.id), ['s1-1', 's1-2', 's1-3']);
  assert.deepEqual(map.sessions.filter(session => session.parentId === 's1-1').map(session => session.index), [2, 5]);
  for (const node of map.nodes) {
    assert(validEvaluation(node.evaluation));
    const session = map.sessions.find(item => item.id === node.sessionId);
    assert.equal(node.parentId, session.parentId);
    let root = node;
    while (root.parentId) {
      const parent = byId.get(root.parentId);
      assert(parent && parent.state === 'Completed');
      assert(map.sessions.find(item => item.id === parent.sessionId).index
        < map.sessions.find(item => item.id === root.sessionId).index);
      root = parent;
    }
    assert.equal(root.sessionId, map.initialSessionId);
    assert.equal(node.originId, root.id);
  }
});

test('follow-ups append every scored suggestion, maintain one parent, and reuse origin', () => {
  const seed = seedMap();
  const parent = seed.nodes.find(node => node.id === 's1-1');
  const outcome = mockFollowUp(seed, parent, 'Edited session input');
  const next = appendSession(seed, parent.id, outcome);
  const repeated = appendSession(next, parent.id, mockFollowUp(next, parent, 'Another session'));
  assert.deepEqual(repeated.sessions.slice(-2).map(session => [session.index, session.parentId, session.initialInput]),
    [[6, parent.id, 'Edited session input'], [7, parent.id, 'Another session']]);
  assert.equal(next.nodes.length - seed.nodes.length, outcome.suggestions.length);
  for (const [i, node] of next.nodes.slice(seed.nodes.length).entries()) {
    assert.equal(node.sessionId, 's6');
    assert.equal(node.parentId, parent.id);
    assert.equal(node.originId, parent.originId);
    assert.equal(node.state, 'Pending');
    assert.deepEqual(node.evaluation, outcome.evaluations[i]);
  }
  assert.equal(new Set(repeated.nodes.map(node => node.id)).size, repeated.nodes.length);
  assert.throws(() => appendSession(seed, 's2-2', outcome), /Complete this task/);
  assert.throws(() => appendSession(seed, parent.id, { ...outcome, evaluations: [] }), /valid evaluation/);
  const invalid = { ...outcome.evaluations[0], time: { minimum: 5, estimated: 4, maximum: 6 } };
  assert.throws(() => appendSession(seed, parent.id, {
    ...outcome, evaluations: [invalid, ...outcome.evaluations.slice(1)],
  }), /valid evaluation/);
  assert.equal(seed.sessions.length, 5);
});

test('completion is reversible until a session is appended, and notes stay optional', () => {
  const seed = seedMap();
  assert(completionLocked(seed, 's1-1'));
  assert.throws(() => setTaskState(seed, 's1-1', 'Pending'), /stays completed/);
  assert(!completionLocked(seed, 's3-3'));
  const reopened = setTaskState(seed, 's3-3', 'Current');
  assert(reopened.nodes.filter(node => node.state === 'Current').length > 1);
  const completed = setTaskState(reopened, 's3-3', 'Completed');
  const parent = completed.nodes.find(node => node.id === 's3-3');
  assert(!parent.note);
  assert(continueInput(parent).includes(parent.content));
  assert(!continueInput(parent).includes('Outcome:'));
  const saved = saveCompletionNote(completed, parent.id, '  Published the model card. ');
  assert(continueInput(saved.nodes.find(node => node.id === parent.id)).includes('Outcome: Published the model card.'));
  const continued = appendSession(saved, parent.id, mockFollowUp(saved, parent, 'Follow-up'));
  assert.throws(() => setTaskState(continued, parent.id, 'Current'), /stays completed/);
});

test('filter scopes exclude siblings and union the results for multiple targets', () => {
  const map = seedMap();
  const path = (scope, ...targets) => focusNodes(map, { type: 'path', scope, targets });
  assert.deepEqual(path('ancestors', 's3-1'), new Set(['s3-1', 's2-1', 's1-1']));
  assert.deepEqual(path('descendants', 's2-1'), new Set(['s2-1', 's3-1', 's3-2', 's3-3']));
  assert.deepEqual(path('full', 's2-1'), new Set(['s1-1', 's2-1', 's3-1', 's3-2', 's3-3']));
  assert.deepEqual(path('full', 's2-1', 's4-1'),
    new Set(['s1-1', 's2-1', 's3-1', 's3-2', 's3-3', 's4-1', 's1-2']));
  assert.deepEqual(focusNodes(map, { type: 'origin', targets: ['s1-1', 's1-3'] }),
    new Set(map.nodes.filter(node => node.originId !== 's1-2').map(node => node.id)));
  assert.deepEqual(focusNodes(map, { type: 'current' }),
    new Set(['s2-2', 's1-1', 's3-1', 's2-1', 's4-1', 's1-2']));
  assert.deepEqual(focusNodes(map, { type: 'completed' }),
    new Set(map.nodes.filter(node => node.state === 'Completed').map(node => node.id)));
  assert.equal(focusNodes(map, null), null);
});

test('Pareto dominance requires one strict improvement and preserves exact ties', () => {
  const item = (id, estimated, benefit) => ({ id, evaluation: { benefit, time: { estimated } } });
  const candidates = [
    item('lower benefit', 2, 4), item('same cost, higher benefit', 2, 6),
    item('same benefit, higher cost', 4, 6), item('tie', 2, 6),
    item('high benefit', 8, 10), item('cheap', 0, 2),
  ];
  assert.deepEqual(paretoFrontier(candidates).map(node => node.id), [
    'cheap', 'same cost, higher benefit', 'tie', 'high benefit',
  ]);
  assert.deepEqual(paretoFrontier([]), []);
  const s2 = seedMap().nodes.filter(node => node.sessionId === 's2');
  assert.deepEqual(paretoFrontier(s2).map(node => node.id), ['s2-2', 's2-1']);
});

test('Pareto dominance uses estimated time even when the detail ranges overlap', () => {
  const s2 = seedMap().nodes.filter(node => node.sessionId === 's2');
  const longerRange = s2.map(node => ({
    ...node,
    evaluation: {
      ...node.evaluation,
      time: { ...node.evaluation.time, minimum: 0, maximum: 40 },
    },
  }));
  assert.deepEqual(paretoFrontier(longerRange).map(node => node.id), ['s2-2', 's2-1']);
});

test('a standalone session becomes a separate map only when all recommendations are adopted', () => {
  const original = seedMap();
  const session = mockNewSession('standalone-test', 'Plan a new learning goal.');
  assert(!Object.hasOwn(session, 'parentId'));
  assert(!Object.hasOwn(session, 'mapId'));
  assert(!Object.hasOwn(session, 'index'));

  const map = createDevelopmentMap(session);
  assert.notEqual(map.id, original.id);
  assert.equal(original.sessions.length, 5);
  assert.equal(original.nodes.length, 15);
  assert.deepEqual(map.sessions.map(item => [item.id, item.index, item.parentId, item.sourceSessionId]),
    [['s1', 1, null, session.id]]);
  assert.equal(map.sessions[0].initialInput, session.initialInput);
  assert.equal(map.nodes.length, session.suggestions.length);
  for (const [i, node] of map.nodes.entries()) {
    assert.equal(node.sessionId, 's1');
    assert.equal(node.parentId, null);
    assert.equal(node.originId, node.id);
    assert.equal(node.state, 'Pending');
    assert.equal(node.title, session.suggestions[i].title);
    assert.deepEqual(node.evaluation, session.evaluations[i]);
  }
  const completed = setTaskState(map, map.nodes[0].id, 'Completed');
  const parent = completed.nodes[0];
  const followed = appendSession(completed, parent.id, mockFollowUp(completed, parent, 'Next milestone'));
  assert.equal(followed.sessions.at(-1).index, 2);
  assert.equal(followed.sessions.at(-1).parentId, parent.id);
  assert.equal(followed.nodes.at(-1).originId, parent.id);
  assert.throws(() => createDevelopmentMap({ ...session, evaluations: [] }), /valid evaluation/);
});

function memoryStorage() {
  const entries = new Map();
  return {
    get length() { return entries.size; },
    key: index => [...entries.keys()][index],
    getItem: key => entries.get(key) ?? null,
    setItem: (key, value) => entries.set(key, value),
  };
}

test('a fork stores a single source reference and independent S1 origins and can continue at S2', () => {
  const original = seedMap();
  const storage = memoryStorage();
  const maps = createMapRepository(original, storage);
  const source = original.nodes.find(node => node.id === 's2-2');
  const session = mockForkSession('fork-test', 'Edited obstacle', source.id);
  assert(!Object.hasOwn(session, 'parentId'));
  assert.deepEqual(maps.list().map(map => map.id), [original.id]);

  const before = maps.get(original.id);
  const fork = createDevelopmentMap(session, original);
  assert(maps.save(fork));
  const map = maps.get(fork.id);
  const [reference, ...origins] = map.nodes;
  assert.equal(reference.id, source.id);
  assert.equal(reference.role, 'source');
  assert.equal(reference.sessionId, null);
  assert.equal(reference.originId, null);
  assert.equal(nodeColor(map, reference), nodeColor(original, source));
  assert.equal(map.sessions.length, 1);
  assert.equal(map.sessions[0].sourceNodeId, source.id);
  assert.equal(map.sessions[0].parentId, null);
  assert.equal(map.sessions[0].initialInput, 'Edited obstacle');
  assert.equal(new Set(map.nodes.map(node => nodeColor(map, node))).size, 4);
  assert.deepEqual(Object.keys(map.origins), origins.map(node => node.id));
  assert(origins.every(node => node.id === node.originId && node.sessionId === 's1' && node.parentId === null));
  assert.deepEqual(relationships(map), origins.map(node => ({
    type: 'reference', from: source.id, to: node.id, originId: node.id,
  })));
  assert.equal(maps.list().at(-1).sessionCount, 1);
  assert.equal(maps.list().at(-1).sourceTitle, source.title);

  const catalog = JSON.parse(storage.getItem(maps.storageKey));
  assert(!Object.hasOwn(catalog.maps[fork.id].placements[0], 'content'));
  assert.equal(Object.values(catalog.recommendations).filter(node => node.title === source.title).length, 1);
  assert.deepEqual(maps.get(original.id), before);

  const [root] = origins;
  const completed = setTaskState(map, root.id, 'Completed');
  const followed = appendSession(completed, root.id, mockFollowUp(completed, root, 'Continue the fork'));
  assert.equal(followed.sessions.at(-1).index, 2);
  assert(relationships(followed).filter(edge => edge.type === 'continuation').every(edge =>
    edge.from === root.id && edge.originId === root.id));
  const [child] = followed.nodes.filter(node => node.sessionId === 's2');
  const otherRoot = origins[1];
  assert.deepEqual(focusNodes(followed, { type: 'path', scope: 'descendants', targets: [child.id, otherRoot.id] }),
    new Set([child.id, otherRoot.id, source.id]));
  assert.deepEqual(focusNodes(followed, { type: 'origin', targets: [root.id] }),
    new Set([root.id, ...followed.nodes.filter(node => node.sessionId === 's2').map(node => node.id), source.id]));
  assert.deepEqual(focusNodes(followed, { type: 'path', scope: 'full', targets: [source.id] }), new Set());
});

test('source state and notes are shared and only real follow-ups lock completion', () => {
  const original = seedMap();
  const maps = createMapRepository(original, memoryStorage());
  const fork = createDevelopmentMap(mockForkSession('shared-test', 'Audit labels', 's2-2'), original);
  maps.save(fork);
  let map = maps.get(fork.id);
  const id = map.sourceNodeId;
  assert(!completionLocked(map, id));
  assert.deepEqual(focusNodes(map, { type: 'current' }), new Set([id]));
  assert.deepEqual(focusNodes(map, { type: 'completed' }), new Set());
  maps.save(setTaskState(map, id, 'Completed'), id);
  map = maps.get(fork.id);
  assert.deepEqual(focusNodes(map, { type: 'completed' }), new Set([id]));
  assert.deepEqual(focusNodes(map, { type: 'current' }), new Set());
  assert.throws(() => appendSession(map, id, mockNewSession('rejected', 'No source continuation')), /Complete this task/);
  assert.throws(() => createDevelopmentMap(mockForkSession('rejected', 'No source fork', id), map), /source map/);
  maps.save(saveCompletionNote(map, id, 'Found mislabeled cases.'), id);
  let owner = maps.get(original.id);
  let ownerNode = owner.nodes.find(node => node.id === id);
  assert.equal(ownerNode.state, 'Completed');
  assert.equal(ownerNode.note, 'Found mislabeled cases.');
  assert.equal(owner.sessions.length, original.sessions.length);
  assert(!completionLocked(owner, id));
  maps.save(setTaskState(owner, id, 'Current'), id);
  map = maps.get(fork.id);
  assert.equal(map.nodes[0].state, 'Current');
  maps.save(setTaskState(map, id, 'Completed'), id);
  owner = maps.get(original.id);
  ownerNode = owner.nodes.find(node => node.id === id);
  maps.save(appendSession(owner, id, mockFollowUp(owner, ownerNode, 'Real continuation')));
  map = maps.get(fork.id);
  assert(completionLocked(map, id));
  assert.throws(() => setTaskState(map, id, 'Pending'), /stays completed/);
  assert.equal(map.sessions.length, 1);
});

test('existing local graphs migrate without collisions or losing task state', () => {
  const storage = memoryStorage();
  const seed = seedMap();
  const legacy = {
    ...seed, id: 'map-older', title: 'An existing independent map',
    sessions: seed.sessions.map(session => ({ ...session, mapId: 'map-older' })),
    nodes: seed.nodes.map(node => ({ ...node })),
  };
  legacy.nodes.find(node => node.id === 's2-2').note = 'Previous local note.';
  saveLocal(legacy.id, 'graph', legacy, storage);
  const maps = createMapRepository(seed, storage);
  assert.equal(maps.list().length, 2);
  const migrated = maps.get(legacy.id);
  const node = migrated.nodes.find(node => node.id === 'map-older:s2-2');
  assert.equal(node.state, 'Current');
  assert.equal(node.note, 'Previous local note.');
  assert.equal(node.parentId, 'map-older:s1-1');
  assert.equal(node.originId, 'map-older:s1-1');
  assert.equal(migrated.sessions[1].parentId, node.parentId);
  assert.deepEqual(restoreFocus(migrated, { type: 'origin', targets: ['s1-1'] }).targets, ['map-older:s1-1']);
  assert.deepEqual(restoreFocus(migrated, { type: 'path', scope: 'full', targets: ['s2-2'] }).targets, [node.id]);
  assert.equal(maps.get(seed.id).nodes.find(node => node.id === 's2-2').note, undefined);
});

test('the seed opens even when the browser denies access to localStorage', () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  Object.defineProperty(globalThis, 'localStorage', { configurable: true, get() { throw new Error('Storage denied'); } });
  try {
    const seed = seedMap();
    const maps = createMapRepository(seed);
    assert.equal(maps.list().length, 1);
    assert.equal(maps.get(seed.id).nodes.length, seed.nodes.length);
    assert.equal(maps.save(seed), false);
  } finally {
    if (previous) Object.defineProperty(globalThis, 'localStorage', previous);
    else delete globalThis.localStorage;
  }
});

test('a stale continuation cannot overwrite an already committed session', () => {
  const seed = seedMap();
  const maps = createMapRepository(seed, memoryStorage());
  const firstParent = seed.nodes.find(node => node.id === 's1-1');
  const secondParent = seed.nodes.find(node => node.id === 's1-2');
  const first = appendSession(seed, firstParent.id, mockFollowUp(seed, firstParent, 'First'));
  const stale = appendSession(seed, secondParent.id, mockFollowUp(seed, secondParent, 'Stale'));
  assert(maps.save(first));
  assert(!maps.save(stale));
  const saved = maps.get(seed.id);
  assert.equal(saved.sessions.at(-1).parentId, firstParent.id);
  assert(saved.nodes.slice(-3).every(node => node.parentId === firstParent.id));
  assert.equal(saved.nodes.at(-3).content, first.nodes.at(-3).content);
});
