import { assignOrigins, recommendationId } from './model.js';

const key = (mapId, segment) => 'roundtable-prototype:v1:' + mapId + ':' + segment;

export function loadLocal(mapId, segment, fallback, storage) {
  try {
    return JSON.parse((storage ?? globalThis.localStorage).getItem(key(mapId, segment))) ?? fallback;
  } catch {
    return fallback;
  }
}

export function saveLocal(mapId, segment, value, storage) {
  try {
    (storage ?? globalThis.localStorage).setItem(key(mapId, segment), JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

function storeMap(data, { nodes, ...map }) {
  data.maps[map.id] = { ...map, placements: nodes.map(node => {
    const { id, sessionId, parentId, originId, role, color, ...recommendation } = node;
    if (role === 'source') return { id, sessionId, parentId, originId, role, color };
    data.recommendations[id] ??= recommendation;
    return { id, sessionId, parentId, originId };
  }) };
}

function migrateGraph(map) {
  const id = localId => localId && recommendationId(map.id, localId);
  const nodes = map.nodes.map(node => {
    const parent = map.nodes.find(item => item.id === node.parentId);
    const session = map.sessions.find(item => item.id === node.sessionId);
    return {
      ...node,
      id: id(node.id),
      parentId: id(node.parentId),
      originId: id(node.originId),
      ...(parent && session && { contentContext: { topic: session.topic, parentTitle: parent.title } }),
    };
  });
  return {
    ...map,
    sessions: map.sessions.map(session => ({ ...session, parentId: id(session.parentId) })),
    origins: assignOrigins(nodes.filter(node => !node.parentId).map(node => node.id)),
    nodes,
  };
}

export function createMapRepository(seed, storage) {
  const segment = 'catalog';
  function read() {
    const saved = loadLocal(seed.id, segment, null, storage);
    if (saved) return saved;

    const data = { maps: {}, recommendations: {} };
    storeMap(data, migrateGraph(loadLocal(seed.id, 'graph', seed, storage)));
    // Maps created by the previous prototype each used a separate graph key.
    try {
      const browserStorage = storage ?? globalThis.localStorage;
      for (let i = 0; i < browserStorage.length; i++) {
        const match = /^roundtable-prototype:v1:(map-[^:]+):graph$/.exec(browserStorage.key(i));
        if (!match) continue;
        const map = loadLocal(match[1], 'graph', null, browserStorage);
        if (map?.id === match[1]) storeMap(data, migrateGraph(map));
      }
    } catch {
      // The demo map is still available when the browser blocks storage.
    }
    saveLocal(seed.id, segment, data, storage);
    return data;
  }

  return {
    storageKey: key(seed.id, segment),
    list() {
      const data = read();
      return Object.values(data.maps).map(({ id, title, sessions, sourceNodeId }) => ({
        id, title, sessionCount: sessions.length,
        sourceTitle: data.recommendations[sourceNodeId]?.title,
      }));
    },
    get(id) {
      const data = read();
      if (!Object.hasOwn(data.maps, id)) return null;
      const { placements, ...map } = data.maps[id];
      const sourceLocked = data.maps[map.sourceMapId]?.sessions.some(session => session.parentId === map.sourceNodeId);
      return {
        ...map,
        nodes: placements.map(placement => ({
          ...data.recommendations[placement.id],
          ...placement,
          ...(placement.role === 'source' && { sourceLocked: Boolean(sourceLocked) }),
        })),
      };
    },
    save(map, taskId) {
      const data = read();
      if (taskId) {
        const node = map.nodes.find(item => item.id === taskId);
        Object.assign(data.recommendations[taskId], { state: node.state, note: node.note });
      } else {
        const saved = data.maps[map.id];
        // A stale continuation must not reuse IDs already committed by another tab.
        if (saved && map.sessions.length !== saved.sessions.length + 1) return false;
        storeMap(data, map);
      }
      return saveLocal(seed.id, segment, data, storage);
    },
  };
}
