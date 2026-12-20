/** @typedef {{minimum: number, estimated: number, maximum: number}} TimeEstimate */
/** @typedef {{priority: number, benefit: number, time: TimeEstimate}} Evaluation */
/** @typedef {{id: string, mentorId: string, title: string, content: string, evaluation: Evaluation, state: string, note?: string}} Recommendation */
/** @typedef {{id: string, sessionId: string | null, parentId: string | null, originId: string | null, role?: 'source', color?: string}} MapPlacement */

export const seedMapId = 'machine-learning-path';
const originStyles = [
  { label: 'ML foundations', color: '#6951c9' },
  { label: 'Research practice', color: '#168576' },
  { label: 'Engineering', color: '#bd6347' },
  { label: 'Origin {index}', color: '#356ca7' },
  { label: 'Origin {index}', color: '#a04a82' },
];

export function assignOrigins(rootIds, sourceColor) {
  const available = originStyles.filter(origin => origin.color !== sourceColor);
  return Object.fromEntries(rootIds.map((id, i) => [id, {
    label: sourceColor ? 'Origin {index}' : originStyles[i]?.label ?? 'Origin {index}',
    index: i + 1,
    color: available[i]?.color ?? 'hsl(' + (i * 137.508 % 360) + ' 54% 41%)',
  }]));
}

export function recommendationId(mapId, localId) {
  return mapId === seedMapId ? localId : mapId + ':' + localId;
}

export function nodeColor(map, node) {
  return node.role === 'source' ? node.color : map.origins[node.originId].color;
}

export function relationships(map) {
  const continuation = map.nodes.filter(node => node.parentId).map(node => ({
    type: 'continuation', from: node.parentId, to: node.id, originId: node.originId,
  }));
  const reference = map.sourceNodeId ? Object.keys(map.origins).map(id => ({
    type: 'reference', from: map.sourceNodeId, to: id, originId: id,
  })) : [];
  return [...reference, ...continuation];
}

export const states = ['Pending', 'Current', 'Completed'];

export function completionLocked(map, nodeId) {
  return Boolean(map.nodes.find(node => node.id === nodeId)?.sourceLocked)
    || map.sessions.some(session => session.parentId === nodeId);
}

export function setTaskState(map, nodeId, state) {
  const node = map.nodes.find(item => item.id === nodeId);
  if (!node || !states.includes(state)) throw new Error('Invalid task state.');
  if (node.state === 'Completed' && state !== 'Completed' && completionLocked(map, nodeId)) {
    throw new Error('A task with follow-up sessions stays completed.');
  }
  return { ...map, nodes: map.nodes.map(item => item === node ? { ...item, state } : item) };
}

export function saveCompletionNote(map, nodeId, note) {
  return {
    ...map,
    nodes: map.nodes.map(node => node.id === nodeId && node.state === 'Completed'
      ? { ...node, note: note.trim() }
      : node),
  };
}

export function continueInput(node, translate = message => message) {
  return [
    translate('I completed the following recommendation:'),
    node.content,
    node.note && translate('Outcome: ') + node.note,
    translate('What should I work on next?'),
  ].filter(Boolean).join('\n\n');
}

export function validEvaluation({ priority, benefit, time }) {
  return [priority, benefit].every(score => Number.isFinite(score) && score >= 0 && score <= 100)
    && [time.minimum, time.estimated, time.maximum].every(Number.isFinite)
    && time.minimum >= 0 && time.minimum <= time.estimated && time.estimated <= time.maximum;
}

/** Create a map from every recommendation in a completed standalone session. */
export function createDevelopmentMap({ id, title, topic, initialInput, suggestions, evaluations, sourceNodeId }, sourceMap) {
  if (!suggestions.length || suggestions.length !== evaluations.length || !evaluations.every(validEvaluation)) {
    throw new Error('Every suggestion requires a valid evaluation.');
  }
  const mapId = 'map-' + id;
  const sessionId = 's1';
  const source = sourceNodeId && sourceMap?.nodes.find(node => node.id === sourceNodeId);
  if (sourceNodeId && (!source || source.role === 'source')) throw new Error('Choose a recommendation in the source map.');
  const nodes = suggestions.map(({ title, content, mentorId }, i) => {
    const nodeId = recommendationId(mapId, sessionId + '-' + (i + 1));
    return {
      id: nodeId,
      sessionId,
      parentId: null,
      originId: nodeId,
      title,
      content,
      mentorId,
      evaluation: evaluations[i],
      state: 'Pending',
    };
  });
  const sourceColor = source ? nodeColor(sourceMap, source) : undefined;
  return {
    id: mapId,
    title,
    initialSessionId: sessionId,
    origins: assignOrigins(nodes.map(node => node.id), sourceColor),
    sessions: [{ id: sessionId, mapId, index: 1, parentId: null, topic, initialInput, sourceSessionId: id,
      ...(source && { sourceNodeId }) }],
    nodes: source ? [{ id: sourceNodeId, role: 'source', sessionId: null, parentId: null, originId: null, color: sourceColor }, ...nodes] : nodes,
    ...(source && { sourceNodeId, sourceMapId: sourceMap.id }),
  };
}

/** Append mentor suggestions and the evaluator's complete, session-scoped batch together. */
export function appendSession(map, parentId, { topic, initialInput, suggestions, evaluations }) {
  const parent = map.nodes.find(node => node.id === parentId);
  if (parent?.state !== 'Completed' || parent.role === 'source') throw new Error('Complete this task to continue.');
  if (!suggestions.length || suggestions.length !== evaluations.length || !evaluations.every(validEvaluation)) {
    throw new Error('Every suggestion requires a valid evaluation.');
  }
  const index = map.sessions.length + 1;
  const id = 's' + index;
  const session = { id, mapId: map.id, index, parentId, topic, initialInput };
  const nodes = suggestions.map(({ title, content, mentorId }, i) => ({
    id: recommendationId(map.id, id + '-' + (i + 1)),
    sessionId: id,
    parentId,
    originId: parent.originId,
    title,
    content,
    mentorId,
    evaluation: evaluations[i],
    contentContext: { topic, parentTitle: parent.title },
    state: 'Pending',
  }));
  return { ...map, sessions: [...map.sessions, session], nodes: [...map.nodes, ...nodes] };
}

export function restoreFocus(map, filter) {
  if (filter?.type !== 'origin' && filter?.type !== 'path') return filter;
  const known = new Set(filter.type === 'origin' ? Object.keys(map.origins)
    : map.nodes.filter(node => node.role !== 'source').map(node => node.id));
  const targets = (filter.targets ?? [])
    .map(id => known.has(id) ? id : recommendationId(map.id, id))
    .filter(id => known.has(id));
  return targets.length ? { ...filter, targets: [...new Set(targets)] } : null;
}

export function focusNodes(map, filter) {
  if (!filter) return null;
  const focused = new Set();
  const nodes = map.nodes.filter(node => node.role !== 'source');
  const byId = new Map(nodes.map(node => [node.id, node]));

  function addAncestors(id) {
    for (let node = byId.get(id); node; node = byId.get(node.parentId)) focused.add(node.id);
  }

  if (filter.type === 'origin') {
    const targets = new Set(filter.targets);
    for (const node of nodes) if (targets.has(node.originId)) focused.add(node.id);
  } else if (filter.type === 'current') {
    for (const node of nodes) if (node.state === 'Current') addAncestors(node.id);
  } else if (filter.type === 'completed') {
    for (const node of nodes) if (node.state === 'Completed') focused.add(node.id);
  } else {
    const targets = new Set(filter.targets.filter(id => byId.has(id)));
    const descendants = new Set(targets);
    for (const id of targets) {
      if (filter.scope === 'descendants') focused.add(id);
      else addAncestors(id);
    }
    if (filter.scope !== 'ancestors') {
      // Sessions are appended in creation order, so parents precede their children.
      for (const node of nodes) {
        if (!descendants.has(node.parentId)) continue;
        descendants.add(node.id);
        focused.add(node.id);
      }
    }
  }
  const source = map.nodes.find(node => node.role === 'source');
  if (source && (focused.size || (filter.type === 'current' && source.state === 'Current')
    || (filter.type === 'completed' && source.state === 'Completed'))) {
    focused.add(source.id);
  }
  return focused;
}

export function paretoFrontier(nodes) {
  const cost = node => node.evaluation.time.estimated;
  const benefit = node => node.evaluation.benefit;
  return nodes.filter(node => !nodes.some(other =>
    cost(other) <= cost(node) && benefit(other) >= benefit(node)
    && (cost(other) < cost(node) || benefit(other) > benefit(node))
  )).sort((a, b) => cost(a) - cost(b) || benefit(a) - benefit(b));
}
