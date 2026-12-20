import { appendSession, assignOrigins, saveCompletionNote, seedMapId, setTaskState } from './model.js';

export const mentors = {
  mira: { name: 'Mira Chen', specialty: 'ML Foundations' },
  noah: { name: 'Noah Rivera', specialty: 'Research Methods' },
  leah: { name: 'Leah Park', specialty: 'Software Engineering' },
};

const score = (priority, benefit, minimum, estimated, maximum) => ({
  priority, benefit, time: { minimum, estimated, maximum },
});

const rec = (mentorId, title, content) => ({ mentorId, title, content });

function batch(topic, rows) {
  return { topic, suggestions: rows.map(row => row[0]), evaluations: rows.map(row => row[1]) };
}

export function seedMap() {
  const mapId = seedMapId;
  const initialSessionId = 's1';
  const initial = batch('Starting points', [
    [rec('mira', 'Build ML foundations', 'Implement a linear classifier on a small labeled dataset. Explain the loss, the train/validation split, and the failure cases in a short notebook.'), score(90, 90, 5, 8, 12)],
    [rec('noah', 'Read papers actively', 'Read two accessible ML papers and write a one-page comparison of their assumptions, evidence, and limitations.'), score(60, 74, 2, 5, 8)],
    [rec('leah', 'Set up an experiment repo', 'Create a Python experiment template with pinned dependencies, a command-line entry point, and a minimal README.'), score(29, 80, 2, 4, 7)],
  ]);
  let map = {
    id: mapId, title: 'Machine Learning Path', initialSessionId,
    origins: assignOrigins(initial.suggestions.map((_, i) => 's1-' + (i + 1))),
    sessions: [{ id: initialSessionId, mapId, index: 1, parentId: null, topic: initial.topic }],
    nodes: initial.suggestions.map((suggestion, i) => {
      const id = 's1-' + (i + 1);
      return {
        ...suggestion, id, sessionId: initialSessionId, parentId: null, originId: id,
        evaluation: initial.evaluations[i], state: 'Completed',
      };
    }),
  };
  map = saveCompletionNote(map, 's1-1', 'Implemented logistic regression and documented two failure cases on the validation split.');
  map = appendSession(map, 's1-1', batch('Model baselines', [
    [rec('mira', 'Reproduce a baseline', 'Reproduce a published image-classification baseline on a small dataset. Fix the split and random seed, then report accuracy and where the model falls short.'), score(78, 88, 6, 9, 14)],
    [rec('noah', 'Audit the dataset', 'Review class balance and label quality. Save representative failures and flag possible leakage between training and test examples.'), score(49, 62, 1, 3, 5)],
    [rec('leah', 'Package the pipeline', 'Add a configuration file and a single command that runs the preprocessing and training steps from a clean checkout.'), score(22, 76, 5, 12, 18)],
  ]));
  map = setTaskState(map, 's2-1', 'Completed');
  map = saveCompletionNote(map, 's2-1', 'Matched the reference within 1.4 points. Most errors came from low-light inputs.');
  map = setTaskState(map, 's2-2', 'Current');
  map = appendSession(map, 's2-1', batch('Error analysis', [
    [rec('mira', 'Run an ablation study', 'Remove one augmentation at a time and compare results across three random seeds. Report the score changes and run-to-run variation.'), score(92, 90, 5, 9, 15)],
    [rec('noah', 'Compare failure clusters', 'Group errors by lighting and class frequency. Select representative examples and write a short explanation for each group.'), score(65, 82, 2, 4, 7)],
    [rec('leah', 'Write a model card', 'Document the baseline, intended use, known limitations, training data, and evaluation split in one shared file.'), score(34, 70, 2, 3, 5)],
  ]));
  map = setTaskState(map, 's3-1', 'Current');
  map = setTaskState(map, 's3-3', 'Completed');
  map = appendSession(map, 's1-2', batch('Literature review', [
    [rec('noah', 'Build a reading matrix', 'Record the task, dataset, baseline, evidence, and limitations for four papers in a comparison table.'), score(76, 83, 3, 6, 10)],
    [rec('mira', 'Map open questions', 'Use the reading matrix to derive two testable questions and connect each to a small, feasible experiment.'), score(50, 92, 5, 11, 19)],
    [rec('leah', 'Set up paper tracking', 'Organize references and notes by topic. Link every claim in your notes to the paper page or figure that supports it.'), score(21, 54, 1, 2, 4)],
  ]));
  map = setTaskState(map, 's4-1', 'Current');
  map = appendSession(map, 's1-1', batch('Deep learning', [
    [rec('mira', 'Train a small CNN', 'Train a compact CNN on the same data split. Compare learning curves and per-class recall with the original classifier.'), score(85, 94, 7, 12, 20)],
    [rec('noah', 'Measure data efficiency', 'Repeat training with 25%, 50%, and 100% of the labeled data. Plot quality against sample count.'), score(59, 79, 4, 8, 14)],
    [rec('leah', 'Automate training logs', 'Log the configuration and results for each run and export a table that can reproduce every comparison.'), score(30, 66, 2, 4, 6)],
  ]));
  return map;
}

export function mockNewSession(id, initialInput) {
  return {
    id,
    title: 'Academic Development Plan',
    initialInput,
    ...batch('Study plan', [
      [rec('mira', 'Choose a learning milestone', 'Choose one machine learning concept to master this week. Implement a small example and write down how you will know you understand it.'), score(86, 84, 2, 4, 7)],
      [rec('noah', 'Compare two research papers', 'Pick two papers about the same question. Compare their methods, main findings, and one limitation in a short table.'), score(60, 77, 3, 6, 9)],
      [rec('leah', 'Build a reproducible exercise', 'Create a small project with pinned dependencies and a one-command run. Document the expected output and verify it from a clean checkout.'), score(35, 90, 5, 8, 12)],
    ]),
  };
}

export function mockForkSession(id, initialInput, sourceNodeId) {
  return {
    id,
    title: 'Explore “{title}”',
    initialInput,
    sourceNodeId,
    ...batch('Explore the obstacle', [
      [rec('mira', 'Isolate the obstacle', 'Reproduce the point where progress stops with the smallest workable example. Record what you expected and what happened.'), score(84, 89, 1, 3, 5)],
      [rec('noah', 'Compare alternative approaches', 'Sketch two ways around the obstacle. Compare their assumptions and choose one experiment that will help you decide.'), score(57, 82, 2, 5, 8)],
      [rec('leah', 'Build a minimal workaround', 'Try one small change that lets you resume the task. Record the steps, the result, and when the workaround stops helping.'), score(31, 91, 4, 7, 11)],
    ]),
  };
}

const followUps = [
  ['Learning curves', 'Sample efficiency'],
  ['Research synthesis', 'Competing hypotheses'],
  ['Reproducibility', 'Experiment tracking'],
];

export function mockFollowUp(map, parent, initialInput) {
  const previous = map.sessions.filter(session => session.parentId === parent.id).length;
  const topics = followUps[(map.origins[parent.originId].index - 1) % followUps.length];
  const topic = topics[previous % topics.length];
  return {
    ...batch(topic, [
      [rec('noah', 'Define a follow-up question', 'For ' + topic.toLowerCase() + ', review the outcome of “' + parent.title + '” and write one testable question with a success criterion.'), score(83, 75, 1, 3, 5)],
      [rec('mira', 'Run a controlled comparison', 'Choose one variable to change and keep the remaining settings fixed. Compare against the prior result and record the biggest source of uncertainty.'), score(58, 90, 4, 7, 12)],
      [rec('leah', 'Record the experiment', 'Record configurations, artifacts, and results in a repeatable run log. Write down one concrete next step.'), score(29, 69, 2, 5, 8)],
    ]),
    initialInput,
  };
}
