import { agents, initialMessages } from './data.js';

const key = 'roundtable:demo:v3';
const day = 86400000;

function seed() {
  const now = Date.now();
  const history = initialMessages();
  const other = (id, topic, ids, age, turns) => ({
    id, title: topic, topic, ids, date: now - age * day, pinned: false,
    snapshot: { auto: false, messages: turns.map(([agentId, text], i) => ({
      agentId, text, fullText: text, turn: i + 1, id: `turn-${i + 1}`, source: 'ai', status: 'complete',
    })) },
  });
  return [
    { id: 'demo', title: '科研还是工程？', topic: '科研还是工程？', ids: agents.map(agent => agent.id),
      date: now, pinned: false, scripted: true, roundLimit: 40, snapshot: { messages: history } },
    other('replication', '怎样做一个可复现的实验？', ['nancy', 'job', 'david'], 1, [
      ['nancy', '先把最小对照实验写清楚。固定随机种子之后，也要记录数据清洗的版本和排除规则。'],
      ['job', '我可以把数据处理和运行命令放进同一个脚本，让新同学在干净的环境里试一次。'],
      ['david', '我来做第一次独立复现，记录哪里读不懂、哪里需要额外依赖。'],
    ]),
    { ...other('prototype', '如何评价一个课堂原型？', ['alice', 'robert', 'nancy'], 9, [
      ['alice', '我们先观察学生能否独立完成任务，把求助次数和完成后的解释分开记录。'],
      ['robert', '第一轮只测流程，等原型稳定再测它对学习结果的影响。'],
      ['nancy', '同意。先定成功标准，避免看到数据之后才决定哪个指标算有效。'],
    ]), endedAt: now - 8 * day },
    { ...other('reading', '如何开始一轮论文阅读？', ['nancy', 'david'], 10, [
      ['david', '我想先弄清楚论文的实验是不是回答了作者提出的问题。'],
      ['nancy', '建议先并列抄下研究问题、实验设置和关键结果。读完后再标出哪条证据还缺。'],
    ]), endedAt: now - 9 * day, report: { status: 'not-started', failFirst: true } },
  ];
}

function read() {
  try { return JSON.parse(localStorage.getItem(key)) ?? {}; }
  catch { return {}; }
}

const saved = read();
export const defaultSlogan = 'Knowledge grows through dialogue.';
export const defaultRoundLimit = 12;
export const backgrounds = [
  { id: 'mist', zh: '雾山', en: 'Alpine mist' },
  { id: 'dunes', zh: '沙丘', en: 'Quiet dunes' },
  { id: 'solid', zh: '纯色', en: 'Solid color' },
];
export const demo = {
  sessions: saved.sessions ?? seed(),
  theme: ['system', 'light', 'dark'].includes(saved.theme) ? saved.theme : 'system',
  language: saved.language === 'en' ? 'en' : 'zh',
  background: backgrounds.some(item => item.id === saved.background) ? saved.background : 'mist',
  slogan: typeof saved.slogan === 'string' ? saved.slogan.trim().slice(0, 60) || defaultSlogan : defaultSlogan,
};
for (const record of demo.sessions) {
  record.roundLimit ??= Math.max(defaultRoundLimit, (record.snapshot?.messages.length ?? 0) + 10);
}

export function saveDemo() {
  try { localStorage.setItem(key, JSON.stringify(demo)); }
  catch { /* The prototype also works when storage is unavailable. */ }
}

export function createSession(topic, ids, roundLimit = defaultRoundLimit) {
  const record = {
    id: `session-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    topic, title: topic, ids: [...ids], date: Date.now(), pinned: false, roundLimit,
  };
  demo.sessions.unshift(record);
  saveDemo();
  return record;
}

export const t = (zh, en) => demo.language === 'en' ? en : zh;
export const participantCount = count => t(`${count} 位参与者`, `${count} participant${count === 1 ? '' : 's'}`);
export const escapeHTML = value => String(value).replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);
