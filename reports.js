import { agentById } from './data.js';
import { escapeHTML as html, t } from './store.js';

export const reportState = record => record.report?.status ?? 'not-started';

export function statusPresentation(record) {
  if (!record.endedAt) return record.snapshot?.auto === false && !record.snapshot.ending &&
    !record.snapshot.messages.some(message => message.status !== 'complete')
    ? ['paused', 'pause', t('已暂停', 'Paused')]
    : ['running', 'loader', t('正在会谈', 'Running')];
  if (reportState(record) === 'completed') return ['completed', 'check-circle', t('已完成', 'Completed')];
  if (reportState(record) === 'failed') return ['failed', 'alert-circle', t('报告生成失败', 'Report generation failed')];
  return ['generating', 'file-clock', t('正在生成报告', 'Generating report')];
}

export const reportActionLabel = record => ({
  generating: t('正在生成报告…', 'Generating report…'),
  'not-started': t('等待生成报告…', 'Preparing report…'),
  completed: t('查看会谈报告', 'View session report'),
  failed: t('报告生成失败，重试', 'Report failed · Retry'),
})[reportState(record)];

const complete = record => (record.snapshot?.messages ?? []).filter(message => message.status === 'complete');
export const completedTurns = record => complete(record).length;
const excerpt = (text, limit = 150) => {
  const characters = [...text.replace(/\s+/g, ' ').trim()];
  return characters.length > limit ? `${characters.slice(0, limit).join('')}…` : characters.join('');
};
const literal = value => value.replace(/\s+/g, ' ').replace(/[\\\[]/g, '\\$&');

export function buildReport(record) {
  const messages = complete(record);
  const teachers = record.ids.map(id => ({
    agent: agentById[id], contributions: messages.filter(message => message.agentId === id),
  })).filter(({ agent, contributions }) => agent.role === 'Teacher' && contributions.length);
  const student = record.ids.map(id => agentById[id]).find(agent => agent.role === 'Student');
  const studentTurn = messages.find(message => message.agentId === student?.id);
  const firstView = messages.find(message => agentById[message.agentId].role === 'Teacher') ?? messages[0];
  const byId = id => messages.find(message => message.id === id);
  const baseline = record.scripted && byId('turn-20')?.text.includes('把表格作为基线') &&
    byId('turn-21')?.text.includes('记录每位同学对楼栋的熟悉程度');
  const questions = messages.filter(message => /[？?]/.test(message.text)).slice(-2);
  const suggestions = teachers.flatMap(({ contributions }) => {
    const match = contributions.find(message => /(?:建议|可以|我会|先把|先定|先选|先观察)/.test(message.text));
    return match ? [match] : [];
  }).slice(0, 4);
  const cite = message => `[[ref:${message.id}]]`;
  const quote = message => `> ${agentById[message.agentId].name} · ${literal(excerpt(message.text))} ${cite(message)}`;

  const markdown = english => {
    const label = (zh, en) => english ? en : zh;
    const parts = [
      `## ${label('会谈总结', 'Discussion summary')}`,
      label(`会谈目标为「${literal(record.topic)}」。共完成 ${messages.length} 轮发言。`,
        `The session explored “${literal(record.topic)}” over ${messages.length} turns.`),
    ];
    if (!firstView) parts.push(label('会谈在产生发言前结束。', 'The session ended before anyone spoke.'));
    else if (baseline) parts.push(label(
      `讨论从助研与实习的选择出发，转向用校园自习室项目比较研究与工程两类工作。 ${cite(byId('turn-1'))}${cite(byId('turn-15'))}`,
      `The discussion moved from choosing between a research assistantship and an internship to exploring the two kinds of work through a campus study-room project. ${cite(byId('turn-1'))}${cite(byId('turn-15'))}`,
    ));
    else parts.push(quote(firstView));
    if (student) {
      parts.push(label(`学生背景 · ${student.name}，${student.background}`, `Student context · ${student.name}. ${student.background}`));
      if (studentTurn && studentTurn !== firstView) parts.push(quote(studentTurn));
    }
    if (teachers.length) {
      parts.push(`## ${label('教师观点', 'Teacher perspectives')}`);
      for (const { agent, contributions } of teachers) {
        const first = contributions[0];
        const last = contributions.at(-1);
        parts.push(`### ${agent.name}`, quote(first));
        if (last !== first && last.text !== first.text) parts.push(quote(last));
      }
    }
    if (teachers.length > 1) parts.push(
      `## ${label('观点对照', 'Comparing perspectives')}`,
      label('各位教师的发言并列呈现，可查看原文比较各自的判断依据。', 'Open the original messages to compare the reasoning behind each perspective.'),
      teachers.map(({ agent, contributions }) => `${agent.name} ${cite(contributions[0])}`).join(' · '),
    );
    if (baseline) parts.push(
      `## ${label('已明确的要点', 'Points established in discussion')}`,
      label(`David 提议以表格作基线，比较查询耗时；Nancy 同意，并提醒记录受试同学对楼栋的熟悉程度。 ${cite(byId('turn-20'))}${cite(byId('turn-21'))}`,
        `David proposed using a table as the baseline for comparing lookup times. Nancy agreed and recommended recording how familiar each participant was with the buildings. ${cite(byId('turn-20'))}${cite(byId('turn-21'))}`),
    );
    if (suggestions.length) parts.push(
      `## ${label('讨论中提出的建议', 'Suggestions raised')}`,
      label('供学生评估的原始建议。是否采纳由学生决定。', 'Original suggestions for the student to consider. Adoption is up to the student.'),
      ...suggestions.map(quote),
    );
    if (questions.length) parts.push(
      `## ${label('值得回看的提问', 'Questions to revisit')}`,
      ...questions.map(quote),
    );
    return parts.join('\n\n');
  };
  return {
    status: 'completed',
    markdown: { zh: markdown(false), en: markdown(true) },
    summary: baseline ? '从助研与实习的选择，谈到用一个校园自习室项目比较研究与工程两类工作。'
      : firstView ? `${agentById[firstView.agentId].name} · ${excerpt(firstView.text, 86)}` : '',
  };
}

// Render the fixed report template's Markdown subset. All prose and citations use text or escaped HTML.
export function renderMarkdown(record) {
  const turns = new Map(complete(record).map(message => [message.id, message.turn]));
  const inline = text => [...text.matchAll(/\\(.)|\[\[ref:(turn-\d+)\]\]|([^\\\[]+|.)/g)].map(([, escaped, id, plain]) => {
    if (!id) return html(escaped ?? plain);
    const turn = turns.get(id);
    return turn ? `<button type="button" class="report-citation" data-shell="citation" data-id="${id}"
      aria-label="${t(`预览第 ${turn} 轮发言`, `Preview turn ${turn}`)}">[${turn}]</button>` : '';
  }).join('');
  return record.report.markdown[demoLanguage()].split('\n\n').map(block => {
    const heading = /^(#{2,3}) (.+)$/.exec(block);
    if (heading) return `<h${heading[1].length}>${inline(heading[2])}</h${heading[1].length}>`;
    if (block.startsWith('> ')) return `<blockquote>${inline(block.slice(2))}</blockquote>`;
    return `<p>${inline(block)}</p>`;
  }).join('');
}

const demoLanguage = () => t('zh', 'en');
