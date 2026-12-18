import { evidenceSchema, exportSchema, resultSchema, sessionSchema } from './interview'
import type { Evidence, SessionSnapshot, Turn } from './interview'

export class ContractError extends Error {}

function requireShape(valid: unknown, message: string): asserts valid {
  if (!valid) throw new ContractError(message)
}

const sameData = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b)
const distinct = (items: string[]) => new Set(items).size === items.length

export function readSnapshot(data: unknown, mode: SessionSnapshot['mode'], id?: string) {
  const parsed = sessionSchema.safeParse(data)
  requireShape(parsed.success, '场次快照的字段与契约不符。')
  const snapshot = parsed.data
  requireShape(snapshot.mode === mode && (!id || snapshot.id === id), '场次与请求不一致。')
  requireShape(snapshot.roles.length >= 2 && snapshot.roles.length <= 6
    && snapshot.roles.filter((role) => role.type === 'student').length === 1
    && snapshot.roles.some((role) => role.type === 'teacher')
    && distinct(snapshot.roles.map((role) => role.id)), '场次需要一位学生和一至五位不同的教师。')
  requireShape(
    (snapshot.status === 'failed') === Boolean(snapshot.failure) &&
    (!snapshot.failure || snapshot.stage === snapshot.failure.stage) &&
    (snapshot.status === 'completed') === (snapshot.stage === 'done') &&
    (snapshot.status === 'completed') === Boolean(snapshot.endReason),
    '场次状态与阶段不一致。',
  )
  const turnsById = new Map<string, Turn>()
  for (const turn of snapshot.turns) {
    const previous = turnsById.get(turn.id)
    requireShape(!previous || sameData(previous, turn), '同一话轮存在冲突记录。')
    turnsById.set(turn.id, turn)
  }
  const turns = [...turnsById.values()].sort((a, b) => a.seq - b.seq)
  const roleIds = new Set(snapshot.roles.map((role) => role.id))
  const roundMode = turns.some((t) => t.round !== undefined) || snapshot.progress.completedRounds !== undefined

  if (roundMode) {
    let prevRound = 0
    for (const [index, turn] of turns.entries()) {
      requireShape(turn.seq === index + 1 && roleIds.has(turn.roleId), '话轮序号或角色关联不正确。')
      if (turn.round !== undefined) {
        requireShape(
          turn.round >= 1 && turn.round <= snapshot.config.maxTurns && turn.round >= prevRound,
          '话轮轮次不正确。',
        )
        prevRound = turn.round
      }
      if (turn.progressAfter.completedRounds !== undefined) {
        requireShape(
          turn.progressAfter.completedRounds <= snapshot.config.maxTurns
            && turn.progressAfter.remainingTurns === snapshot.config.maxTurns - turn.progressAfter.completedRounds,
          '话轮预算不正确。',
        )
      }
      requireShape(turn.stateChanges.every((change) =>
        roleIds.has(change.roleId) && (turnsById.get(change.basisTurnId)?.seq ?? Infinity) <= turn.seq,
      ), '角色状态变化缺少对应依据。')
    }
    if (snapshot.progress.completedRounds !== undefined) {
      requireShape(
        snapshot.progress.completedRounds <= snapshot.config.maxTurns
          && snapshot.progress.remainingTurns === snapshot.config.maxTurns - snapshot.progress.completedRounds
          && (!turns.length || sameData(snapshot.progress, turns.at(-1)?.progressAfter)),
        '当前进度与已确认话轮不一致。',
      )
    } else {
      requireShape(!turns.length || sameData(snapshot.progress, turns.at(-1)?.progressAfter), '当前进度与已确认话轮不一致。')
    }
  } else {
    for (const [index, turn] of turns.entries()) {
      requireShape(turn.seq === index + 1 && roleIds.has(turn.roleId), '话轮序号或角色关联不正确。')
      requireShape(turn.progressAfter.remainingTurns === snapshot.config.maxTurns - turn.seq, '话轮预算不正确。')
      requireShape(turn.stateChanges.every((change) =>
        roleIds.has(change.roleId) && (turnsById.get(change.basisTurnId)?.seq ?? Infinity) <= turn.seq,
      ), '角色状态变化缺少对应依据。')
    }
    requireShape(snapshot.progress.remainingTurns === snapshot.config.maxTurns - turns.length &&
      (!turns.length || sameData(snapshot.progress, turns.at(-1)?.progressAfter)), '当前进度与已确认话轮不一致。')
  }
  return { ...snapshot, turns }
}

function turnImmutableContent(turn: Turn) {
  return {
    id: turn.id,
    seq: turn.seq,
    roleId: turn.roleId,
    round: turn.round,
    isSupplement: turn.isSupplement,
    topic: turn.topic,
    text: turn.text,
    decision: turn.decision,
    stateChanges: turn.stateChanges,
  }
}

function configImmutableFields(config: SessionSnapshot['config']) {
  return {
    major: config.major,
    grade: config.grade,
    goal: config.goal,
    weeklyHours: config.weeklyHours,
    courses: config.courses,
    background: config.background,
    constraints: config.constraints,
  }
}

export function keepsConfirmedState(previous: SessionSnapshot, next: SessionSnapshot) {
  return sameData(configImmutableFields(previous.config), configImmutableFields(next.config))
    && next.config.maxTurns >= previous.config.maxTurns
    && sameData(previous.roles, next.roles)
    && previous.turns.length <= next.turns.length
    && previous.turns.every((turn, index) => {
      const nextTurn = next.turns[index]
      return Boolean(nextTurn) && sameData(turnImmutableContent(turn), turnImmutableContent(nextTurn))
    })
}

export function readResult(data: unknown, snapshot: SessionSnapshot) {
  const parsed = resultSchema.safeParse(data)
  requireShape(parsed.success, '访谈结果的字段与契约不符。')
  const result = parsed.data
  requireShape(result.sessionId === snapshot.id, '访谈结果属于其他场次。')
  requireShape(sameData(result.openQuestions, snapshot.progress.openQuestions), '结果与末轮待核实问题不一致。')
  requireShape(distinct(result.recommendations.map((item) => item.id)), '建议编号重复。')
  requireShape(distinct(result.evidenceIndex.map((item) => item.id)), '证据编号重复。')
  const teachers = new Set(snapshot.roles.filter((role) => role.type === 'teacher').map((role) => role.id))
  const turns = new Map(snapshot.turns.map((turn) => [turn.id, turn]))
  const evidence = new Set(result.evidenceIndex.map((item) => item.id))
  for (const recommendation of result.recommendations) {
    requireShape(teachers.has(recommendation.roleId) && turns.get(recommendation.turnId)?.roleId === recommendation.roleId,
      '建议与原话轮的角色不一致。')
    requireShape(recommendation.evidenceIds.every((id) => evidence.has(id)), '建议包含找不到的引用。')
  }
  return result
}

export function readEvidence(data: unknown, id: string) {
  const parsed = evidenceSchema.safeParse(data)
  requireShape(parsed.success && parsed.data.id === id, '证据详情与请求不一致。')
  const evidence = parsed.data
  requireShape(evidence.status !== 'available' || (evidence.label && evidence.locator && (evidence.excerpt || evidence.sourceUrl)),
    '可查看的资料缺少来源或原文。')
  return evidence
}

function hasRestrictedContent(item: Evidence) {
  return item.status !== 'available' && (item.excerpt !== undefined || item.sourceUrl !== undefined)
}

export function readExport(data: unknown, id: string, mode: SessionSnapshot['mode']) {
  const parsed = exportSchema.safeParse(data)
  requireShape(parsed.success, '导出文件的字段与契约不符。')
  const file = parsed.data
  const snapshot = readSnapshot({
    ...file.session, schemaVersion: file.schemaVersion, roles: file.roles, turns: file.turns,
  }, mode, id)
  requireShape(snapshot.status === 'completed' && file.source.mode === mode, '只能导出本场已完成的访谈。')
  requireShape(mode !== 'replay' || (file.source.caseId && file.source.caseVersion), '回放导出缺少案例版本。')
  requireShape(snapshot.turns.length === file.turns.length, '导出包含重复话轮。')
  const result = readResult(file.result, snapshot)
  const evidenceById = new Map(file.evidence.map((evidence) => [evidence.id, evidence]))
  requireShape(evidenceById.size === file.evidence.length && evidenceById.size === result.evidenceIndex.length,
    '证据索引与详情不一致。')
  for (const summary of result.evidenceIndex) {
    const item = evidenceById.get(summary.id)
    requireShape(item?.status === summary.status, '证据导出状态不一致。')
    requireShape(!hasRestrictedContent(summary) && !hasRestrictedContent(item), '导出文件包含受限的资料字段。')
    readEvidence(item, summary.id)
  }
  for (const turn of snapshot.turns) {
    const refs = [...turn.decision.evidenceIds, ...turn.stateChanges.flatMap((change) => change.evidenceIds)]
    requireShape(refs.every((ref) => evidenceById.has(ref)), '话轮包含找不到的引用。')
  }
  return { ...file, turns: snapshot.turns }
}
