import { reactive } from 'vue'

export interface FeedbackRatings {
  personaAccuracy: number
  matchQuality: number
  contentDepth: number
  roleDistinctness: number
  evidenceTrust: number
}

export interface SessionFeedback {
  sessionKey: string
  mode: 'live' | 'replay' | 'local'
  projectTitle: string
  ratings: FeedbackRatings
  tags: string[]
  comment: string
  helpfulTurnIds: string[]
  digDeeperTurnIds: string[]
  submittedAt: string
}

export interface FeedbackSummaryStats {
  totalSubmissions: number
  overallAverage: number
  averages: FeedbackRatings
  topTags: Array<{ tag: string; count: number }>
  totalHelpfulTurns: number
  totalDigDeeperTurns: number
}

export const FEEDBACK_DIMENSIONS: ReadonlyArray<{
  key: keyof FeedbackRatings
  label: string
  hint: string
}> = [
  { key: 'personaAccuracy', label: '画像还原度', hint: '学生背景、时间约束与痛点是否被准确抓住' },
  { key: 'matchQuality', label: '推荐匹配度', hint: '推荐的导师阵容与匹配理由是否贴合你的诉求' },
  { key: 'contentDepth', label: '建议可执行度', hint: '发言是否言之有物、有具体步骤而非空泛模板' },
  { key: 'roleDistinctness', label: '角色区分度', hint: '不同导师的立场、风格与观点交锋是否鲜明' },
  { key: 'evidenceTrust', label: '证据可信度', hint: '引用来源、原文摘录与边界提示是否增强信心' },
] as const

export const FEEDBACK_PRESET_TAGS = [
  '角色立场鲜明',
  '建议可直接落地',
  '时间账算得清楚',
  '证据溯源有说服力',
  '控场与插话自然',
  '匹配理由准确',
  '希望给出更细周计划',
  '希望增加更多真实案例',
] as const

const FEEDBACK_STORAGE_KEY = 'zhiwu:feedback:v1'

interface StoredFeedbackMap {
  [sessionKey: string]: SessionFeedback
}

function clampRating(value: unknown, fallback = 4): number {
  const num = typeof value === 'number' && Number.isFinite(value) ? Math.round(value) : fallback
  return Math.max(1, Math.min(5, num))
}

function normalizeEntry(raw: unknown): SessionFeedback | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const o = raw as Record<string, unknown>
  if (typeof o.sessionKey !== 'string' || !o.sessionKey.trim()) return null
  const modeVal = o.mode === 'live' || o.mode === 'replay' || o.mode === 'local' ? o.mode : 'local'
  const r = (o.ratings && typeof o.ratings === 'object' ? o.ratings : {}) as Record<string, unknown>
  return {
    sessionKey: o.sessionKey,
    mode: modeVal,
    projectTitle: typeof o.projectTitle === 'string' ? o.projectTitle : '圆桌访谈',
    ratings: {
      personaAccuracy: clampRating(r.personaAccuracy, 4),
      matchQuality: clampRating(r.matchQuality, 4),
      contentDepth: clampRating(r.contentDepth, 4),
      roleDistinctness: clampRating(r.roleDistinctness, 4),
      evidenceTrust: clampRating(r.evidenceTrust, 4),
    },
    tags: Array.isArray(o.tags) ? o.tags.filter((t): t is string => typeof t === 'string' && t.trim().length > 0) : [],
    comment: typeof o.comment === 'string' ? o.comment : '',
    helpfulTurnIds: Array.isArray(o.helpfulTurnIds)
      ? Array.from(new Set(o.helpfulTurnIds.filter((id): id is string => typeof id === 'string')))
      : [],
    digDeeperTurnIds: Array.isArray(o.digDeeperTurnIds)
      ? Array.from(new Set(o.digDeeperTurnIds.filter((id): id is string => typeof id === 'string')))
      : [],
    submittedAt: typeof o.submittedAt === 'string' ? o.submittedAt : '',
  }
}

function loadStore(): StoredFeedbackMap {
  try {
    const raw = localStorage.getItem(FEEDBACK_STORAGE_KEY)
    if (!raw) return {}
    const parsed = JSON.parse(raw) as Record<string, unknown>
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {}
    const out: StoredFeedbackMap = {}
    for (const [key, val] of Object.entries(parsed)) {
      const normalized = normalizeEntry(val)
      if (normalized) out[key] = normalized
    }
    return out
  } catch {
    return {}
  }
}

function persistStore(map: StoredFeedbackMap): void {
  try {
    localStorage.setItem(FEEDBACK_STORAGE_KEY, JSON.stringify(map))
  } catch {
    // Ignore storage quota errors
  }
}

export const feedbackState = reactive<{ bySession: StoredFeedbackMap }>({
  bySession: loadStore(),
})

function inferModeFromKey(sessionKey: string): 'live' | 'replay' | 'local' {
  if (sessionKey.startsWith('live:')) return 'live'
  if (sessionKey.startsWith('replay:')) return 'replay'
  return 'local'
}

export function getSessionFeedback(sessionKey: string): SessionFeedback | undefined {
  return feedbackState.bySession[sessionKey]
}

export function saveSessionFeedback(
  input: Omit<SessionFeedback, 'submittedAt' | 'helpfulTurnIds' | 'digDeeperTurnIds'> &
    Partial<Pick<SessionFeedback, 'submittedAt' | 'helpfulTurnIds' | 'digDeeperTurnIds'>>,
): SessionFeedback {
  const existing = feedbackState.bySession[input.sessionKey]
  const saved: SessionFeedback = {
    sessionKey: input.sessionKey,
    mode: input.mode,
    projectTitle: input.projectTitle.trim() || existing?.projectTitle || '圆桌访谈',
    ratings: {
      personaAccuracy: clampRating(input.ratings.personaAccuracy),
      matchQuality: clampRating(input.ratings.matchQuality),
      contentDepth: clampRating(input.ratings.contentDepth),
      roleDistinctness: clampRating(input.ratings.roleDistinctness),
      evidenceTrust: clampRating(input.ratings.evidenceTrust),
    },
    tags: Array.from(new Set(input.tags.map((t) => t.trim()).filter(Boolean))),
    comment: input.comment.trim().slice(0, 1000),
    helpfulTurnIds: input.helpfulTurnIds ?? existing?.helpfulTurnIds ?? [],
    digDeeperTurnIds: input.digDeeperTurnIds ?? existing?.digDeeperTurnIds ?? [],
    submittedAt: input.submittedAt || new Date().toISOString(),
  }
  feedbackState.bySession[input.sessionKey] = saved
  persistStore(feedbackState.bySession)
  return saved
}

export function toggleTurnReaction(
  sessionKey: string,
  turnId: string,
  type: 'helpful' | 'dig_deeper',
  meta?: { mode?: 'live' | 'replay' | 'local'; projectTitle?: string },
): { helpful: boolean; digDeeper: boolean } {
  const existing = feedbackState.bySession[sessionKey] ?? {
    sessionKey,
    mode: meta?.mode ?? inferModeFromKey(sessionKey),
    projectTitle: meta?.projectTitle || '圆桌访谈',
    ratings: {
      personaAccuracy: 4,
      matchQuality: 4,
      contentDepth: 4,
      roleDistinctness: 4,
      evidenceTrust: 4,
    },
    tags: [],
    comment: '',
    helpfulTurnIds: [],
    digDeeperTurnIds: [],
    submittedAt: '',
  }

  const helpfulSet = new Set(existing.helpfulTurnIds)
  const deeperSet = new Set(existing.digDeeperTurnIds)

  if (type === 'helpful') {
    if (helpfulSet.has(turnId)) helpfulSet.delete(turnId)
    else helpfulSet.add(turnId)
  } else {
    if (deeperSet.has(turnId)) deeperSet.delete(turnId)
    else deeperSet.add(turnId)
  }

  feedbackState.bySession[sessionKey] = {
    ...existing,
    mode: meta?.mode ?? existing.mode,
    projectTitle: meta?.projectTitle || existing.projectTitle,
    helpfulTurnIds: [...helpfulSet],
    digDeeperTurnIds: [...deeperSet],
  }
  persistStore(feedbackState.bySession)
  return {
    helpful: helpfulSet.has(turnId),
    digDeeper: deeperSet.has(turnId),
  }
}

export function getTurnReaction(sessionKey: string, turnId: string): { helpful: boolean; digDeeper: boolean } {
  const record = feedbackState.bySession[sessionKey]
  return {
    helpful: Boolean(record?.helpfulTurnIds.includes(turnId)),
    digDeeper: Boolean(record?.digDeeperTurnIds.includes(turnId)),
  }
}

export function listAllFeedback(): SessionFeedback[] {
  return Object.values(feedbackState.bySession)
    .filter((item) => Boolean(item.submittedAt))
    .sort((a, b) => b.submittedAt.localeCompare(a.submittedAt))
}

export function getFeedbackSummaryStats(): FeedbackSummaryStats {
  const allEntries = Object.values(feedbackState.bySession)
  const submitted = allEntries.filter((item) => Boolean(item.submittedAt))
  const totalSubmissions = submitted.length

  const totals: FeedbackRatings = {
    personaAccuracy: 0,
    matchQuality: 0,
    contentDepth: 0,
    roleDistinctness: 0,
    evidenceTrust: 0,
  }
  const tagCounts = new Map<string, number>()

  for (const item of submitted) {
    totals.personaAccuracy += item.ratings.personaAccuracy
    totals.matchQuality += item.ratings.matchQuality
    totals.contentDepth += item.ratings.contentDepth
    totals.roleDistinctness += item.ratings.roleDistinctness
    totals.evidenceTrust += item.ratings.evidenceTrust
    for (const tag of item.tags) {
      tagCounts.set(tag, (tagCounts.get(tag) ?? 0) + 1)
    }
  }

  const avg = (sum: number) => (totalSubmissions ? Math.round((sum / totalSubmissions) * 10) / 10 : 0)
  const averages: FeedbackRatings = {
    personaAccuracy: avg(totals.personaAccuracy),
    matchQuality: avg(totals.matchQuality),
    contentDepth: avg(totals.contentDepth),
    roleDistinctness: avg(totals.roleDistinctness),
    evidenceTrust: avg(totals.evidenceTrust),
  }
  const overallAverage = totalSubmissions
    ? Math.round(
        ((averages.personaAccuracy +
          averages.matchQuality +
          averages.contentDepth +
          averages.roleDistinctness +
          averages.evidenceTrust) / 5) * 10,
      ) / 10
    : 0

  const topTags = [...tagCounts.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 6)
    .map(([tag, count]) => ({ tag, count }))

  const totalHelpfulTurns = allEntries.reduce((acc, item) => acc + item.helpfulTurnIds.length, 0)
  const totalDigDeeperTurns = allEntries.reduce((acc, item) => acc + item.digDeeperTurnIds.length, 0)

  return {
    totalSubmissions,
    overallAverage,
    averages,
    topTags,
    totalHelpfulTurns,
    totalDigDeeperTurns,
  }
}

export function buildFeedbackReportJson(sessionKey?: string): string {
  const items = sessionKey
    ? (feedbackState.bySession[sessionKey] ? [feedbackState.bySession[sessionKey]] : [])
    : Object.values(feedbackState.bySession)
  const payload = {
    schemaVersion: '1.0',
    reportType: 'zhiwu-user-feedback',
    exportedAt: new Date().toISOString(),
    summary: getFeedbackSummaryStats(),
    entries: items,
  }
  return JSON.stringify(payload, null, 2) + '\n'
}

export function exportFeedbackReport(sessionKey?: string): 'downloaded' {
  const data = buildFeedbackReportJson(sessionKey)
  const suffix = sessionKey ? sessionKey.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 48) : 'all'
  const filename = `zhiwu-feedback-${suffix}-${Date.now()}.json`
  const url = URL.createObjectURL(new Blob([data], { type: 'application/json;charset=utf-8' }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 30000)
  return 'downloaded'
}
