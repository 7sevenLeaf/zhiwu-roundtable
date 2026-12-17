import { Capacitor, CapacitorHttp } from '@capacitor/core'
import { reactive, shallowRef } from 'vue'
import { z } from 'zod'
import { catalogSchema, createSchema } from '../domain/catalog'
import type { CreateSession } from '../domain/catalog'
import type { Evidence, SessionSnapshot } from '../domain/interview'
import { ContractError, keepsConfirmedState, readEvidence, readExport, readResult, readSnapshot } from '../domain/validateInterview'
import { clearLiveStorage, loadLiveStorage, saveLiveStorage } from './liveStorage'
import type { LiveStorage } from './liveStorage'
import {
  autoProbeLiveBackend,
  clearServerAuth,
  getActiveServerBaseUrl,
  getServerAuthToken,
  normalizeApiBaseUrl,
  onServerScopeChanged,
  serverModeState,
  type LepisArchetypeMatch,
} from './serverMode'
import type { BackendTeacherRecommendation } from './personas'

type CatalogData = z.infer<typeof catalogSchema>

const snapshotEtagCache = new Map<string, { etag: string; snapshot: SessionSnapshot }>()
const catalogCache = new Map<string, { etag: string; data: CatalogData }>()
const inFlightEvidence = new Map<string, Promise<Evidence | undefined>>()

export const liveEvidenceCache = reactive<Record<string, Evidence>>({})

function evidenceCacheKey(sessionId: string, evidenceId: string): string {
  return `${sessionId}::${evidenceId}`
}

export function clearLiveCaches(): void {
  snapshotEtagCache.clear()
  catalogCache.clear()
  inFlightEvidence.clear()
  for (const key of Object.keys(liveEvidenceCache)) {
    delete liveEvidenceCache[key]
  }
}

onServerScopeChanged(() => {
  clearLiveCaches()
})

const errorSchema = z.object({
  error: z.object({ message: z.string(), fieldErrors: z.record(z.string(), z.string()).optional() }),
})
const accessSchema = z.object({ accessToken: z.string().min(1) })
const supplementResponseSchema = z.object({
  accepted: z.boolean(),
  sessionId: z.string().min(1),
  round: z.int().positive(),
  pendingSupplements: z.int().nonnegative(),
})

export type LiveSupplementResult = z.infer<typeof supplementResponseSchema>

export interface SpeakerGateDecision {
  roleId: string
  name: string
  shouldSpeak: boolean
  priority: number
  reason: string
}

export interface SpeakerGateWave {
  wave: number
  round: number
  passIndex: number
  isSupplement: boolean
  source: string
  messagePreview: string
  speakers: string[]
  skippedRoleIds: string[]
  decisions: SpeakerGateDecision[]
  emotionEscalated: boolean
}

export interface ParallelBatchMetric {
  round: number
  roles: string[]
  workerLatenciesMs: number[]
  agreement?: number | null
  distinctness?: number | null
}

export interface OrchestratorRoutingEntry {
  step?: number
  round?: number
  node?: string
  from?: string
  to?: string
  target?: string
  goto?: string
  rationale?: string
  reason?: string
  [key: string]: unknown
}

export interface OrchestratorTrace {
  topology: string
  endReason: string | null
  converged: boolean
  convergenceReason?: string
  interrupted: boolean
  interrupts?: Array<{ interruptId?: string; node?: string; when?: string; value?: unknown }>
  checkpointId?: string | null
  steps: number
  routingLog: OrchestratorRoutingEntry[]
  parallelBatches?: ParallelBatchMetric[]
  speakerGateLog?: SpeakerGateWave[]
  emotionEscalated?: boolean
  elapsedMs?: number
}

function configuredBase() {
  return normalizeApiBaseUrl(import.meta.env.VITE_API_BASE_URL ?? '')
}

export const liveBaseUrl = configuredBase()
export const latestLiveSnapshot = shallowRef<SessionSnapshot>()
let inFlightCreate: Promise<SessionSnapshot> | undefined

export interface LiveModelOption {
  id: string
  provider: string
  modelId: string
  label: string
  isDefault: boolean
  isCloud: boolean
  healthy: boolean
}

export interface LiveModelsResponse {
  defaultModelId: string
  models: LiveModelOption[]
}

const THINKING_PREF_KEY = 'zhiwu:show-thinking-summary:v1'
const THINKING_SESSION_PREFIX = 'zhiwu:session-thinking:'

export function getThinkingSummaryPref(sessionId?: string): boolean {
  try {
    if (sessionId) {
      const perSession = window.localStorage.getItem(THINKING_SESSION_PREFIX + sessionId)
      if (perSession === '1' || perSession === 'true') return true
      if (perSession === '0' || perSession === 'false') return false
    }
    const globalVal = window.localStorage.getItem(THINKING_PREF_KEY)
    return globalVal === '1' || globalVal === 'true'
  } catch {
    return false
  }
}

export function setThinkingSummaryPref(enabled: boolean, sessionId?: string): void {
  try {
    const val = enabled ? '1' : '0'
    if (sessionId) {
      window.localStorage.setItem(THINKING_SESSION_PREFIX + sessionId, val)
    } else {
      window.localStorage.setItem(THINKING_PREF_KEY, val)
    }
  } catch {
    // Ignore storage errors
  }
}

export async function probeLiveBaseUrl(force = false): Promise<string> {
  return autoProbeLiveBackend(force)
}

export function activeLiveBaseUrl(): string {
  if (serverModeState.mode === 'server') {
    return getActiveServerBaseUrl()
  }
  return ''
}

export class LiveError extends Error {
  constructor(message: string, readonly status = 0, readonly fields: Record<string, string> = {}) {
    super(message)
  }
}

function sessionPath(id: string) {
  return '/sessions/' + pathSegment(id)
}

function pathSegment(id: string) {
  if (!id || id === '.' || id === '..') throw new ContractError('场次或资料编号无效。')
  return encodeURIComponent(id)
}

async function stored() {
  const base = activeLiveBaseUrl()
  if (!base) return undefined
  const authToken = getServerAuthToken()
  if (authToken) {
    try {
      const saved = await loadLiveStorage(base)
      if (saved && saved.accessToken === authToken) return saved
    } catch {
      // Fall back to authenticated in-memory state.
    }
    return { scope: base, accessToken: authToken }
  }
  try {
    return await loadLiveStorage(base)
  } catch {
    throw new LiveError('无法读取本机访谈记录，请解锁设备后重试。')
  }
}

async function save(record: LiveStorage) {
  try {
    await saveLiveStorage(record)
  } catch {
    throw new LiveError('无法保存本机访谈记录，请检查设备存储后重试。')
  }
}

function readHeaderCaseInsensitive(headers: Record<string, string> | Headers | undefined, name: string): string {
  if (!headers) return ''
  if (typeof Headers !== 'undefined' && headers instanceof Headers) {
    return headers.get(name) ?? ''
  }
  const lower = name.toLowerCase()
  for (const [k, v] of Object.entries(headers as Record<string, string>)) {
    if (k.toLowerCase() === lower) return v ?? ''
  }
  return ''
}

async function requestWithMeta(
  path: string,
  {
    method = 'GET',
    data,
    token,
    key,
    ifNoneMatch,
    timeoutMs = 25000,
  }: { method?: 'GET' | 'POST'; data?: unknown; token?: string; key?: string; ifNoneMatch?: string; timeoutMs?: number } = {},
): Promise<{ status: number; body: unknown; etag: string }> {
  const base = activeLiveBaseUrl()
  if (!base) throw new LiveError('当前处于本地模式或实时服务地址尚未配置。')
  const url = base + path
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (data !== undefined) headers['Content-Type'] = 'application/json'
  if (token) headers.Authorization = 'Bearer ' + token
  if (key) headers['Idempotency-Key'] = key
  if (ifNoneMatch) headers['If-None-Match'] = ifNoneMatch

  let status: number
  let body: unknown
  let etag = ''
  try {
    if (Capacitor.isNativePlatform()) {
      const response = await CapacitorHttp.request({
        url, method, data, headers, disableRedirects: true,
        connectTimeout: 6000, readTimeout: timeoutMs, responseType: 'text',
      })
      status = response.status
      body = response.data
      etag = readHeaderCaseInsensitive(response.headers, 'etag')
    } else {
      const response = await fetch(url, {
        method, headers, body: data === undefined ? undefined : JSON.stringify(data),
        redirect: 'error', cache: 'no-store', signal: AbortSignal.timeout(timeoutMs),
      })
      status = response.status
      etag = response.headers.get('etag') ?? ''
      body = status === 304 ? undefined : await response.text()
    }
  } catch {
    throw new LiveError('实时服务暂时无法连接，请检查网络后重试。')
  }
  if (status === 304) {
    return { status: 304, body: undefined, etag: etag || ifNoneMatch || '' }
  }
  if (typeof body === 'string') {
    try { body = JSON.parse(body) } catch { body = undefined }
  }
  if (status === 401 && token) {
    clearLiveCaches()
    if (getServerAuthToken() === token) {
      clearServerAuth()
      latestLiveSnapshot.value = undefined
      throw new LiveError('服务器登录凭据已失效，请重新登录。', status)
    }
    const current = await stored()
    if (current?.accessToken === token) await clearLiveStorage()
    if (current?.accessToken === token) latestLiveSnapshot.value = undefined
    throw new LiveError('本机访谈凭据已失效，请重新开始。', status)
  }
  if (status < 200 || status >= 300) {
    const error = errorSchema.safeParse(body)
    const fallback = status === 404 ? '当前访谈或资料无法访问。' : '请求未完成，请重试。'
    throw new LiveError(error.data?.error.message || fallback, status, error.data?.error.fieldErrors)
  }
  return { status, body, etag }
}

async function request(
  path: string,
  opts: { method?: 'GET' | 'POST'; data?: unknown; token?: string; key?: string; timeoutMs?: number } = {},
) {
  return (await requestWithMeta(path, opts)).body
}

async function authorized(path: string, method: 'GET' | 'POST' = 'GET', data?: unknown, timeoutMs = 25000) {
  const state = await stored()
  if (!state) throw new LiveError('本机没有此访谈的访问凭据，请重新开始。', 401)
  return request(path, { method, data, token: state.accessToken, timeoutMs })
}

function invalidateSessionEtag(id: string) {
  for (const key of snapshotEtagCache.keys()) {
    if (key.endsWith(`::${id}`)) snapshotEtagCache.delete(key)
  }
}

export async function listLiveModels(): Promise<LiveModelsResponse> {
  let raw: unknown
  try {
    raw = await request('/models', { method: 'GET', timeoutMs: 8000 })
  } catch {
    raw = await request('/models/providers', { method: 'GET', timeoutMs: 8000 })
  }
  const obj = raw && typeof raw === 'object' && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {}
  const activeProvider = typeof obj.active_provider === 'string'
    ? obj.active_provider
    : typeof obj.activeProvider === 'string'
      ? obj.activeProvider
      : typeof obj.defaultModelId === 'string'
        ? obj.defaultModelId
        : typeof obj.default === 'string'
          ? obj.default
          : ''
  const activeModelId = typeof obj.active_model_id === 'string'
    ? obj.active_model_id
    : typeof obj.activeModelId === 'string'
      ? obj.activeModelId
      : activeProvider

  const rawItems: unknown[] = Array.isArray(raw)
    ? raw
    : Array.isArray(obj.models)
      ? obj.models
      : Array.isArray(obj.providers)
        ? obj.providers
        : []

  const parsed: LiveModelOption[] = []
  const seenKey = new Set<string>()
  for (const entry of rawItems) {
    if (!entry || typeof entry !== 'object') continue
    const rec = entry as Record<string, unknown>
    const provider = String(rec.provider ?? rec.provider_name ?? rec.name ?? rec.id ?? '').trim()
    const modelId = String(rec.modelId ?? rec.model_id ?? rec.model ?? provider).trim()
    const id = String(rec.id ?? provider ?? modelId).trim()
    if (!id) continue
    const configured = rec.configured !== undefined ? Boolean(rec.configured) : true
    const available = rec.available !== undefined ? Boolean(rec.available) : true
    const isCloud = Boolean(rec.isCloud ?? rec.is_cloud ?? (rec.api_type === 'official' || rec.api_type === 'relay'))
    if (isCloud && !configured && !available) continue

    const dedupeKey = `${provider.toLowerCase()}::${modelId.toLowerCase()}`
    if (seenKey.has(dedupeKey)) continue
    seenKey.add(dedupeKey)

    const rawLabel = String(rec.label ?? rec.displayName ?? rec.display_name ?? modelId ?? id).trim()
    const isDefault = Boolean(
      rec.isDefault ?? rec.is_default ?? rec.active
      ?? ((activeProvider && (id === activeProvider || provider === activeProvider))
        || (activeModelId && modelId === activeModelId)),
    )
    parsed.push({
      id,
      provider: provider || id,
      modelId: modelId || id,
      label: rawLabel || modelId || id,
      isDefault,
      isCloud,
      healthy: rec.healthy !== undefined ? Boolean(rec.healthy) : available,
    })
  }

  // Deduplicate identical visible labels cleanly (drop pure duplicates of the same modelId, or disambiguate by provider).
  const byLabel = new Map<string, LiveModelOption[]>()
  for (const item of parsed) {
    const list = byLabel.get(item.label) ?? []
    list.push(item)
    byLabel.set(item.label, list)
  }
  const uniqueModels: LiveModelOption[] = []
  for (const [, group] of byLabel) {
    if (group.length === 1) {
      uniqueModels.push(group[0])
      continue
    }
    const distinctProviders = new Set(group.map((g) => g.provider))
    if (distinctProviders.size === 1) {
      uniqueModels.push(group.find((g) => g.isDefault) ?? group[0])
    } else {
      const seenModel = new Set<string>()
      for (const item of group) {
        if (seenModel.has(item.modelId.toLowerCase()) && !item.isCloud) continue
        seenModel.add(item.modelId.toLowerCase())
        uniqueModels.push({
          ...item,
          label: item.provider && !item.label.includes(item.provider)
            ? `${item.label}（${item.provider}）`
            : item.label,
        })
      }
    }
  }

  const defaultModel = uniqueModels.find((m) => m.isDefault) ?? uniqueModels[0]
  return {
    defaultModelId: defaultModel?.id || activeProvider || '',
    models: uniqueModels,
  }
}

export async function matchLivePersonas(input: {
  major?: string
  grade?: number | string
  weeklyHours?: number
  goal?: string
  text?: string
  background?: string
  courses?: string[]
  topK?: number
}): Promise<LepisArchetypeMatch[]> {
  const payload: Record<string, unknown> = {
    major: (input.major ?? '').trim(),
    grade: input.grade ?? 2,
    goal: (input.goal ?? '').trim(),
    text: (input.text ?? '').trim(),
    background: (input.background ?? '').trim(),
    courses: (input.courses ?? []).filter((c) => c.trim()).slice(0, 20),
    topK: input.topK ?? 6,
  }
  if (typeof input.weeklyHours === 'number' && Number.isFinite(input.weeklyHours) && input.weeklyHours > 0) {
    payload.weeklyHours = input.weeklyHours
  }
  const raw = await request('/personas/match', { method: 'POST', data: payload, timeoutMs: 8000 })
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  const list = Array.isArray(obj.matches) ? obj.matches : Array.isArray(raw) ? raw : []
  return list
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((m) => {
      const rawPct = typeof m.match_percentage === 'number'
        ? m.match_percentage
        : typeof m.matchPercentage === 'number'
          ? m.matchPercentage
          : typeof m.similarity === 'number'
            ? (m.similarity <= 1 ? Math.round(m.similarity * 100) : Math.round(m.similarity))
            : 0
      return {
        persona_id: String(m.persona_id ?? m.personaId ?? m.id ?? ''),
        synthetic_name: String(m.synthetic_name ?? m.syntheticName ?? m.name ?? '学生画像'),
        cluster_name: String(m.cluster_name ?? m.clusterName ?? ''),
        match_percentage: rawPct,
        reasons: Array.isArray(m.reasons)
          ? m.reasons.filter((r): r is string => typeof r === 'string' && r.trim().length > 0)
          : typeof m.reason === 'string' && m.reason.trim()
            ? [m.reason.trim()]
            : [],
        speaking_style: typeof m.speaking_style === 'string' ? m.speaking_style : undefined,
        stage_goal: typeof m.stage_goal === 'string' ? m.stage_goal : undefined,
      }
    })
}

export async function recommendLiveTeachers(input: {
  major?: string
  grade?: number | string
  weeklyHours?: number
  goal?: string
  background?: string
  courses?: string[]
  constraints?: string[]
  topK?: number
}): Promise<BackendTeacherRecommendation[]> {
  const payload: Record<string, unknown> = {
    major: (input.major ?? '').trim(),
    grade: input.grade ?? 2,
    weeklyHours: Math.max(1, Math.min(80, Number(input.weeklyHours) || 8)),
    goal: (input.goal ?? '').trim(),
    background: (input.background ?? '').trim(),
    courses: (input.courses ?? []).filter((c) => c.trim()).slice(0, 20),
    topK: input.topK ?? 8,
  }
  const constraints = (input.constraints ?? []).filter((c) => c.trim()).slice(0, 20)
  if (constraints.length) payload.constraints = constraints
  const raw = await request('/recommendations/teachers', { method: 'POST', data: payload, timeoutMs: 8000 })
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  const list = Array.isArray(obj.teachers) ? obj.teachers : Array.isArray(raw) ? raw : []
  return list
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .map((t) => ({
      id: String(t.id ?? t.roleId ?? ''),
      name: typeof t.name === 'string' ? t.name : undefined,
      expertise: typeof t.expertise === 'string' ? t.expertise : undefined,
      score: typeof t.score === 'number' && Number.isFinite(t.score) ? t.score : 0.75,
      reason: String(t.reason ?? '').trim(),
    }))
    .filter((t) => Boolean(t.id))
}

export async function recommendLiveQuestions(input: {
  major?: string
  grade?: number | string
  weeklyHours?: number
  goal?: string
  background?: string
  courses?: string[]
  constraints?: string[]
  topK?: number
}): Promise<string[]> {
  const payload: Record<string, unknown> = {
    major: (input.major ?? '').trim(),
    grade: input.grade ?? 2,
    weeklyHours: Math.max(1, Math.min(80, Number(input.weeklyHours) || 8)),
    goal: (input.goal ?? '').trim(),
    background: (input.background ?? '').trim(),
    courses: (input.courses ?? []).filter((c) => c.trim()).slice(0, 20),
    topK: input.topK ?? 5,
  }
  const constraints = (input.constraints ?? []).filter((c) => c.trim()).slice(0, 20)
  if (constraints.length) payload.constraints = constraints
  const raw = await request('/recommendations/questions', { method: 'POST', data: payload, timeoutMs: 8000 })
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  const list = Array.isArray(obj.questions) ? obj.questions : Array.isArray(raw) ? raw : []
  return list
    .map((q) => (typeof q === 'string' ? q.trim() : typeof q === 'object' && q && 'text' in q ? String((q as Record<string, unknown>).text ?? '').trim() : ''))
    .filter((q) => q.length >= 4)
}

export async function getCatalog(force = false) {
  const base = activeLiveBaseUrl()
  const cached = base ? catalogCache.get(base) : undefined
  if (!force && cached) return cached.data

  const res = await requestWithMeta('/catalog', { ifNoneMatch: cached?.etag })
  if (res.status === 304 && cached) return cached.data
  const parsed = catalogSchema.safeParse(res.body)
  if (!parsed.success) throw new ContractError('场景目录的字段与契约不符。')
  if (base) catalogCache.set(base, { etag: res.etag, data: parsed.data })
  return parsed.data
}

export async function getRecentLive() {
  const state = await stored()
  return { pending: state?.pending, sessionId: state?.sessionId }
}

async function ensureAccess(): Promise<LiveStorage> {
  const existing = await stored()
  if (existing) return existing
  const base = activeLiveBaseUrl()
  if (!base) throw new LiveError('当前处于本地模式或实时服务地址尚未配置。')
  const parsed = accessSchema.safeParse(await request('/access-sessions', { method: 'POST' }))
  if (!parsed.success) throw new ContractError('实时服务未返回有效的访问凭据。')
  const state = { scope: base, accessToken: parsed.data.accessToken }
  await save(state)
  return state
}

async function sendCreate(input: CreateSession, forceNew = false) {
  const requestBody = createSchema.parse(input)
  const state = await ensureAccess()
  const previous = state.pending
  const key = !forceNew && previous && JSON.stringify(previous.request) === JSON.stringify(requestBody)
    ? previous.key : crypto.randomUUID()
  if (key !== previous?.key) await save({ ...state, pending: { key, request: requestBody } })
  try {
    const res = await requestWithMeta('/sessions', {
      method: 'POST', data: requestBody, token: state.accessToken, key,
    })
    const snapshot = readSnapshot(res.body, 'live')
    if (res.etag) {
      snapshotEtagCache.set(`${state.scope}::${snapshot.id}`, { etag: res.etag, snapshot })
    }
    await save({ scope: state.scope, accessToken: state.accessToken, sessionId: snapshot.id })
    return rememberLiveSnapshot(snapshot)
  } catch (error) {
    if (error instanceof LiveError && [400, 409, 422].includes(error.status)) {
      await save({ scope: state.scope, accessToken: state.accessToken, sessionId: state.sessionId })
    }
    throw error
  }
}

export function createLive(input: CreateSession, forceNew = false) {
  if (!inFlightCreate) {
    inFlightCreate = sendCreate(input, forceNew).finally(() => { inFlightCreate = undefined })
  }
  return inFlightCreate
}

export function rememberLiveSnapshot(next: SessionSnapshot) {
  const previous = latestLiveSnapshot.value
  if (previous?.id === next.id) {
    if (previous.version >= next.version) return previous
    if (!keepsConfirmedState(previous, next)) throw new ContractError('已确认的配置或话轮发生冲突，正在保留原记录。')
  }
  latestLiveSnapshot.value = next
  return next
}

export async function getLiveSnapshot(id: string) {
  const state = await stored()
  if (!state) throw new LiveError('本机没有此访谈的访问凭据，请重新开始。', 401)
  const cacheKey = `${state.scope}::${id}`
  const cached = snapshotEtagCache.get(cacheKey)
  const res = await requestWithMeta(sessionPath(id), {
    method: 'GET',
    token: state.accessToken,
    ifNoneMatch: cached?.etag,
  })
  if (res.status === 304 && cached) {
    return cached.snapshot
  }
  const snapshot = readSnapshot(res.body, 'live', id)
  if (res.etag) {
    snapshotEtagCache.set(cacheKey, { etag: res.etag, snapshot })
  }
  return snapshot
}

export async function pauseLive(id: string, expectedVersion?: number, reason?: string) {
  const path = sessionPath(id) + '/pause'
  const payload: Record<string, unknown> = {}
  if (expectedVersion !== undefined) payload.expectedVersion = expectedVersion
  if (reason?.trim()) payload.reason = reason.trim().slice(0, 200)
  invalidateSessionEtag(id)
  try {
    const response = await authorized(path, 'POST', payload, 15000)
    return rememberLiveSnapshot(readSnapshot(response, 'live', id))
  } catch (error) {
    if (error instanceof LiveError && error.status === 409) {
      const latest = await getLiveSnapshot(id)
      return rememberLiveSnapshot(latest)
    }
    throw error
  }
}

export async function followupLive(
  id: string,
  message: string,
  options: { expectedVersion?: number; nextRoleId?: string } = {},
) {
  const clean = message.trim()
  if (!clean) throw new LiveError('请输入追问或补充说明内容。', 400)
  const path = sessionPath(id) + '/followup'
  const buildBody = (version?: number) => {
    const body: Record<string, unknown> = { message: clean }
    if (version !== undefined) body.expectedVersion = version
    if (options.nextRoleId?.trim()) body.nextRoleId = options.nextRoleId.trim()
    return body
  }
  invalidateSessionEtag(id)
  try {
    const response = await authorized(path, 'POST', buildBody(options.expectedVersion), 35000)
    return rememberLiveSnapshot(readSnapshot(response, 'live', id))
  } catch (error) {
    if (error instanceof LiveError && error.status === 409) {
      const latest = await getLiveSnapshot(id)
      const retryResp = await authorized(path, 'POST', buildBody(latest.version), 35000)
      return rememberLiveSnapshot(readSnapshot(retryResp, 'live', id))
    }
    throw error
  }
}

export async function resumeLive(id: string, expectedVersion: number) {
  const path = sessionPath(id)
  invalidateSessionEtag(id)
  try {
    const response = await authorized(path + '/resume', 'POST', { expectedVersion }, 35000)
    return rememberLiveSnapshot(readSnapshot(response, 'live', id))
  } catch (error) {
    if (error instanceof LiveError && error.status === 409) return rememberLiveSnapshot(await getLiveSnapshot(id))
    throw error
  }
}

export async function submitLiveSupplement(id: string, text: string): Promise<LiveSupplementResult> {
  const clean = text.trim()
  if (!clean) throw new LiveError('请输入要补充的信息。', 400)
  invalidateSessionEtag(id)
  try {
    const response = await authorized(sessionPath(id) + '/supplement', 'POST', { text: clean }, 25000)
    const parsed = supplementResponseSchema.safeParse(response)
    if (!parsed.success) throw new ContractError('轮中补充响应的字段与契约不符。')
    return parsed.data
  } catch (error) {
    if (error instanceof LiveError && error.status === 404) {
      const snap = await followupLive(id, clean)
      return {
        accepted: true,
        sessionId: snap.id,
        round: snap.turns.length,
        pendingSupplements: 0,
      }
    }
    throw error
  }
}

export async function getLiveResult(snapshot: SessionSnapshot) {
  const result = readResult(await authorized(sessionPath(snapshot.id) + '/result'), snapshot)
  for (const item of result.evidenceIndex) {
    const key = evidenceCacheKey(snapshot.id, item.id)
    const existing = liveEvidenceCache[key]
    if (!existing || (!existing.excerpt && item.excerpt) || (!existing.sourceUrl && item.sourceUrl)) {
      liveEvidenceCache[key] = item
    }
  }
  return result
}

export async function getLiveEvidence(id: string, evidenceId: string) {
  const path = sessionPath(id) + '/evidence/' + pathSegment(evidenceId)
  const detail = readEvidence(await authorized(path), evidenceId)
  liveEvidenceCache[evidenceCacheKey(id, evidenceId)] = detail
  return detail
}

export function getCachedLiveEvidence(sessionId: string, evidenceId: string): Evidence | undefined {
  return liveEvidenceCache[evidenceCacheKey(sessionId, evidenceId)]
}

export function getCachedLiveEvidenceList(sessionId: string, evidenceIds?: string[]): Evidence[] {
  if (evidenceIds) {
    return evidenceIds
      .map((evId) => liveEvidenceCache[evidenceCacheKey(sessionId, evId)])
      .filter((item): item is Evidence => Boolean(item))
  }
  const prefix = `${sessionId}::`
  return Object.entries(liveEvidenceCache)
    .filter(([key]) => key.startsWith(prefix))
    .map(([, item]) => item)
}

export async function prefetchLiveEvidence(
  sessionId: string,
  evidenceIds: string[],
  onLoaded?: (item: Evidence) => void,
  maxConcurrency = 3,
): Promise<Evidence[]> {
  if (!sessionId || !evidenceIds.length) return []
  const uniqueIds = Array.from(new Set(evidenceIds.filter((id) => typeof id === 'string' && id.trim().length > 0)))
  const settled: Array<Evidence | undefined> = new Array(uniqueIds.length)
  const limit = Math.max(1, Math.min(maxConcurrency, uniqueIds.length))
  let nextIndex = 0

  const fetchOne = async (evidenceId: string): Promise<Evidence | undefined> => {
    const key = evidenceCacheKey(sessionId, evidenceId)
    const cached = liveEvidenceCache[key]
    if (cached && (cached.status !== 'available' || Boolean(cached.excerpt || cached.sourceUrl))) {
      return cached
    }
    let pending = inFlightEvidence.get(key)
    if (!pending) {
      pending = getLiveEvidence(sessionId, evidenceId)
        .then((detail) => {
          onLoaded?.(detail)
          return detail
        })
        .catch(() => undefined)
        .finally(() => {
          inFlightEvidence.delete(key)
        })
      inFlightEvidence.set(key, pending)
    }
    return pending
  }

  const workers = Array.from({ length: limit }, async () => {
    while (nextIndex < uniqueIds.length) {
      const idx = nextIndex++
      settled[idx] = await fetchOne(uniqueIds[idx])
    }
  })

  await Promise.all(workers)
  return settled.filter((item): item is Evidence => Boolean(item))
}

function normalizeOrchestratorTrace(raw: unknown): OrchestratorTrace | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const obj = raw as Record<string, unknown>
  const topology = typeof obj.topology === 'string' ? obj.topology : 'legacy'
  const endReason = typeof obj.endReason === 'string' ? obj.endReason : null
  const converged = Boolean(obj.converged)
  const convergenceReason = typeof obj.convergenceReason === 'string' ? obj.convergenceReason : undefined
  const interrupted = Boolean(obj.interrupted)
  const steps = typeof obj.steps === 'number' && Number.isFinite(obj.steps) ? obj.steps : 0
  const routingLog = Array.isArray(obj.routingLog)
    ? (obj.routingLog.filter((item) => item && typeof item === 'object') as OrchestratorRoutingEntry[])
    : []

  const parallelBatches: ParallelBatchMetric[] | undefined = Array.isArray(obj.parallelBatches)
    ? obj.parallelBatches
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => ({
          round: typeof item.round === 'number' ? item.round : 1,
          roles: Array.isArray(item.roles) ? item.roles.filter((r): r is string => typeof r === 'string') : [],
          workerLatenciesMs: Array.isArray(item.workerLatenciesMs)
            ? item.workerLatenciesMs.filter((n): n is number => typeof n === 'number')
            : [],
          agreement: typeof item.agreement === 'number' ? item.agreement : null,
          distinctness: typeof item.distinctness === 'number' ? item.distinctness : null,
        }))
    : undefined

  const speakerGateLog: SpeakerGateWave[] | undefined = Array.isArray(obj.speakerGateLog)
    ? obj.speakerGateLog
        .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
        .map((item) => ({
          wave: typeof item.wave === 'number' ? item.wave : 1,
          round: typeof item.round === 'number' ? item.round : 1,
          passIndex: typeof item.passIndex === 'number' ? item.passIndex : 1,
          isSupplement: Boolean(item.isSupplement),
          source: typeof item.source === 'string' ? item.source : 'heuristic_gate',
          messagePreview: typeof item.messagePreview === 'string' ? item.messagePreview : '',
          speakers: Array.isArray(item.speakers) ? item.speakers.filter((r): r is string => typeof r === 'string') : [],
          skippedRoleIds: Array.isArray(item.skippedRoleIds)
            ? item.skippedRoleIds.filter((r): r is string => typeof r === 'string')
            : [],
          decisions: Array.isArray(item.decisions)
            ? item.decisions
                .filter((d): d is Record<string, unknown> => Boolean(d && typeof d === 'object'))
                .map((d) => ({
                  roleId: typeof d.roleId === 'string' ? d.roleId : '',
                  name: typeof d.name === 'string' ? d.name : '',
                  shouldSpeak: Boolean(d.shouldSpeak),
                  priority: typeof d.priority === 'number' ? d.priority : 99,
                  reason: typeof d.reason === 'string' ? d.reason : '',
                }))
            : [],
          emotionEscalated: Boolean(item.emotionEscalated),
        }))
    : undefined

  return {
    topology,
    endReason,
    converged,
    convergenceReason,
    interrupted,
    interrupts: Array.isArray(obj.interrupts)
      ? (obj.interrupts as OrchestratorTrace['interrupts'])
      : undefined,
    checkpointId: typeof obj.checkpointId === 'string' ? obj.checkpointId : null,
    steps,
    routingLog,
    parallelBatches,
    speakerGateLog,
    emotionEscalated: typeof obj.emotionEscalated === 'boolean' ? obj.emotionEscalated : undefined,
    elapsedMs: typeof obj.elapsedMs === 'number' ? obj.elapsedMs : undefined,
  }
}

export async function getLiveOrchestrator(sessionId: string): Promise<OrchestratorTrace | null> {
  if (!sessionId) return null
  try {
    const raw = await authorized(sessionPath(sessionId) + '/orchestrator')
    return normalizeOrchestratorTrace(raw)
  } catch {
    return null
  }
}

export async function getLiveExport(id: string, visibleEvidence: Evidence[]) {
  const file = readExport(await authorized(sessionPath(id) + '/export'), id, 'live')
  const restricted = new Set(visibleEvidence.filter((item) => item.exportStatus === 'restricted').map((item) => item.id))
  if (file.evidence.some((item) => restricted.has(item.id) && item.status !== 'restricted')) {
    throw new ContractError('导出文件的权限与本场资料限制不符。')
  }
  return file
}

export function liveMessage(error: unknown) {
  if (error instanceof LiveError || error instanceof ContractError) return error.message
  return '请求未完成，请重试。'
}
