import { Capacitor, CapacitorHttp } from '@capacitor/core'
import { shallowRef } from 'vue'
import { z } from 'zod'
import { catalogSchema, createSchema } from '../domain/catalog'
import type { CreateSession } from '../domain/catalog'
import type { Evidence, SessionSnapshot } from '../domain/interview'
import { ContractError, keepsConfirmedState, readEvidence, readExport, readResult, readSnapshot } from '../domain/validateInterview'
import { clearLiveStorage, loadLiveStorage, saveLiveStorage } from './liveStorage'
import type { LiveStorage } from './liveStorage'
import {
  clearServerAuth,
  getActiveServerBaseUrl,
  getServerAuthToken,
  normalizeApiBaseUrl,
  onServerScopeChanged,
  serverModeState,
} from './serverMode'

type CatalogData = z.infer<typeof catalogSchema>

const snapshotEtagCache = new Map<string, { etag: string; snapshot: SessionSnapshot }>()
const catalogCache = new Map<string, { etag: string; data: CatalogData }>()

export function clearLiveCaches(): void {
  snapshotEtagCache.clear()
  catalogCache.clear()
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

function configuredBase() {
  return normalizeApiBaseUrl(import.meta.env.VITE_API_BASE_URL ?? '')
}

export const liveBaseUrl = configuredBase()
export const latestLiveSnapshot = shallowRef<SessionSnapshot>()
let inFlightCreate: Promise<SessionSnapshot> | undefined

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
  }: { method?: 'GET' | 'POST'; data?: unknown; token?: string; key?: string; ifNoneMatch?: string } = {},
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
        connectTimeout: 6000, readTimeout: 15000, responseType: 'text',
      })
      status = response.status
      body = response.data
      etag = readHeaderCaseInsensitive(response.headers, 'etag')
    } else {
      const response = await fetch(url, {
        method, headers, body: data === undefined ? undefined : JSON.stringify(data),
        redirect: 'error', cache: 'no-store', signal: AbortSignal.timeout(15000),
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
  opts: { method?: 'GET' | 'POST'; data?: unknown; token?: string; key?: string } = {},
) {
  return (await requestWithMeta(path, opts)).body
}

async function authorized(path: string, method: 'GET' | 'POST' = 'GET', data?: unknown) {
  const state = await stored()
  if (!state) throw new LiveError('本机没有此访谈的访问凭据，请重新开始。', 401)
  return request(path, { method, data, token: state.accessToken })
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

export async function resumeLive(id: string, expectedVersion: number) {
  const path = sessionPath(id)
  try {
    const response = await authorized(path + '/resume', 'POST', { expectedVersion })
    return readSnapshot(response, 'live', id)
  } catch (error) {
    if (error instanceof LiveError && error.status === 409) return getLiveSnapshot(id)
    throw error
  }
}

export async function submitLiveSupplement(id: string, text: string): Promise<LiveSupplementResult> {
  const clean = text.trim()
  if (!clean) throw new LiveError('请输入要补充的信息。', 400)
  const response = await authorized(sessionPath(id) + '/supplement', 'POST', { text: clean })
  const parsed = supplementResponseSchema.safeParse(response)
  if (!parsed.success) throw new ContractError('轮中补充响应的字段与契约不符。')
  for (const key of snapshotEtagCache.keys()) {
    if (key.endsWith(`::${id}`)) snapshotEtagCache.delete(key)
  }
  return parsed.data
}

export async function getLiveResult(snapshot: SessionSnapshot) {
  return readResult(await authorized(sessionPath(snapshot.id) + '/result'), snapshot)
}

export async function getLiveEvidence(id: string, evidenceId: string) {
  const path = sessionPath(id) + '/evidence/' + pathSegment(evidenceId)
  return readEvidence(await authorized(path), evidenceId)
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
