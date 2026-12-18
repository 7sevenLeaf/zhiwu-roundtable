import { Capacitor, CapacitorHttp } from '@capacitor/core'
import { computed, reactive } from 'vue'

export type AppRunMode = 'local' | 'server'

export interface ServerUser {
  id: string
  username: string
  displayName: string
  createdAt?: string | number
}

export interface ServerModelInfo {
  provider: string
  modelId: string
  baseUrl: string
  healthy: boolean
  deepseekDisabled: boolean
  detail?: string
}

export interface ServerOrchestratorInfo {
  available: boolean
  enabled: boolean
  topology: string
  configuredTopology?: string
  plugins: string[]
  engine?: string
}

export interface ServerStorageInfo {
  backend: string
  path?: string
  healthy: boolean
}

export interface ServerInfo {
  mode: string
  contract: string
  model: ServerModelInfo
  storage: ServerStorageInfo
  orchestrator: ServerOrchestratorInfo
  raw: Record<string, unknown>
}

export interface ServerStudentProfile {
  school_tier?: string | null
  major?: string | null
  grade?: string | null
  gpa?: number | null
  avg_score?: number | null
  rank_pct?: number | null
  language_score?: string | null
  target_region?: string | null
  target_paths?: string[]
  budget_note?: string | null
  key_constraints?: string[]
  experience?: string | null
  time_constraint?: string | null
  weekly_hours?: number | null
}

export interface LepisArchetypeMatch {
  persona_id: string
  synthetic_name: string
  cluster_name: string
  match_percentage: number
  reasons: string[]
  speaking_style?: string
  stage_goal?: string
}

export interface ServerTwinSummary {
  coverage: number
  missing_required_slots: string[]
  goals: string[]
  milestones: string[]
  open_questions: string[]
  streak: number
  turn_count: number
  next_actions: string[]
  recent_memory: Array<{ at?: number; session_id?: string; kind?: string; summary: string }>
}

export interface ServerProfileResponse {
  user?: ServerUser
  profile: ServerStudentProfile
  goal: string
  twin: ServerTwinSummary
  layered_persona?: Record<string, unknown> | null
  lepis_matches: LepisArchetypeMatch[]
  m9_isolated: boolean
}

export interface ServerProjectRecord {
  id: string
  mode: 'live' | 'local' | 'replay'
  title: string
  pinned?: boolean
  updatedAt: number
  config?: Record<string, unknown>
  liveStatus?: 'queued' | 'running' | 'completed' | 'failed'
  liveTurns?: number
  liveMaxTurns?: number
  liveRoles?: Array<{
    id: string
    type: 'student' | 'teacher'
    name: string
    expertise: string
    knowledgeBoundary: string
  }>
}

export interface LepisBehaviorParams {
  patience?: number
  vigilance?: number
  expressiveness?: number
  aggressiveness?: number
  emotional_stability?: number
  tradeoff_threshold?: number
}

export interface LepisPersonaCard {
  persona_id: string
  role: string
  synthetic_name: string
  cluster_id?: number
  cluster_name?: string
  highlights?: string[]
  speaking_style?: string
  knowledge_boundary?: string[]
  negative_triggers?: string[]
  behavior_params?: LepisBehaviorParams | null
  required_fields?: string[]
  adaptive_fields?: string[]
  fields?: Record<string, string>
}

export interface LepisRoundtableTeacher {
  id: string
  name: string
  title: string
  avatar?: string
  expertise: string
  angle?: string
  avoid?: string
  style?: string
  boundary: string
  keywords?: string[]
}

export interface LepisCatalogResponse {
  m9_isolated: boolean
  counts?: {
    lepisStudents: number
    lepisTeachers: number
    roundtableTeachers: number
  }
  students: LepisPersonaCard[]
  teachers: LepisPersonaCard[]
  roundtable_teachers: LepisRoundtableTeacher[]
  uiCards?: {
    students: LepisPersonaCard[]
    teachers: LepisPersonaCard[]
  }
}

export class ServerModeError extends Error {
  constructor(message: string, readonly status = 0) {
    super(message)
  }
}

const MODE_STORAGE_KEY = 'zhiwu:run-mode:v1'
const BASE_URL_STORAGE_KEY = 'zhiwu:server-base-url:v1'
const AUTH_STORAGE_KEY = 'zhiwu:server-auth:v1'
const EXPLICIT_LOCAL_STORAGE_KEY = 'zhiwu:explicit-local:v1'

interface PersistedAuth {
  scope: string
  accessToken: string
  user: ServerUser
}

function isLoopbackHost(hostname: string): boolean {
  const h = hostname.toLowerCase()
  return h === '127.0.0.1' || h === 'localhost' || h === '[::1]' || h === '::1'
}

function isPrivateCampusHost(hostname: string): boolean {
  const h = hostname.toLowerCase()
  if (isLoopbackHost(h)) return true
  if (/^10\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(h)) return true
  if (/^192\.168\.\d{1,3}\.\d{1,3}$/.test(h)) return true
  if (/^172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}$/.test(h)) return true
  if (h.endsWith('.local') || h.endsWith('.lan') || h.endsWith('.internal')) return true
  return false
}

function browserHttpOrigin(): string {
  if (typeof window === 'undefined' || !window.location) return ''
  const { protocol, hostname, origin } = window.location
  if ((protocol === 'http:' || protocol === 'https:') && hostname && origin && origin !== 'null') {
    return origin.replace(/\/+$/, '')
  }
  return ''
}

function isRemoteWebServerOrigin(): boolean {
  if (Capacitor.isNativePlatform()) return false
  const origin = browserHttpOrigin()
  if (!origin || typeof window === 'undefined') return false
  return !isLoopbackHost(window.location.hostname)
}

function isSameOriginProductionSpa(): boolean {
  if (Capacitor.isNativePlatform() || import.meta.env.DEV) return false
  const origin = browserHttpOrigin()
  if (!origin || typeof window === 'undefined') return false
  if (!isLoopbackHost(window.location.hostname)) return true
  // On loopback in production build, treat non-Vite-preview ports (e.g. FastAPI :8000/:8080) as single-origin SPA.
  const port = window.location.port
  return Boolean(port && port !== '5173' && port !== '4173')
}

export const isThinClientMode: boolean =
  (import.meta.env.VITE_THIN_CLIENT ?? '').trim().toLowerCase() === 'true' ||
  isSameOriginProductionSpa()

const scopeChangeListeners = new Set<() => void>()
let lepisCatalogScope = ''

export function onServerScopeChanged(listener: () => void): () => void {
  scopeChangeListeners.add(listener)
  return () => {
    scopeChangeListeners.delete(listener)
  }
}

function notifyServerScopeChanged(): void {
  lepisCatalogScope = ''
  for (const listener of scopeChangeListeners) {
    try {
      listener()
    } catch {
      // Ignore listener errors.
    }
  }
}

function defaultEnvBaseUrl(): string {
  const raw = (import.meta.env.VITE_API_BASE_URL ?? '').trim()
  const fromEnv = normalizeApiBaseUrl(raw)
  if (fromEnv) return fromEnv
  const origin = browserHttpOrigin()
  if (origin && (isRemoteWebServerOrigin() || isSameOriginProductionSpa())) {
    return `${origin}/api/v1`
  }
  return 'http://127.0.0.1:8000/api/v1'
}

export function normalizeApiBaseUrl(raw: string): string {
  const trimmed = raw.trim().replace(/\/+$/, '')
  if (!trimmed) return ''
  try {
    let candidate = trimmed
    if (candidate.startsWith('/')) {
      const origin = browserHttpOrigin()
      if (!origin) return ''
      candidate = `${origin}${candidate}`
    }
    const withPath = candidate.endsWith('/api/v1') ? candidate : `${candidate}/api/v1`
    const url = new URL(withPath)
    const origin = browserHttpOrigin()
    const sameOriginHttp = Boolean(origin && url.protocol === 'http:' && url.origin === origin)
    const allowedHttp =
      url.protocol === 'http:' &&
      (isPrivateCampusHost(url.hostname) || sameOriginHttp || import.meta.env.DEV)
    const allowedProtocol = url.protocol === 'https:' || allowedHttp
    if (!allowedProtocol || url.username || url.password || url.search || url.hash) return ''
    return url.href.replace(/\/+$/, '')
  } catch {
    return ''
  }
}

function readStorageString(key: string): string {
  try {
    return localStorage.getItem(key) ?? ''
  } catch {
    return ''
  }
}

function writeStorageString(key: string, value: string): void {
  try {
    localStorage.setItem(key, value)
  } catch {
    // Ignore storage quota errors in restricted environments.
  }
}

function removeStorageKey(key: string): void {
  try {
    localStorage.removeItem(key)
  } catch {
    // Ignore storage errors.
  }
}

function loadPersistedAuth(scope: string): PersistedAuth | null {
  try {
    const raw = localStorage.getItem(AUTH_STORAGE_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<PersistedAuth>
    if (
      parsed &&
      parsed.scope === scope &&
      typeof parsed.accessToken === 'string' &&
      parsed.accessToken.length > 0 &&
      parsed.user &&
      typeof parsed.user.username === 'string'
    ) {
      return parsed as PersistedAuth
    }
  } catch {
    // Ignore corrupt local auth state.
  }
  return null
}

function detectInitialMode(): AppRunMode {
  if (isThinClientMode) return 'server'
  const saved = readStorageString(MODE_STORAGE_KEY)
  if (saved === 'local' || saved === 'server') return saved
  const envDefaultMode = (import.meta.env.VITE_DEFAULT_SERVER_MODE ?? '').trim().toLowerCase()
  if (envDefaultMode === 'server' || envDefaultMode === 'local') return envDefaultMode
  const envConfigured = Boolean(normalizeApiBaseUrl(import.meta.env.VITE_API_BASE_URL ?? ''))
  if (envConfigured) return 'server'
  if (isRemoteWebServerOrigin() || isSameOriginProductionSpa()) return 'server'
  return 'local'
}

function detectInitialBaseUrl(): string {
  const origin = browserHttpOrigin()
  if (isThinClientMode && isSameOriginProductionSpa() && origin) {
    return `${origin}/api/v1`
  }
  const saved = normalizeApiBaseUrl(readStorageString(BASE_URL_STORAGE_KEY))
  return saved || defaultEnvBaseUrl()
}

const initialBaseUrl = detectInitialBaseUrl()
const initialAuth = loadPersistedAuth(initialBaseUrl)

export const serverModeState = reactive<{
  mode: AppRunMode
  apiBaseUrl: string
  accessToken: string
  user: ServerUser | null
  serverInfo: ServerInfo | null
  profileData: ServerProfileResponse | null
  lepisCatalog: LepisCatalogResponse | null
  drawerOpen: boolean
  loadingInfo: boolean
  lastError: string
}>({
  mode: detectInitialMode(),
  apiBaseUrl: initialBaseUrl,
  accessToken: initialAuth?.accessToken ?? '',
  user: initialAuth?.user ?? null,
  serverInfo: null,
  profileData: null,
  lepisCatalog: null,
  drawerOpen: false,
  loadingInfo: false,
  lastError: '',
})

export const isServerMode = computed(() => serverModeState.mode === 'server')
export const isServerAuthenticated = computed(
  () => serverModeState.mode === 'server' && Boolean(serverModeState.accessToken && serverModeState.user),
)

export function getActiveServerBaseUrl(): string {
  if (serverModeState.mode !== 'server') return ''
  return normalizeApiBaseUrl(serverModeState.apiBaseUrl)
}

export function getServerAuthToken(): string {
  if (serverModeState.mode !== 'server') return ''
  return serverModeState.accessToken
}

export function openServerModeDrawer(): void {
  serverModeState.drawerOpen = true
}

export function closeServerModeDrawer(): void {
  serverModeState.drawerOpen = false
}

export function setAppRunMode(mode: AppRunMode): void {
  const effectiveMode: AppRunMode = isThinClientMode ? 'server' : mode
  serverModeState.mode = effectiveMode
  serverModeState.lastError = ''
  writeStorageString(MODE_STORAGE_KEY, effectiveMode)
  if (effectiveMode === 'local') {
    writeStorageString(EXPLICIT_LOCAL_STORAGE_KEY, '1')
  } else {
    removeStorageKey(EXPLICIT_LOCAL_STORAGE_KEY)
    const auth = loadPersistedAuth(serverModeState.apiBaseUrl)
    serverModeState.accessToken = auth?.accessToken ?? ''
    serverModeState.user = auth?.user ?? null
  }
}

let autoProbePromise: Promise<string> | null = null

async function probeCatalogEndpoint(baseUrl: string, timeoutMs = 2600): Promise<boolean> {
  const normalized = normalizeApiBaseUrl(baseUrl)
  if (!normalized) return false
  const url = `${normalized}/catalog`
  try {
    let status = 0
    let body: unknown
    if (Capacitor.isNativePlatform()) {
      const response = await CapacitorHttp.request({
        url,
        method: 'GET',
        headers: { Accept: 'application/json' },
        disableRedirects: true,
        connectTimeout: timeoutMs,
        readTimeout: timeoutMs,
        responseType: 'text',
      })
      status = response.status
      body = response.data
    } else {
      const response = await fetch(url, {
        method: 'GET',
        headers: { Accept: 'application/json' },
        redirect: 'error',
        cache: 'no-store',
        signal: AbortSignal.timeout(timeoutMs),
      })
      status = response.status
      body = await response.text()
    }
    if (status !== 200) return false
    const parsed = typeof body === 'string' ? JSON.parse(body) : body
    return Boolean(parsed && typeof parsed === 'object' && Array.isArray((parsed as Record<string, unknown>).roles))
  } catch {
    return false
  }
}

export async function autoProbeLiveBackend(force = false): Promise<string> {
  if (!force && autoProbePromise) return autoProbePromise
  const runner = (async () => {
    const explicitLocal = !isThinClientMode && readStorageString(EXPLICIT_LOCAL_STORAGE_KEY) === '1'
    if (explicitLocal && serverModeState.mode === 'local' && !force) {
      return ''
    }

    const candidates: string[] = []
    const pushCandidate = (raw: string) => {
      const norm = normalizeApiBaseUrl(raw)
      if (norm && !candidates.includes(norm)) candidates.push(norm)
    }

    const origin = browserHttpOrigin()
    const envBase = (import.meta.env.VITE_API_BASE_URL ?? '').trim()
    if (serverModeState.mode === 'server') {
      pushCandidate(serverModeState.apiBaseUrl)
    }
    if (envBase) {
      pushCandidate(envBase)
    }
    if (origin) {
      pushCandidate(`${origin}/api/v1`)
    }
    const saved = readStorageString(BASE_URL_STORAGE_KEY)
    if (saved) {
      pushCandidate(saved)
    }
    if (!Capacitor.isNativePlatform() && typeof window !== 'undefined' && isLoopbackHost(window.location.hostname)) {
      pushCandidate('http://127.0.0.1:8000/api/v1')
    }

    for (const candidate of candidates) {
      if (await probeCatalogEndpoint(candidate)) {
        const changed = candidate !== serverModeState.apiBaseUrl
        serverModeState.apiBaseUrl = candidate
        if (serverModeState.mode !== 'server') {
          serverModeState.mode = 'server'
        }
        if (changed) {
          const auth = loadPersistedAuth(candidate)
          serverModeState.accessToken = auth?.accessToken ?? ''
          serverModeState.user = auth?.user ?? null
          notifyServerScopeChanged()
        }
        return candidate
      }
    }
    return ''
  })()

  autoProbePromise = runner
  try {
    return await runner
  } finally {
    if (autoProbePromise === runner) {
      // Allow re-probing if nothing was found so user can start backend later.
      const found = await runner.catch(() => '')
      if (!found) autoProbePromise = null
    }
  }
}

export function setServerApiBaseUrl(rawUrl: string): boolean {
  const normalized = normalizeApiBaseUrl(rawUrl)
  if (!normalized) return false
  const changed = normalized !== serverModeState.apiBaseUrl
  serverModeState.apiBaseUrl = normalized
  writeStorageString(BASE_URL_STORAGE_KEY, normalized)
  if (changed) {
    const auth = loadPersistedAuth(normalized)
    serverModeState.accessToken = auth?.accessToken ?? ''
    serverModeState.user = auth?.user ?? null
    serverModeState.serverInfo = null
    serverModeState.profileData = null
    serverModeState.lepisCatalog = null
    notifyServerScopeChanged()
  }
  return true
}

function persistAuth(accessToken: string, user: ServerUser): void {
  serverModeState.accessToken = accessToken
  serverModeState.user = user
  const record: PersistedAuth = {
    scope: serverModeState.apiBaseUrl,
    accessToken,
    user,
  }
  writeStorageString(AUTH_STORAGE_KEY, JSON.stringify(record))
}

export function clearServerAuth(): void {
  serverModeState.accessToken = ''
  serverModeState.user = null
  serverModeState.profileData = null
  removeStorageKey(AUTH_STORAGE_KEY)
  notifyServerScopeChanged()
}

async function serverRequest<T = Record<string, unknown>>(
  path: string,
  {
    method = 'GET',
    data,
    requireAuth = false,
    timeoutMs = 10000,
  }: {
    method?: 'GET' | 'POST' | 'PUT' | 'DELETE'
    data?: unknown
    requireAuth?: boolean
    timeoutMs?: number
  } = {},
): Promise<T> {
  const base = normalizeApiBaseUrl(serverModeState.apiBaseUrl)
  if (!base) throw new ServerModeError('请填写有效的服务器地址（例如 http://127.0.0.1:8000/api/v1）。')
  const token = serverModeState.accessToken
  if (requireAuth && !token) {
    throw new ServerModeError('请先登录服务器账号以访问个人画像与云端项目。', 401)
  }

  const url = base + path
  const headers: Record<string, string> = { Accept: 'application/json' }
  if (data !== undefined) headers['Content-Type'] = 'application/json'
  if (token) headers.Authorization = `Bearer ${token}`

  let status = 0
  let body: unknown
  try {
    if (Capacitor.isNativePlatform()) {
      const response = await CapacitorHttp.request({
        url,
        method,
        data,
        headers,
        disableRedirects: true,
        connectTimeout: 6000,
        readTimeout: timeoutMs,
        responseType: 'text',
      })
      status = response.status
      body = response.data
    } else {
      const response = await fetch(url, {
        method,
        headers,
        body: data === undefined ? undefined : JSON.stringify(data),
        redirect: 'error',
        cache: 'no-store',
        signal: AbortSignal.timeout(timeoutMs),
      })
      status = response.status
      body = await response.text()
    }
  } catch {
    throw new ServerModeError('无法连接到服务器，请确认后端服务已启动且地址正确。')
  }

  if (typeof body === 'string') {
    try {
      body = body ? JSON.parse(body) : {}
    } catch {
      body = {}
    }
  }

  if (status === 401 && token) {
    clearServerAuth()
    throw new ServerModeError('登录凭据已失效，请重新登录。', 401)
  }

  if (status < 200 || status >= 300) {
    const rec = (body ?? {}) as Record<string, unknown>
    const errObj = (rec.error ?? {}) as Record<string, unknown>
    const detail = typeof rec.detail === 'string' ? rec.detail : ''
    const msg =
      (typeof errObj.message === 'string' && errObj.message) ||
      detail ||
      (status === 409 ? '该用户名已被注册或数据冲突。' : '服务器请求未完成，请稍后重试。')
    throw new ServerModeError(msg, status)
  }

  return (body ?? {}) as T
}

function asObj(val: unknown): Record<string, unknown> {
  return val && typeof val === 'object' && !Array.isArray(val) ? (val as Record<string, unknown>) : {}
}

function asStr(val: unknown, fallback = ''): string {
  return typeof val === 'string' ? val : fallback
}

function asBool(val: unknown, fallback = false): boolean {
  return typeof val === 'boolean' ? val : fallback
}

function asNum(val: unknown, fallback = 0): number {
  return typeof val === 'number' && Number.isFinite(val) ? val : fallback
}

function normalizeEpochMs(val: unknown, fallback: number): number {
  const n = asNum(val, fallback)
  return n > 0 && n < 1e11 ? Math.round(n * 1000) : n
}

function asStrArray(val: unknown): string[] {
  return Array.isArray(val) ? val.filter((x): x is string => typeof x === 'string') : []
}

function normalizeUser(raw: unknown): ServerUser {
  const obj = asObj(raw)
  const username = asStr(obj.username || obj.name, 'user')
  return {
    id: asStr(obj.id || obj.user_id || obj.userId, username),
    username,
    displayName: asStr(obj.displayName || obj.display_name, username),
    createdAt: typeof obj.createdAt === 'string' || typeof obj.createdAt === 'number'
      ? obj.createdAt
      : typeof obj.created_at === 'string' || typeof obj.created_at === 'number'
        ? obj.created_at
        : undefined,
  }
}

export function formatServerModelShort(modelId?: string | null): string {
  const raw = (modelId || '').trim()
  if (!raw || raw.toLowerCase() === 'local-llm') return '在线'
  const lower = raw.toLowerCase()
  if (lower.includes('loyal')) return 'Loyal-6GB'
  const withoutOrg = raw.includes('/') ? raw.slice(raw.lastIndexOf('/') + 1) : raw
  const cleaned = withoutOrg
    .replace(/-(?:instruct|it|gguf|fp16|bf16|q\d+_[a-z0-9_]+)$/i, '')
    .trim()
  const display = cleaned || withoutOrg
  return display.length > 18 ? display.slice(0, 18) : display
}

function normalizeServerInfo(raw: Record<string, unknown>): ServerInfo {
  const modelRaw = asObj(raw.model || raw.qwen || raw.llm)
  const storageRaw = asObj(raw.storage || raw.database)
  const orchRaw = asObj(raw.orchestrator)

  const modelId = asStr(
    modelRaw.modelId || modelRaw.model_id || modelRaw.model || raw.model_id,
    'local-llm',
  )
  const baseUrl = asStr(
    modelRaw.baseUrl || modelRaw.base_url || modelRaw.endpoint || raw.local_qwen_base_url,
    'http://127.0.0.1:18080/v1',
  )
  const healthy = asBool(
    modelRaw.healthy ?? modelRaw.available ?? modelRaw.ok ?? raw.qwen_healthy,
    false,
  )
  const deepseekDisabled = asBool(
    modelRaw.deepseekDisabled ?? modelRaw.deepseek_disabled ?? raw.deepseek_disabled,
    true,
  )

  return {
    mode: asStr(raw.mode, 'server'),
    contract: asStr(raw.contract, 'zhiwu-roundtable/v1'),
    model: {
      provider: asStr(modelRaw.provider || modelRaw.backend, 'local_qwen_openai_compat'),
      modelId,
      baseUrl,
      healthy,
      deepseekDisabled,
      detail: asStr(modelRaw.detail || modelRaw.status),
    },
    storage: {
      backend: asStr(storageRaw.backend || storageRaw.engine || raw.storage_backend, 'sqlite_wal'),
      path: asStr(storageRaw.path || storageRaw.db_path),
      healthy: asBool(storageRaw.healthy ?? storageRaw.ok, true),
    },
    orchestrator: {
      available: asBool(orchRaw.available, asStrArray(orchRaw.plugins || orchRaw.available_topologies).length > 0),
      enabled: asBool(orchRaw.enabled, false),
      topology: asStr(orchRaw.topology || orchRaw.active_plugin, 'legacy'),
      configuredTopology: asStr(orchRaw.configuredTopology || orchRaw.topology, 'supervisor'),
      plugins: asStrArray(orchRaw.plugins || orchRaw.available_topologies),
      engine: asStr(orchRaw.engine, 'agent_orchestrator'),
    },
    raw,
  }
}

function normalizeProfileResponse(raw: Record<string, unknown>): ServerProfileResponse {
  const profileRaw = asObj(raw.profile || asObj(raw.twin).profile)
  const twinRaw = asObj(raw.twin)
  const matchesRaw = Array.isArray(raw.lepis_matches)
    ? raw.lepis_matches
    : Array.isArray(raw.matches)
      ? raw.matches
      : Array.isArray(raw.archetype_matches)
        ? raw.archetype_matches
        : []

  const goals = asStrArray(twinRaw.goals)
  const explicitGoal = asStr(raw.goal || twinRaw.current_goal || goals[goals.length - 1] || '')

  const matches: LepisArchetypeMatch[] = matchesRaw.map((item) => {
    const m = asObj(item)
    return {
      persona_id: asStr(m.persona_id || m.personaId),
      synthetic_name: asStr(m.synthetic_name || m.syntheticName || m.name, '学生画像'),
      cluster_name: asStr(m.cluster_name || m.clusterName),
      match_percentage: asNum(m.match_percentage ?? m.matchPercentage ?? m.similarity, 0),
      reasons: asStrArray(m.reasons),
      speaking_style: asStr(m.speaking_style || m.speakingStyle),
      stage_goal: asStr(m.stage_goal || m.stageGoal),
    }
  })

  const memRaw = Array.isArray(twinRaw.recent_memory) ? twinRaw.recent_memory : []
  const recentMemory = memRaw
    .map((m) => asObj(m))
    .filter((m) => typeof m.summary === 'string')
    .map((m) => ({
      at: typeof m.at === 'number' ? m.at : undefined,
      session_id: asStr(m.session_id),
      kind: asStr(m.kind),
      summary: asStr(m.summary),
    }))

  return {
    user: raw.user ? normalizeUser(raw.user) : undefined,
    profile: {
      school_tier: asStr(profileRaw.school_tier) || null,
      major: asStr(profileRaw.major) || null,
      grade: asStr(profileRaw.grade) || null,
      gpa: typeof profileRaw.gpa === 'number' ? profileRaw.gpa : null,
      avg_score: typeof profileRaw.avg_score === 'number' ? profileRaw.avg_score : null,
      rank_pct: typeof profileRaw.rank_pct === 'number' ? profileRaw.rank_pct : null,
      language_score: asStr(profileRaw.language_score) || null,
      target_region: asStr(profileRaw.target_region) || null,
      target_paths: asStrArray(profileRaw.target_paths),
      budget_note: asStr(profileRaw.budget_note) || null,
      key_constraints: asStrArray(profileRaw.key_constraints),
      experience: asStr(profileRaw.experience) || null,
      time_constraint: asStr(profileRaw.time_constraint) || null,
      weekly_hours: typeof profileRaw.weekly_hours === 'number' ? profileRaw.weekly_hours : null,
    },
    goal: explicitGoal,
    twin: {
      coverage: asNum(twinRaw.coverage ?? raw.coverage, 0),
      missing_required_slots: asStrArray(twinRaw.missing_required_slots ?? raw.missing_required_slots),
      goals,
      milestones: asStrArray(twinRaw.milestones),
      open_questions: asStrArray(twinRaw.open_questions),
      streak: asNum(twinRaw.streak, 0),
      turn_count: asNum(twinRaw.turn_count, 0),
      next_actions: asStrArray(twinRaw.next_actions),
      recent_memory: recentMemory,
    },
    layered_persona: raw.layered_persona ? asObj(raw.layered_persona) : raw.persona ? asObj(raw.persona) : null,
    lepis_matches: matches,
    m9_isolated: asBool(raw.m9_isolated ?? raw.m9Isolated, true),
  }
}

async function fetchOriginHealthz(baseUrl: string): Promise<Record<string, unknown> | null> {
  const root = baseUrl.replace(/\/api\/v1\/?$/, '')
  if (!root) return null
  const url = `${root}/healthz`
  try {
    let status = 0
    let body: unknown
    if (Capacitor.isNativePlatform()) {
      const response = await CapacitorHttp.request({
        url,
        method: 'GET',
        headers: { Accept: 'application/json' },
        disableRedirects: true,
        connectTimeout: 4000,
        readTimeout: 5000,
        responseType: 'text',
      })
      status = response.status
      body = response.data
    } else {
      const response = await fetch(url, {
        method: 'GET',
        headers: { Accept: 'application/json' },
        redirect: 'error',
        cache: 'no-store',
        signal: AbortSignal.timeout(5000),
      })
      status = response.status
      body = await response.text()
    }
    if (status !== 200) return null
    const parsed = typeof body === 'string' ? JSON.parse(body) : body
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null
  } catch {
    return null
  }
}

export async function fetchServerInfo(): Promise<ServerInfo> {
  serverModeState.loadingInfo = true
  serverModeState.lastError = ''
  try {
    const base = normalizeApiBaseUrl(serverModeState.apiBaseUrl)
    if (!base) throw new ServerModeError('请填写有效的服务器地址（例如 http://127.0.0.1:8000/api/v1）。')
    const health = await fetchOriginHealthz(base)
    if (health && asStr(health.status) === 'ok') {
      const activeModelId = asStr(health.active_model_id || health.active_provider, 'local-llm')
      const activeProvider = asStr(health.active_provider || health.runtime_mode, 'local_free')
      const info: ServerInfo = {
        mode: asStr(health.mode, 'adaptive'),
        contract: asStr(health.contract, 'zhiwu-roundtable/v1'),
        model: {
          provider: activeProvider,
          modelId: activeModelId,
          baseUrl: base,
          healthy: true,
          deepseekDisabled: !asBool(health.is_cloud_model, false),
          detail: asStr(health.runtime_mode, 'ok'),
        },
        storage: {
          backend: asStr(health.db, 'sqlite_wal'),
          healthy: asStr(health.db, 'ok') === 'ok',
        },
        orchestrator: {
          available: asBool(health.host_is_butler, true),
          enabled: asBool(health.host_is_butler, true),
          topology: 'butler_v4',
          configuredTopology: 'butler_v4',
          plugins: ['butler_v4'],
          engine: `butler-${asStr(health.architecture_version, '4.0.0')}`,
        },
        raw: health,
      }
      serverModeState.serverInfo = info
      return info
    }

    const raw = await serverRequest<Record<string, unknown>>('/server/info', { timeoutMs: 6000 })
    const info = normalizeServerInfo(raw)
    serverModeState.serverInfo = info
    return info
  } catch (err) {
    serverModeState.serverInfo = null
    const msg = err instanceof Error ? err.message : '无法读取服务器状态。'
    serverModeState.lastError = msg
    throw err
  } finally {
    serverModeState.loadingInfo = false
  }
}

export async function updateServerOrchestrator(input: {
  enabled?: boolean
  topology?: string
}): Promise<ServerOrchestratorInfo> {
  const raw = await serverRequest<Record<string, unknown>>('/server/orchestrator', {
    method: 'POST',
    data: input,
    timeoutMs: 6000,
  })
  const orch: ServerOrchestratorInfo = {
    available: asBool(raw.available, true),
    enabled: asBool(raw.enabled, false),
    topology: asStr(raw.topology, 'legacy'),
    configuredTopology: asStr(raw.configuredTopology || raw.topology, 'supervisor'),
    plugins: asStrArray(raw.plugins || raw.available_topologies),
    engine: asStr(raw.engine, 'agent_orchestrator'),
  }
  if (serverModeState.serverInfo) {
    serverModeState.serverInfo = {
      ...serverModeState.serverInfo,
      orchestrator: orch,
    }
  }
  return orch
}

export async function registerServerUser(
  username: string,
  password: string,
  displayName?: string,
): Promise<{ accessToken: string; user: ServerUser }> {
  const payload: Record<string, string> = {
    username: username.trim(),
    password,
  }
  if (displayName?.trim()) {
    payload.displayName = displayName.trim()
  }
  let raw: Record<string, unknown>
  try {
    raw = await serverRequest<Record<string, unknown>>('/auth/register', {
      method: 'POST',
      data: payload,
    })
  } catch (err) {
    if (err instanceof ServerModeError && err.status === 404) {
      raw = await serverRequest<Record<string, unknown>>('/users/register', {
        method: 'POST',
        data: payload,
      })
    } else {
      throw err
    }
  }
  const token = asStr(raw.accessToken || raw.access_token)
  if (!token) throw new ServerModeError('服务器未返回有效的登录凭据。')
  const user = normalizeUser(raw.account ?? raw.user ?? { username: payload.username, displayName: payload.displayName })
  persistAuth(token, user)
  return { accessToken: token, user }
}

export async function loginServerUser(
  username: string,
  password: string,
): Promise<{ accessToken: string; user: ServerUser }> {
  let raw: Record<string, unknown>
  try {
    raw = await serverRequest<Record<string, unknown>>('/auth/login', {
      method: 'POST',
      data: { username: username.trim(), password },
    })
  } catch (err) {
    if (err instanceof ServerModeError && err.status === 404) {
      raw = await serverRequest<Record<string, unknown>>('/users/login', {
        method: 'POST',
        data: { username: username.trim(), password },
      })
    } else {
      throw err
    }
  }
  const token = asStr(raw.accessToken || raw.access_token)
  if (!token) throw new ServerModeError('服务器未返回有效的登录凭据。')
  const user = normalizeUser(raw.account ?? raw.user ?? { username: username.trim() })
  persistAuth(token, user)
  return { accessToken: token, user }
}

export async function logoutServerUser(): Promise<void> {
  const hasToken = Boolean(serverModeState.accessToken)
  const hasBase = Boolean(normalizeApiBaseUrl(serverModeState.apiBaseUrl))
  try {
    if (hasToken && hasBase) {
      await serverRequest('/users/logout', {
        method: 'POST',
        requireAuth: true,
        timeoutMs: 3000,
      })
    }
  } catch {
    // Best-effort remote token revocation; always clear local auth state.
  } finally {
    clearServerAuth()
  }
}

export async function fetchMyProfile(): Promise<ServerProfileResponse> {
  const raw = await serverRequest<Record<string, unknown>>('/users/me/profile', {
    method: 'GET',
    requireAuth: true,
  })
  const normalized = normalizeProfileResponse(raw)
  serverModeState.profileData = normalized
  return normalized
}

export async function updateMyProfile(input: {
  profile?: ServerStudentProfile
  goal?: string
}): Promise<ServerProfileResponse> {
  const raw = await serverRequest<Record<string, unknown>>('/users/me/profile', {
    method: 'PUT',
    data: input,
    requireAuth: true,
  })
  const normalized = normalizeProfileResponse(raw)
  serverModeState.profileData = normalized
  return normalized
}

export async function fetchMyServerProjects(): Promise<ServerProjectRecord[]> {
  const raw = await serverRequest<Record<string, unknown> | ServerProjectRecord[]>('/users/me/projects', {
    method: 'GET',
    requireAuth: true,
  })
  const list = Array.isArray(raw)
    ? raw
    : Array.isArray((raw as Record<string, unknown>).projects)
      ? ((raw as Record<string, unknown>).projects as unknown[])
      : Array.isArray((raw as Record<string, unknown>).items)
        ? ((raw as Record<string, unknown>).items as unknown[])
        : []

  return list
    .map((item) => asObj(item))
    .filter((item) => typeof item.id === 'string' && item.id.length > 0)
    .map((item) => {
      const modeVal = asStr(item.mode, 'live')
      const mode: 'live' | 'local' | 'replay' =
        modeVal === 'local' || modeVal === 'replay' ? modeVal : 'live'
      return {
        id: asStr(item.id),
        mode,
        title: asStr(item.title, '云端圆桌'),
        pinned: asBool(item.pinned, false),
        updatedAt: normalizeEpochMs(item.updatedAt ?? item.updated_at, Date.now()),
        config: item.config ? asObj(item.config) : undefined,
        liveStatus: asStr(item.liveStatus ?? item.live_status) as ServerProjectRecord['liveStatus'] || undefined,
        liveTurns: typeof item.liveTurns === 'number'
          ? item.liveTurns
          : typeof item.live_turns === 'number'
            ? item.live_turns
            : undefined,
        liveMaxTurns: typeof item.liveMaxTurns === 'number'
          ? item.liveMaxTurns
          : typeof item.live_max_turns === 'number'
            ? item.live_max_turns
            : undefined,
        liveRoles: Array.isArray(item.liveRoles ?? item.live_roles)
          ? ((item.liveRoles ?? item.live_roles) as ServerProjectRecord['liveRoles'])
          : undefined,
      }
    })
}

export async function upsertMyServerProject(project: ServerProjectRecord): Promise<ServerProjectRecord> {
  const raw = await serverRequest<Record<string, unknown>>('/users/me/projects', {
    method: 'POST',
    data: project,
    requireAuth: true,
  })
  const obj = asObj(raw.project ?? raw)
  return {
    ...project,
    id: asStr(obj.id, project.id),
    title: asStr(obj.title, project.title),
    updatedAt: normalizeEpochMs(obj.updatedAt ?? obj.updated_at, project.updatedAt),
  }
}

export async function deleteMyServerProject(projectId: string): Promise<void> {
  await serverRequest(`/users/me/projects/${encodeURIComponent(projectId)}`, {
    method: 'DELETE',
    requireAuth: true,
  })
}

export async function fetchLepisPersonas(force = false): Promise<LepisCatalogResponse> {
  const currentScope = serverModeState.apiBaseUrl
  if (!force && serverModeState.lepisCatalog && lepisCatalogScope === currentScope) {
    return serverModeState.lepisCatalog
  }
  const raw = await serverRequest<Record<string, unknown>>('/personas/lepis', {
    method: 'GET',
  })
  const studentsRaw = Array.isArray(raw.students) ? raw.students : []
  const teachersRaw = Array.isArray(raw.teachers) ? raw.teachers : []
  const rtRaw = Array.isArray(raw.roundtable_teachers ?? raw.roundtableTeachers)
    ? ((raw.roundtable_teachers ?? raw.roundtableTeachers) as unknown[])
    : []

  const mapBehaviorParams = (val: unknown): LepisBehaviorParams | null => {
    const o = asObj(val)
    const keys: Array<keyof LepisBehaviorParams> = [
      'patience',
      'vigilance',
      'expressiveness',
      'aggressiveness',
      'emotional_stability',
      'tradeoff_threshold',
    ]
    const out: LepisBehaviorParams = {}
    let hasAny = false
    for (const key of keys) {
      if (typeof o[key] === 'number' && Number.isFinite(o[key] as number)) {
        out[key] = o[key] as number
        hasAny = true
      }
    }
    return hasAny ? out : null
  }

  const mapStringRecord = (val: unknown): Record<string, string> | undefined => {
    const o = asObj(val)
    const entries = Object.entries(o).filter(([, v]) => typeof v === 'string' && v.trim().length > 0)
    if (!entries.length) return undefined
    return Object.fromEntries(entries) as Record<string, string>
  }

  const mapCard = (entry: unknown, defaultRole: string): LepisPersonaCard => {
    const o = asObj(entry)
    return {
      persona_id: asStr(o.persona_id || o.id),
      role: asStr(o.role, defaultRole),
      synthetic_name: asStr(o.synthetic_name || o.name, '画像角色'),
      cluster_id: typeof o.cluster_id === 'number' && Number.isFinite(o.cluster_id) ? o.cluster_id : undefined,
      cluster_name: asStr(o.cluster_name),
      highlights: asStrArray(o.highlights),
      speaking_style: asStr(o.speaking_style),
      knowledge_boundary: asStrArray(o.knowledge_boundary),
      negative_triggers: asStrArray(o.negative_triggers),
      behavior_params: mapBehaviorParams(o.behavior_params),
      required_fields: asStrArray(o.required_fields),
      adaptive_fields: asStrArray(o.adaptive_fields),
      fields: mapStringRecord(o.fields),
    }
  }

  const uiCardsRaw = asObj(raw.uiCards)
  const uiStudentsRaw = Array.isArray(uiCardsRaw.students) ? uiCardsRaw.students : []
  const uiTeachersRaw = Array.isArray(uiCardsRaw.teachers) ? uiCardsRaw.teachers : []
  const countsRaw = asObj(raw.counts)

  const students = studentsRaw.map((s) => mapCard(s, 'student'))
  const teachers = teachersRaw.map((t) => mapCard(t, 'teacher'))
  const roundtableTeachers: LepisRoundtableTeacher[] = rtRaw.map((entry) => {
    const o = asObj(entry)
    return {
      id: asStr(o.id),
      name: asStr(o.name),
      title: asStr(o.title),
      avatar: asStr(o.avatar) || undefined,
      expertise: asStr(o.expertise),
      angle: asStr(o.angle) || undefined,
      avoid: asStr(o.avoid) || undefined,
      style: asStr(o.style) || undefined,
      boundary: asStr(o.boundary),
      keywords: asStrArray(o.keywords),
    }
  })

  const catalog: LepisCatalogResponse = {
    m9_isolated: asBool(raw.m9_isolated ?? raw.m9Isolated, true),
    counts: {
      lepisStudents: asNum(countsRaw.lepisStudents, students.length),
      lepisTeachers: asNum(countsRaw.lepisTeachers, teachers.length),
      roundtableTeachers: asNum(countsRaw.roundtableTeachers, roundtableTeachers.length),
    },
    students,
    teachers,
    roundtable_teachers: roundtableTeachers,
    uiCards: uiStudentsRaw.length || uiTeachersRaw.length
      ? {
          students: uiStudentsRaw.map((s) => mapCard(s, 'student')),
          teachers: uiTeachersRaw.map((t) => mapCard(t, 'teacher')),
        }
      : undefined,
  }
  serverModeState.lepisCatalog = catalog
  lepisCatalogScope = currentScope
  return catalog
}

export function getSyncedLepisCatalog(): LepisCatalogResponse | null {
  return serverModeState.lepisCatalog
}

export function getSyncedLepisRoundtableTeacher(roleId: string): LepisRoundtableTeacher | undefined {
  return serverModeState.lepisCatalog?.roundtable_teachers.find((item) => item.id === roleId)
}

export function getSyncedLepisMatches(): LepisArchetypeMatch[] {
  return serverModeState.profileData?.lepis_matches ?? []
}
