<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import {
  ArrowRight,
  Check,
  Cloud,
  Cpu,
  Database,
  Layers,
  Login,
  Logout,
  Moon,
  Refresh,
  Server,
  ShieldCheck,
  Sparkles,
  Sun,
  User,
  X,
} from 'reicon-vue'
import { isDarkTheme, toggleTheme } from '../services/theme'
import AppIcon from './AppIcon.vue'
import { clearSyncedServerProjects, syncProjectsWithServer } from '../services/projects'
import {
  closeServerModeDrawer,
  fetchLepisPersonas,
  fetchMyProfile,
  fetchServerInfo,
  formatServerModelShort,
  isServerAuthenticated,
  isServerMode,
  isThinClientMode,
  loginServerUser,
  logoutServerUser,
  registerServerUser,
  serverModeState,
  setAppRunMode,
  setServerApiBaseUrl,
  updateMyProfile,
  updateServerOrchestrator,
  type AppRunMode,
  type LepisPersonaCard,
  type ServerStudentProfile,
} from '../services/serverMode'

type DrawerTab = 'connection' | 'account' | 'profile'

const PENDING_LEPIS_PERSONA_KEY = 'zhiwu:pending-lepis-persona:v1'

const router = useRouter()

const activeTab = ref<DrawerTab>('connection')
const urlInput = ref(serverModeState.apiBaseUrl)
const statusNotice = ref('')
const errorNotice = ref('')

// Auth form
const authMode = ref<'login' | 'register'>('login')
const authUsername = ref('')
const authPassword = ref('')
const authDisplayName = ref('')
const authBusy = ref(false)
const syncBusy = ref(false)
const orchBusy = ref(false)
const syncedCount = ref<number | null>(null)

// Profile editor form
const profileBusy = ref(false)
const showPersonaLibrary = ref(true)
const loadingCatalog = ref(false)
const selectedPersonaCard = ref<LepisPersonaCard | null>(null)

const formSchoolTier = ref('')
const formMajor = ref('')
const formGrade = ref('')
const formGpa = ref('')
const formAvgScore = ref('')
const formRankPct = ref('')
const formWeeklyHours = ref('8')
const formTargetRegion = ref('')
const formExperience = ref('')
const formGoal = ref('')
const formTargetPaths = ref<string[]>([])

const PATH_OPTIONS = ['考研', '保研', '跨考', '读博', '实习就业']
const SCHOOL_TIER_OPTIONS = ['', '985', '211', '双非一本', '双非', '二本']
const GRADE_LABELS = ['', '大一', '大二', '大三', '大四', '研一']

const TOPOLOGY_LABELS: Record<string, string> = {
  supervisor: '主持人统筹',
  selector: '动态点名发言',
  parallel_fanout: '并行多视角',
  swarm: '自由接力讨论',
  legacy: '标准顺序发言',
}

function formatTopologyLabel(key: string): string {
  return TOPOLOGY_LABELS[key] ?? key
}

const coveragePercent = computed(() =>
  Math.round((serverModeState.profileData?.twin.coverage ?? 0) * 100),
)

const serverConcurrency = computed<{ sessionWorkers: number; activeSessions: number; queuedSessions: number } | null>(() => {
  const raw = serverModeState.serverInfo?.raw?.concurrency
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null
  const c = raw as Record<string, unknown>
  const workers = typeof c.sessionWorkers === 'number' ? c.sessionWorkers : 0
  if (workers <= 0) return null
  return {
    sessionWorkers: workers,
    activeSessions: typeof c.activeSessions === 'number' ? c.activeSessions : 0,
    queuedSessions: typeof c.queuedSessions === 'number' ? c.queuedSessions : 0,
  }
})

const selectedTeacherDetail = computed(() => {
  const card = selectedPersonaCard.value
  if (!card || card.role === 'student') return null
  const list = serverModeState.lepisCatalog?.roundtable_teachers ?? []
  return list.find(
    (t) =>
      t.id === card.persona_id ||
      t.name === card.synthetic_name ||
      card.synthetic_name.includes(t.name) ||
      t.name.includes(card.synthetic_name),
  ) ?? null
})

function hydrateProfileForm() {
  const data = serverModeState.profileData
  if (!data) return
  const p = data.profile
  formSchoolTier.value = p.school_tier ?? ''
  formMajor.value = p.major ?? ''
  formGrade.value = p.grade ?? ''
  formGpa.value = p.gpa != null ? String(p.gpa) : ''
  formAvgScore.value = p.avg_score != null ? String(p.avg_score) : ''
  formRankPct.value = p.rank_pct != null ? String(p.rank_pct) : ''
  formWeeklyHours.value = p.weekly_hours != null ? String(p.weekly_hours) : '8'
  formTargetRegion.value = p.target_region ?? ''
  formExperience.value = p.experience ?? ''
  formGoal.value = data.goal ?? ''
  formTargetPaths.value = [...(p.target_paths ?? [])]
}

function clearNotices() {
  statusNotice.value = ''
  errorNotice.value = ''
}

async function ensurePersonaCatalogLoaded() {
  if (!isServerMode.value || serverModeState.lepisCatalog || loadingCatalog.value) return
  loadingCatalog.value = true
  try {
    await fetchLepisPersonas()
  } catch {
    // Catalog is optional when server is unreachable.
  } finally {
    loadingCatalog.value = false
  }
}

async function refreshServerStatus() {
  clearNotices()
  if (urlInput.value.trim() !== serverModeState.apiBaseUrl) {
    const ok = setServerApiBaseUrl(urlInput.value)
    if (!ok) {
      errorNotice.value = '服务地址格式无效，请输入如 /api/v1、http://127.0.0.1:8000/api/v1 或 https://.../api/v1。'
      return
    }
  }
  try {
    const info = await fetchServerInfo()
    statusNotice.value = info.model.healthy
      ? `已连接在线服务 · 推理模型 ${formatServerModelShort(info.model.modelId)} 已就绪`
      : '已连接后端服务，对话模型正在启动或等待就绪。'
    void fetchLepisPersonas().catch(() => {})
    if (isServerAuthenticated.value) {
      await fetchMyProfile().catch(() => {})
      hydrateProfileForm()
    }
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '暂时无法连接服务，请确认地址正确且服务已启动。'
  }
}

async function handleSwitchOrchestrator(input: { enabled?: boolean; topology?: string }) {
  clearNotices()
  orchBusy.value = true
  try {
    const updated = await updateServerOrchestrator(input)
    statusNotice.value = updated.enabled
      ? `圆桌发言调度已切换为「${formatTopologyLabel(updated.topology)}」。`
      : '已切换为标准顺序发言模式。'
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '切换调度模式失败，请稍后重试。'
  } finally {
    orchBusy.value = false
  }
}

function handleSwitchMode(mode: AppRunMode) {
  clearNotices()
  setAppRunMode(mode)
  if (mode === 'server') {
    const modelLabel = formatServerModelShort(serverModeState.serverInfo?.model.modelId)
    statusNotice.value = `已切换至在线服务模式：将由实时推理服务（${modelLabel === '在线' ? '在线模型' : modelLabel}）生成圆桌对话并同步云端档案。`
    void refreshServerStatus()
  } else {
    statusNotice.value = '已切换至本地演示模式：离线即可体验完整流程，记录保存在当前浏览器中。'
  }
}

async function handleAuthSubmit() {
  clearNotices()
  if (!authUsername.value.trim() || !authPassword.value) {
    errorNotice.value = '请输入用户名和密码。'
    return
  }
  if (!isServerMode.value) {
    setAppRunMode('server')
  }
  if (urlInput.value.trim() !== serverModeState.apiBaseUrl) {
    if (!setServerApiBaseUrl(urlInput.value)) {
      errorNotice.value = '请先在「运行与连接」中填写有效的服务地址。'
      return
    }
  }
  authBusy.value = true
  try {
    if (authMode.value === 'register') {
      await registerServerUser(authUsername.value, authPassword.value, authDisplayName.value)
      statusNotice.value = '注册并登录成功，正在同步个人画像与圆桌记录…'
    } else {
      await loginServerUser(authUsername.value, authPassword.value)
      statusNotice.value = '登录成功，正在同步个人画像与圆桌记录…'
    }
    authPassword.value = ''
    await fetchServerInfo().catch(() => {})
    await fetchMyProfile().catch(() => {})
    void fetchLepisPersonas().catch(() => {})
    hydrateProfileForm()
    syncedCount.value = await syncProjectsWithServer().catch(() => 0)
    statusNotice.value = `欢迎回来，${serverModeState.user?.displayName || serverModeState.user?.username}！已同步 ${syncedCount.value ?? 0} 条云端记录。`
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '登录失败，请检查用户名与密码后重试。'
  } finally {
    authBusy.value = false
  }
}

async function handleManualSync() {
  clearNotices()
  if (!isServerAuthenticated.value) return
  syncBusy.value = true
  try {
    await fetchMyProfile()
    hydrateProfileForm()
    syncedCount.value = await syncProjectsWithServer()
    statusNotice.value = `同步完成：已更新 ${syncedCount.value} 条圆桌记录与最新个人画像。`
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '同步失败，请稍后重试。'
  } finally {
    syncBusy.value = false
  }
}

async function handleLogout() {
  clearNotices()
  await logoutServerUser()
  clearSyncedServerProjects()
  syncedCount.value = null
  selectedPersonaCard.value = null
  statusNotice.value = '已安全退出当前账号，并清理当前视图中的云端会话，可随时切换其他账号登录。'
}

function toggleTargetPath(path: string) {
  if (formTargetPaths.value.includes(path)) {
    formTargetPaths.value = formTargetPaths.value.filter((p) => p !== path)
  } else {
    formTargetPaths.value = [...formTargetPaths.value, path]
  }
}

function parseOptionalNumber(raw: string): number | null {
  const t = raw.trim()
  if (!t) return null
  const n = Number(t)
  return Number.isFinite(n) ? n : null
}

async function handleSaveProfile() {
  clearNotices()
  if (!isServerAuthenticated.value) {
    errorNotice.value = '请先登录账号再保存个人学业画像。'
    return
  }
  profileBusy.value = true
  try {
    const profile: ServerStudentProfile = {
      school_tier: formSchoolTier.value || null,
      major: formMajor.value.trim() || null,
      grade: formGrade.value || null,
      gpa: parseOptionalNumber(formGpa.value),
      avg_score: parseOptionalNumber(formAvgScore.value),
      rank_pct: parseOptionalNumber(formRankPct.value),
      weekly_hours: parseOptionalNumber(formWeeklyHours.value),
      target_region: formTargetRegion.value.trim() || null,
      experience: formExperience.value.trim() || null,
      target_paths: [...formTargetPaths.value],
    }
    await updateMyProfile({
      profile,
      goal: formGoal.value.trim() || undefined,
    })
    hydrateProfileForm()
    statusNotice.value = '个人画像已保存至云端，并已刷新相似群体参考匹配。'
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '保存画像失败，请检查填写范围。'
  } finally {
    profileBusy.value = false
  }
}

function selectPersonaCard(card: LepisPersonaCard) {
  if (selectedPersonaCard.value?.persona_id === card.persona_id) {
    selectedPersonaCard.value = null
  } else {
    selectedPersonaCard.value = card
  }
}

function selectPersonaById(personaId: string) {
  const catalog = serverModeState.lepisCatalog
  if (!catalog) return
  const found =
    catalog.students.find((s) => s.persona_id === personaId) ??
    catalog.teachers.find((t) => t.persona_id === personaId)
  if (found) {
    showPersonaLibrary.value = true
    selectedPersonaCard.value = found
  }
}

function applyStudentPersonaToSetup(card: LepisPersonaCard) {
  try {
    const draft = {
      personaId: card.persona_id,
      syntheticName: card.synthetic_name,
      clusterName: card.cluster_name ?? '',
      highlights: card.highlights ?? [],
      speakingStyle: card.speaking_style ?? '',
      appliedAt: Date.now(),
    }
    window.localStorage.setItem(PENDING_LEPIS_PERSONA_KEY, JSON.stringify(draft))
  } catch {
    // Ignore storage quota errors.
  }

  if (isServerAuthenticated.value && !formExperience.value.trim() && card.highlights?.length) {
    formExperience.value = card.highlights.join('；')
  }

  closeServerModeDrawer()
  void router.push({
    name: 'setup',
    query: {
      lepisPersona: card.persona_id,
      lepisName: card.synthetic_name,
    },
  })
}

watch(
  () => serverModeState.drawerOpen,
  (open) => {
    if (!open) return
    clearNotices()
    urlInput.value = serverModeState.apiBaseUrl
    if (isServerMode.value) {
      void refreshServerStatus()
    }
  },
)

watch(activeTab, (tab) => {
  if (tab === 'profile' && isServerMode.value) {
    void ensurePersonaCatalogLoaded()
  }
})
</script>

<template>
  <Teleport to="body">
    <Transition name="server-drawer-fade">
      <div
        v-if="serverModeState.drawerOpen"
        class="server-drawer-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label="运行模式与个人档案"
        @click.self="closeServerModeDrawer"
      >
        <section class="server-drawer-panel liquid-glass-modal">
          <header class="server-drawer-head">
            <div class="server-drawer-title-wrap">
              <span class="drawer-head-icon" :class="{ 'is-server': isServerMode }">
                <AppIcon :icon="isServerMode ? Server : Cloud" />
              </span>
              <div>
                <h2 class="server-drawer-title">{{ isThinClientMode ? '在线服务与个人档案' : '运行模式与服务' }}</h2>
                <p class="server-drawer-subtitle">
                  {{
                    isThinClientMode
                      ? '云端协作模式 · 实时多导师推演与档案同步'
                      : isServerMode
                        ? `在线服务模式 · ${serverModeState.serverInfo?.model.modelId ? formatServerModelShort(serverModeState.serverInfo.model.modelId) : '待检测'} + 云端档案`
                        : '本地演示模式 · 离线可用，记录保存在当前浏览器'
                  }}
                </p>
              </div>
            </div>
            <div style="display: flex; align-items: center; gap: 6px; flex-shrink: 0;">
              <button
                type="button"
                class="icon-btn"
                :aria-label="isDarkTheme ? '切换到浅色外观' : '切换到深色外观'"
                :title="isDarkTheme ? '切换到浅色外观' : '切换到深色外观'"
                @click="toggleTheme"
              >
                <AppIcon :icon="isDarkTheme ? Sun : Moon" />
              </button>
              <button
                type="button"
                class="icon-btn"
                aria-label="关闭设置抽屉"
                @click="closeServerModeDrawer"
              >
                <AppIcon :icon="X" />
              </button>
            </div>
          </header>

          <nav class="server-drawer-tabs" role="tablist" aria-label="设置分区">
            <button
              type="button"
              role="tab"
              class="server-tab-btn"
              :class="{ 'is-active': activeTab === 'connection' }"
              :aria-selected="activeTab === 'connection'"
              @click="activeTab = 'connection'"
            >
              <AppIcon :icon="Server" />
              <span>运行与连接</span>
            </button>
            <button
              type="button"
              role="tab"
              class="server-tab-btn"
              :class="{ 'is-active': activeTab === 'account' }"
              :aria-selected="activeTab === 'account'"
              @click="activeTab = 'account'"
            >
              <AppIcon :icon="User" />
              <span>{{ isServerAuthenticated ? `@${serverModeState.user?.username}` : '账号同步' }}</span>
            </button>
            <button
              type="button"
              role="tab"
              class="server-tab-btn"
              :class="{ 'is-active': activeTab === 'profile' }"
              :aria-selected="activeTab === 'profile'"
              @click="activeTab = 'profile'"
            >
              <AppIcon :icon="ShieldCheck" />
              <span>个人画像</span>
            </button>
          </nav>

          <p v-if="errorNotice" class="server-alert is-error" role="alert">{{ errorNotice }}</p>
          <p v-else-if="statusNotice" class="server-alert is-ok" role="status">{{ statusNotice }}</p>

          <div class="server-drawer-body">
            <!-- TAB 1: Mode & Service Status -->
            <template v-if="activeTab === 'connection'">
              <div v-if="!isThinClientMode" class="server-block">
                <label class="server-label">选择运行方式</label>
                <div class="mode-segmented" role="radiogroup" aria-label="选择运行方式">
                  <button
                    type="button"
                    role="radio"
                    class="mode-seg-btn"
                    :class="{ 'is-active': !isServerMode }"
                    :aria-checked="!isServerMode"
                    @click="handleSwitchMode('local')"
                  >
                    <strong>本地演示模式</strong>
                    <span>无需联网，立即可体验完整圆桌</span>
                  </button>
                  <button
                    type="button"
                    role="radio"
                    class="mode-seg-btn"
                    :class="{ 'is-active': isServerMode }"
                    :aria-checked="isServerMode"
                    @click="handleSwitchMode('server')"
                  >
                    <strong>连接在线服务</strong>
                    <span>实时多导师推演与云端画像同步</span>
                  </button>
                </div>
              </div>

              <div class="server-block">
                <label class="server-label" for="server-base-url-input">后端服务地址</label>
                <div class="server-url-row">
                  <input
                    id="server-base-url-input"
                    v-model="urlInput"
                    type="url"
                    class="server-input"
                    placeholder="http://127.0.0.1:8000/api/v1"
                  />
                  <button
                    type="button"
                    class="server-btn-primary"
                    :disabled="serverModeState.loadingInfo"
                    @click="refreshServerStatus"
                  >
                    <AppIcon :icon="Refresh" />
                    <span>{{ serverModeState.loadingInfo ? '检测中…' : '检测连接' }}</span>
                  </button>
                </div>
                <p class="server-hint">支持本机或局域网服务地址（默认自动补全 /api/v1 路径）。</p>
              </div>

              <div v-if="serverModeState.serverInfo" class="server-telemetry-grid">
                <article class="telemetry-card">
                  <div class="telemetry-head">
                    <AppIcon :icon="Cpu" />
                    <span>对话推理服务</span>
                    <span
                      class="status-badge"
                      :class="serverModeState.serverInfo.model.healthy ? 'is-green' : 'is-amber'"
                    >
                      {{ serverModeState.serverInfo.model.healthy ? '在线就绪' : '待启动' }}
                    </span>
                  </div>
                  <p class="telemetry-main">{{ serverModeState.serverInfo.model.modelId }}</p>
                  <p class="telemetry-meta">{{ serverModeState.serverInfo.model.baseUrl }}</p>
                  <span v-if="serverModeState.serverInfo.model.deepseekDisabled" class="mini-chip">
                    私有本地推理 · 隐私数据不出内网
                  </span>
                </article>

                <article class="telemetry-card">
                  <div class="telemetry-head">
                    <AppIcon :icon="Database" />
                    <span>云端档案存储</span>
                    <span
                      class="status-badge"
                      :class="serverModeState.serverInfo.storage.healthy ? 'is-green' : 'is-amber'"
                    >
                      {{ serverModeState.serverInfo.storage.healthy ? '运行正常' : '异常' }}
                    </span>
                  </div>
                  <p class="telemetry-main">个人画像、多轮记录与结案报告自动隔离保存</p>
                  <span v-if="serverConcurrency" class="mini-chip">
                    同时支持 {{ serverConcurrency.sessionWorkers }} 场并发（进行中 {{ serverConcurrency.activeSessions }} / 排队 {{ serverConcurrency.queuedSessions }}）
                  </span>
                </article>

                <article class="telemetry-card">
                  <div class="telemetry-head">
                    <AppIcon :icon="Layers" />
                    <span>圆桌发言调度模式</span>
                    <button
                      type="button"
                      class="status-badge status-toggle-btn"
                      :class="serverModeState.serverInfo.orchestrator.enabled ? 'is-blue' : 'is-muted'"
                      :disabled="orchBusy || !serverModeState.serverInfo.orchestrator.available"
                      @click="handleSwitchOrchestrator({ enabled: !serverModeState.serverInfo.orchestrator.enabled })"
                    >
                      {{ serverModeState.serverInfo.orchestrator.enabled ? '智能调度已开启 · 点此关闭' : '标准顺序 · 点此启用智能调度' }}
                    </button>
                  </div>
                  <p class="telemetry-main">
                    当前策略：{{ formatTopologyLabel(serverModeState.serverInfo.orchestrator.topology) }}
                  </p>
                  <div v-if="serverModeState.serverInfo.orchestrator.plugins.length" class="chip-row">
                    <button
                      v-for="plug in serverModeState.serverInfo.orchestrator.plugins"
                      :key="plug"
                      type="button"
                      class="path-toggle-chip"
                      :class="{
                        'is-selected':
                          serverModeState.serverInfo.orchestrator.enabled &&
                          serverModeState.serverInfo.orchestrator.topology === plug,
                      }"
                      :disabled="orchBusy"
                      @click="handleSwitchOrchestrator({ enabled: true, topology: plug })"
                    >
                      {{ formatTopologyLabel(plug) }}
                    </button>
                  </div>
                </article>
              </div>
              <p v-else class="server-hint">
                点击「检测连接」即可查看当前对话模型、档案存储与圆桌发言调度的实时状态。
              </p>
            </template>

            <!-- TAB 2: Multi-User Account & Cloud Sync -->
            <template v-else-if="activeTab === 'account'">
              <div v-if="isServerAuthenticated && serverModeState.user" class="server-block account-card">
                <div class="account-head">
                  <div class="account-avatar">{{ serverModeState.user.displayName.slice(0, 1).toUpperCase() }}</div>
                  <div>
                    <p class="account-name">{{ serverModeState.user.displayName }}</p>
                    <p class="account-sub">@{{ serverModeState.user.username }} · 独立云端空间已开启</p>
                  </div>
                </div>
                <p class="server-hint">
                  你的个人学业画像和在线圆桌记录会自动同步至账号空间，切换设备或刷新页面也不会丢失。
                </p>
                <div class="account-actions">
                  <button
                    type="button"
                    class="server-btn-primary"
                    :disabled="syncBusy"
                    @click="handleManualSync"
                  >
                    <AppIcon :icon="Refresh" />
                    <span>{{ syncBusy ? '同步中…' : '立即同步云端数据' }}</span>
                  </button>
                  <button type="button" class="server-btn-ghost" @click="handleLogout">
                    <AppIcon :icon="Logout" />
                    <span>退出登录</span>
                  </button>
                </div>
              </div>

              <form v-else class="server-block auth-form" @submit.prevent="handleAuthSubmit">
                <div class="auth-switch">
                  <button
                    type="button"
                    class="auth-switch-btn"
                    :class="{ 'is-active': authMode === 'login' }"
                    @click="authMode = 'login'"
                  >
                    登录账号
                  </button>
                  <button
                    type="button"
                    class="auth-switch-btn"
                    :class="{ 'is-active': authMode === 'register' }"
                    @click="authMode = 'register'"
                  >
                    注册新账号
                  </button>
                </div>

                <label class="server-field">
                  <span>用户名</span>
                  <input
                    v-model="authUsername"
                    type="text"
                    class="server-input"
                    autocomplete="username"
                    placeholder="例如 student_lin"
                    required
                  />
                </label>

                <label v-if="authMode === 'register'" class="server-field">
                  <span>显示昵称（选填）</span>
                  <input
                    v-model="authDisplayName"
                    type="text"
                    class="server-input"
                    placeholder="例如 林同学"
                  />
                </label>

                <label class="server-field">
                  <span>密码</span>
                  <input
                    v-model="authPassword"
                    type="password"
                    class="server-input"
                    :autocomplete="authMode === 'register' ? 'new-password' : 'current-password'"
                    placeholder="至少 4 位字符"
                    required
                  />
                </label>

                <button type="submit" class="server-btn-primary full-width" :disabled="authBusy">
                  <AppIcon :icon="Login" />
                  <span>{{ authBusy ? '提交中…' : authMode === 'register' ? '注册并登录' : '登录云端空间' }}</span>
                </button>
              </form>
            </template>

            <!-- TAB 3: Personal Student Profile & Interactive Reference Persona Library -->
            <template v-else>
              <div v-if="!isServerAuthenticated" class="server-block account-card">
                <p class="server-hint">
                  登录后可维护你的个人学业画像（院校、专业、绩点、升学方向与每周时间），系统将自动计算与参考学生群体的相似度，为你精准匹配圆桌导师。
                </p>
                <div class="account-actions">
                  <button type="button" class="server-btn-primary" @click="activeTab = 'account'">
                    前往登录 / 注册
                  </button>
                  <button
                    v-if="!isServerMode"
                    type="button"
                    class="server-btn-ghost"
                    @click="handleSwitchMode('server')"
                  >
                    切换至在线服务
                  </button>
                </div>
              </div>

              <template v-else>
                <div v-if="serverModeState.profileData" class="twin-banner">
                  <div class="twin-stat">
                    <strong>{{ coveragePercent }}%</strong>
                    <span>画像完整度</span>
                  </div>
                  <div class="twin-stat">
                    <strong>{{ serverModeState.profileData.twin.turn_count }}</strong>
                    <span>累计讨论轮</span>
                  </div>
                  <div class="twin-stat">
                    <strong>{{ serverModeState.profileData.twin.streak }} 天</strong>
                    <span>连续记录</span>
                  </div>
                  <div class="twin-stat">
                    <strong>隐私保护</strong>
                    <span>画像独立隔离</span>
                  </div>
                </div>

                <form class="server-block profile-form" @submit.prevent="handleSaveProfile">
                  <div class="profile-grid-2">
                    <label class="server-field">
                      <span>院校层次</span>
                      <select v-model="formSchoolTier" class="server-input">
                        <option v-for="t in SCHOOL_TIER_OPTIONS" :key="t" :value="t">
                          {{ t || '未填写' }}
                        </option>
                      </select>
                    </label>
                    <label class="server-field">
                      <span>年级</span>
                      <select v-model="formGrade" class="server-input">
                        <option v-for="g in GRADE_LABELS" :key="g" :value="g">
                          {{ g || '未填写' }}
                        </option>
                      </select>
                    </label>
                  </div>

                  <div class="profile-grid-2">
                    <label class="server-field">
                      <span>专业</span>
                      <input v-model="formMajor" type="text" class="server-input" placeholder="如 软件工程 / 计算机" />
                    </label>
                    <label class="server-field">
                      <span>每周可用小时</span>
                      <input v-model="formWeeklyHours" type="number" min="1" max="40" class="server-input" />
                    </label>
                  </div>

                  <div class="profile-grid-3">
                    <label class="server-field">
                      <span>绩点 GPA</span>
                      <input v-model="formGpa" type="number" step="0.01" min="0" max="5" class="server-input" placeholder="3.5" />
                    </label>
                    <label class="server-field">
                      <span>平均分</span>
                      <input v-model="formAvgScore" type="number" step="0.5" min="0" max="100" class="server-input" placeholder="85" />
                    </label>
                    <label class="server-field">
                      <span>年级排名 %</span>
                      <input v-model="formRankPct" type="number" step="1" min="1" max="100" class="server-input" placeholder="15" />
                    </label>
                  </div>

                  <div class="server-field">
                    <span>意向发展路径</span>
                    <div class="chip-row">
                      <button
                        v-for="path in PATH_OPTIONS"
                        :key="path"
                        type="button"
                        class="path-toggle-chip"
                        :class="{ 'is-selected': formTargetPaths.includes(path) }"
                        @click="toggleTargetPath(path)"
                      >
                        {{ path }}
                      </button>
                    </div>
                  </div>

                  <label class="server-field">
                    <span>核心讨论目标</span>
                    <input
                      v-model="formGoal"
                      type="text"
                      class="server-input"
                      placeholder="例如：权衡保研夏令营与暑期工程实习时间安排"
                    />
                  </label>

                  <label class="server-field">
                    <span>个人经历与约束补充</span>
                    <textarea
                      v-model="formExperience"
                      rows="2"
                      class="server-input"
                      placeholder="课程项目、科研经历、意向地区或时间限制…"
                    />
                  </label>

                  <button type="submit" class="server-btn-primary full-width" :disabled="profileBusy">
                    <AppIcon :icon="Check" />
                    <span>{{ profileBusy ? '保存中…' : '保存我的个人画像' }}</span>
                  </button>
                </form>

                <!-- Matched Reference Archetypes -->
                <div v-if="serverModeState.profileData?.lepis_matches.length" class="server-block">
                  <div class="block-head">
                    <span class="server-label">相似学生群体参考匹配</span>
                    <span class="mini-chip">只读参考 · 隐私隔离</span>
                  </div>
                  <ul class="match-list">
                    <li
                      v-for="m in serverModeState.profileData.lepis_matches.slice(0, 4)"
                      :key="m.persona_id"
                    >
                      <button
                        type="button"
                        class="match-item match-item-btn"
                        @click="selectPersonaById(m.persona_id)"
                      >
                        <div class="match-top">
                          <strong>{{ m.synthetic_name }}</strong>
                          <span class="match-score">匹配 {{ Math.round(m.match_percentage) }}%</span>
                        </div>
                        <p class="match-cluster">{{ m.cluster_name }}</p>
                        <p v-if="m.reasons.length" class="match-reasons">{{ m.reasons.join(' · ') }}</p>
                      </button>
                    </li>
                  </ul>
                </div>
              </template>

              <!-- Interactive Reference Persona Library (Fixed clickable chips + preview detail card!) -->
              <div v-if="serverModeState.lepisCatalog" class="server-block">
                <button
                  type="button"
                  class="server-btn-ghost full-width"
                  @click="showPersonaLibrary = !showPersonaLibrary"
                >
                  <AppIcon :icon="Sparkles" />
                  <span>
                    {{
                      showPersonaLibrary
                        ? '收起参考画像库'
                        : `浏览参考画像库（${serverModeState.lepisCatalog.students.length} 位学生 / ${serverModeState.lepisCatalog.teachers.length} 位导师）`
                    }}
                  </span>
                </button>

                <div v-if="showPersonaLibrary" class="lepis-preview">
                  <p class="telemetry-meta">点击下方任意学生或导师画像标签，查看详细定位、视角风格与边界说明。</p>

                  <div v-if="serverModeState.lepisCatalog.students.length" class="lepis-group">
                    <span class="lepis-group-label">典型学生画像（点击查看或套用开场）</span>
                    <div class="chip-row">
                      <button
                        v-for="s in serverModeState.lepisCatalog.students"
                        :key="s.persona_id"
                        type="button"
                        class="lepis-chip-btn"
                        :class="{ 'is-selected': selectedPersonaCard?.persona_id === s.persona_id }"
                        :aria-pressed="selectedPersonaCard?.persona_id === s.persona_id"
                        @click="selectPersonaCard(s)"
                      >
                        {{ s.synthetic_name }}
                      </button>
                    </div>
                  </div>

                  <div v-if="serverModeState.lepisCatalog.teachers.length" class="lepis-group">
                    <span class="lepis-group-label">圆桌导师画像（点击查看专业视角）</span>
                    <div class="chip-row">
                      <button
                        v-for="t in serverModeState.lepisCatalog.teachers"
                        :key="t.persona_id"
                        type="button"
                        class="lepis-chip-btn is-teacher"
                        :class="{ 'is-selected': selectedPersonaCard?.persona_id === t.persona_id }"
                        :aria-pressed="selectedPersonaCard?.persona_id === t.persona_id"
                        @click="selectPersonaCard(t)"
                      >
                        {{ t.synthetic_name }}
                      </button>
                    </div>
                  </div>

                  <!-- Interactive Persona Detail Preview Card -->
                  <Transition name="server-drawer-fade">
                    <article
                      v-if="selectedPersonaCard"
                      :key="selectedPersonaCard.persona_id"
                      class="lepis-detail-card"
                      aria-live="polite"
                    >
                      <div class="lepis-detail-head">
                        <div>
                          <div class="lepis-detail-title-row">
                            <strong>{{ selectedPersonaCard.synthetic_name }}</strong>
                            <span
                              class="lepis-role-tag"
                              :class="{ 'is-teacher': selectedPersonaCard.role !== 'student' }"
                            >
                              {{ selectedPersonaCard.role === 'student' ? '参考学生画像' : '圆桌导师画像' }}
                            </span>
                          </div>
                          <p v-if="selectedPersonaCard.cluster_name" class="lepis-detail-cluster">
                            {{ selectedPersonaCard.cluster_name }}
                          </p>
                          <p v-else-if="selectedTeacherDetail?.expertise" class="lepis-detail-cluster">
                            专长方向：{{ selectedTeacherDetail.expertise }}
                          </p>
                        </div>
                        <button
                          type="button"
                          class="icon-btn lepis-detail-close"
                          aria-label="收起画像详情"
                          @click="selectedPersonaCard = null"
                        >
                          <AppIcon :icon="X" />
                        </button>
                      </div>

                      <div
                        v-if="selectedPersonaCard.highlights?.length || selectedTeacherDetail?.angle"
                        class="lepis-detail-section"
                      >
                        <span class="lepis-detail-label">核心特征与视角</span>
                        <ul v-if="selectedPersonaCard.highlights?.length" class="lepis-detail-list">
                          <li v-for="(hl, idx) in selectedPersonaCard.highlights" :key="idx">{{ hl }}</li>
                        </ul>
                        <p v-if="selectedTeacherDetail?.angle" class="lepis-detail-text">
                          {{ selectedTeacherDetail.angle }}
                        </p>
                      </div>

                      <div
                        v-if="selectedPersonaCard.speaking_style || selectedTeacherDetail?.style"
                        class="lepis-detail-section"
                      >
                        <span class="lepis-detail-label">表达与交流风格</span>
                        <p class="lepis-detail-text">
                          {{ selectedPersonaCard.speaking_style || selectedTeacherDetail?.style }}
                        </p>
                      </div>

                      <div
                        v-if="selectedPersonaCard.knowledge_boundary?.length || selectedTeacherDetail?.boundary"
                        class="lepis-detail-section"
                      >
                        <span class="lepis-detail-label">专业边界说明</span>
                        <p class="lepis-detail-text">
                          {{
                            selectedPersonaCard.knowledge_boundary?.length
                              ? selectedPersonaCard.knowledge_boundary.join('；')
                              : selectedTeacherDetail?.boundary
                          }}
                        </p>
                      </div>

                      <div
                        v-if="selectedPersonaCard.negative_triggers?.length || selectedTeacherDetail?.avoid"
                        class="lepis-detail-section"
                      >
                        <span class="lepis-detail-label">避坑与注意项</span>
                        <div v-if="selectedPersonaCard.negative_triggers?.length" class="chip-row">
                          <span
                            v-for="(nt, idx) in selectedPersonaCard.negative_triggers"
                            :key="idx"
                            class="lepis-trigger-tag"
                          >
                            {{ nt }}
                          </span>
                        </div>
                        <p v-if="selectedTeacherDetail?.avoid" class="lepis-detail-text">
                          {{ selectedTeacherDetail.avoid }}
                        </p>
                      </div>

                      <div v-if="selectedPersonaCard.role === 'student'" class="lepis-detail-actions">
                        <button
                          type="button"
                          class="server-btn-primary full-width"
                          @click="applyStudentPersonaToSetup(selectedPersonaCard)"
                        >
                          <span>套用此画像去开场</span>
                          <AppIcon :icon="ArrowRight" />
                        </button>
                      </div>
                    </article>
                  </Transition>
                </div>
              </div>

              <div v-else-if="isServerMode" class="server-block">
                <button
                  type="button"
                  class="server-btn-ghost full-width"
                  :disabled="loadingCatalog"
                  @click="ensurePersonaCatalogLoaded"
                >
                  <AppIcon :icon="Refresh" />
                  <span>{{ loadingCatalog ? '正在读取参考画像库…' : '加载参考画像库' }}</span>
                </button>
              </div>
            </template>
          </div>
        </section>
      </div>
    </Transition>
  </Teleport>
</template>

<style scoped>
.server-drawer-backdrop {
  position: fixed;
  inset: 0;
  z-index: 90;
  background: var(--modal-backdrop);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  display: flex;
  align-items: flex-end;
  justify-content: center;
  padding: 12px;
}

@media (min-width: 640px) {
  .server-drawer-backdrop {
    align-items: center;
  }
}

.server-drawer-panel {
  width: min(100%, 540px);
  max-height: 86vh;
  border-radius: 26px;
  background: var(--modal-bg);
  border: 1px solid var(--glass-border);
  box-shadow: var(--glass-shadow-lg);
  color: var(--text);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.server-drawer-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 18px 12px;
  border-bottom: 1px solid var(--line);
}

.server-drawer-title-wrap {
  display: flex;
  align-items: center;
  gap: 11px;
  min-width: 0;
}

.drawer-head-icon {
  width: 38px;
  height: 38px;
  border-radius: 12px;
  background: var(--surface);
  color: var(--text-secondary);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.drawer-head-icon.is-server {
  background: var(--accent-soft);
  color: var(--accent);
}

.server-drawer-title {
  margin: 0;
  font-size: 16.5px;
  font-weight: 700;
  line-height: 1.3;
  color: var(--text);
}

.server-drawer-subtitle {
  margin: 2px 0 0;
  font-size: 12px;
  color: var(--text-secondary);
}

.server-drawer-tabs {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 6px;
  padding: 10px 16px;
  background: var(--surface);
  border-bottom: 1px solid var(--line);
}

.server-tab-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  white-space: nowrap;
  border: 1px solid transparent;
  border-radius: 12px;
  padding: 7px 8px;
  font-size: 13px;
  font-weight: 600;
  background: transparent;
  color: var(--text-secondary);
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
}

.server-tab-btn.is-active {
  background: var(--bg-elevated);
  color: var(--accent);
  border-color: var(--accent-border);
  box-shadow: 0 2px 8px rgba(0, 113, 227, 0.10);
}

.server-alert {
  margin: 10px 16px 0;
  padding: 9px 12px;
  border-radius: 12px;
  font-size: 13px;
  line-height: 1.48;
}

.server-alert.is-error {
  background: var(--error-soft);
  color: var(--error);
}

.server-alert.is-ok {
  background: var(--accent-soft);
  color: var(--accent);
}

.server-drawer-body {
  padding: 14px 16px 20px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.server-block {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.block-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.server-label {
  font-size: 13px;
  font-weight: 600;
  color: var(--text);
}

.mode-segmented {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.mode-seg-btn {
  text-align: left;
  padding: 11px 13px;
  border-radius: 14px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--text);
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 3px;
  transition: border-color 0.16s ease, background 0.16s ease;
}

.mode-seg-btn strong {
  font-size: 13.5px;
  font-weight: 600;
}

.mode-seg-btn span {
  font-size: 11.5px;
  color: var(--text-secondary);
}

.mode-seg-btn.is-active {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
}

.server-url-row {
  display: flex;
  gap: 8px;
}

.server-input {
  width: 100%;
  padding: 9px 12px;
  border-radius: 12px;
  border: 1px solid var(--input-border);
  background: var(--input-bg);
  color: var(--text);
  font-size: 13px;
}

.server-input:focus {
  border-color: var(--accent);
}

.server-btn-primary,
.server-btn-ghost {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  width: auto;
  min-width: 120px;
  white-space: nowrap;
  border-radius: 12px;
  padding: 9px 16px;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  flex-shrink: 0;
  transition: background-color 160ms ease, border-color 160ms ease, opacity 160ms ease;
}

.server-btn-primary {
  border: none;
  background: var(--accent);
  color: #ffffff;
}

.server-btn-primary:hover:not(:disabled) {
  background: var(--accent-hover);
}

.server-btn-primary:disabled {
  opacity: 0.6;
  cursor: default;
}

.server-btn-ghost {
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--text);
}

.server-btn-ghost:hover:not(:disabled) {
  background: var(--surface-hover);
}

.full-width {
  width: 100%;
}

.server-telemetry-grid {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.telemetry-card {
  padding: 12px 14px;
  border-radius: 16px;
  border: 1px solid var(--line);
  background: var(--surface);
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.telemetry-head {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
}

.telemetry-main {
  margin: 0;
  font-size: 13.5px;
  font-weight: 600;
  color: var(--text);
  word-break: break-all;
}

.telemetry-meta {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  word-break: break-all;
}

.status-badge {
  margin-left: auto;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  white-space: nowrap;
  flex-shrink: 0;
  width: auto;
}

.status-badge.is-green {
  background: var(--success-soft);
  color: var(--success);
}

.status-badge.is-amber {
  background: var(--warning-soft);
  color: var(--warning);
}

.status-badge.is-blue {
  background: var(--accent-soft);
  color: var(--accent);
}

.status-badge.is-muted {
  background: var(--surface-hover);
  color: var(--text-secondary);
}

.status-toggle-btn {
  border: none;
  cursor: pointer;
}

.status-toggle-btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 2px;
}

.mini-chip {
  display: inline-block;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 500;
  background: var(--accent-soft);
  color: var(--accent);
  width: auto;
  align-self: flex-start;
}

.server-hint {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.52;
}

.account-card {
  padding: 14px;
  border-radius: 16px;
  background: var(--surface);
  border: 1px solid var(--line);
}

.account-head {
  display: flex;
  align-items: center;
  gap: 10px;
}

.account-avatar {
  width: 38px;
  height: 38px;
  border-radius: 50%;
  background: var(--accent);
  color: #ffffff;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: center;
}

.account-name {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  color: var(--text);
}

.account-sub {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
}

.account-actions {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}

.auth-switch {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px;
  padding: 4px;
  background: var(--surface);
  border-radius: 12px;
}

.auth-switch-btn {
  border: none;
  border-radius: 9px;
  padding: 7px;
  font-size: 13px;
  background: transparent;
  color: var(--text-secondary);
  cursor: pointer;
}

.auth-switch-btn.is-active {
  background: var(--bg-elevated);
  color: var(--accent);
  font-weight: 600;
}

.server-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12px;
  color: var(--text-secondary);
}

.twin-banner {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 6px;
}

.twin-stat {
  padding: 9px 6px;
  border-radius: 12px;
  background: var(--surface);
  border: 1px solid var(--line);
  text-align: center;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.twin-stat strong {
  font-size: 13px;
  color: var(--accent);
}

.twin-stat span {
  font-size: 10.5px;
  color: var(--text-secondary);
}

.profile-grid-2 {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.profile-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
}

.path-toggle-chip {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: auto;
  white-space: nowrap;
  flex-shrink: 0;
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 5px 11px;
  font-size: 12px;
  font-weight: 500;
  background: var(--bg-elevated);
  color: var(--text-secondary);
  cursor: pointer;
  transition: border-color 140ms ease, background-color 140ms ease, color 140ms ease;
}

.path-toggle-chip.is-selected {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent);
  font-weight: 600;
}

.match-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.match-item {
  width: 100%;
  padding: 10px 12px;
  border-radius: 14px;
  border: 1px solid var(--line);
  background: var(--surface);
  text-align: left;
}

.match-item-btn {
  cursor: pointer;
  transition: border-color 150ms ease, background-color 150ms ease;
}

.match-item-btn:hover {
  border-color: var(--accent-border);
  background: var(--surface-hover);
}

.match-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 13.5px;
  color: var(--text);
}

.match-score {
  font-weight: 700;
  color: var(--accent);
}

.match-cluster,
.match-reasons {
  margin: 3px 0 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.45;
}

.lepis-preview {
  display: flex;
  flex-direction: column;
  gap: 10px;
  padding: 12px;
  border-radius: 16px;
  background: var(--surface);
  border: 1px solid var(--line);
}

.lepis-group {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.lepis-group-label {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--text-secondary);
}

.lepis-chip-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: auto;
  min-width: 136px;
  white-space: nowrap;
  flex-shrink: 0;
  border: 1px solid var(--accent-border);
  border-radius: 999px;
  padding: 6px 14px;
  font-size: 12px;
  font-weight: 600;
  background: var(--accent-soft);
  color: var(--accent);
  cursor: pointer;
  transition: background-color 150ms ease, color 150ms ease, border-color 150ms ease, transform 140ms ease;
}

.lepis-chip-btn:hover {
  transform: translateY(-1px);
  border-color: var(--accent);
}

.lepis-chip-btn.is-selected {
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}

.lepis-chip-btn.is-teacher {
  background: rgba(124, 58, 237, 0.12);
  border-color: rgba(124, 58, 237, 0.28);
  color: #7c3aed;
}

:root[data-theme='dark'] .lepis-chip-btn.is-teacher {
  background: rgba(167, 139, 250, 0.16);
  border-color: rgba(167, 139, 250, 0.34);
  color: #c4b5fd;
}

.lepis-chip-btn.is-teacher.is-selected {
  background: #7c3aed;
  border-color: #7c3aed;
  color: #ffffff;
}

.lepis-detail-card {
  margin-top: 4px;
  padding: 13px 14px;
  border-radius: 16px;
  background: var(--bg-elevated);
  border: 1px solid var(--accent-border);
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.lepis-detail-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px;
}

.lepis-detail-title-row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  font-size: 14.5px;
  color: var(--text);
}

.lepis-role-tag {
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  background: var(--accent-soft);
  color: var(--accent);
  white-space: nowrap;
  flex-shrink: 0;
  min-width: 82px;
  text-align: center;
}

.lepis-role-tag.is-teacher {
  background: rgba(124, 58, 237, 0.14);
  color: #7c3aed;
}

:root[data-theme='dark'] .lepis-role-tag.is-teacher {
  background: rgba(167, 139, 250, 0.18);
  color: #c4b5fd;
}

.lepis-detail-cluster {
  margin: 3px 0 0;
  font-size: 12px;
  color: var(--text-secondary);
}

.lepis-detail-close {
  width: 28px;
  height: 28px;
  border-radius: 8px;
}

.lepis-detail-section {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.lepis-detail-label {
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
}

.lepis-detail-list {
  margin: 0;
  padding-left: 16px;
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--text);
}

.lepis-detail-text {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.52;
  color: var(--text);
}

.lepis-trigger-tag {
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  background: var(--warning-soft);
  color: var(--warning);
}

.lepis-detail-actions {
  padding-top: 4px;
}

.server-drawer-fade-enter-active,
.server-drawer-fade-leave-active {
  transition: opacity 0.18s ease;
}

.server-drawer-fade-enter-from,
.server-drawer-fade-leave-to {
  opacity: 0;
}
</style>
