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
  Sparkles,
  Sun,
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
        <section class="server-drawer-panel liquid-glass-sheet">
          <header class="server-drawer-head">
            <div class="server-drawer-title-wrap">
              <AppIcon :icon="isServerMode ? Server : Cloud" />
              <h2 class="server-drawer-title">{{ isThinClientMode ? '在线服务' : '运行与服务' }}</h2>
            </div>
            <div class="server-head-actions">
              <button
                type="button"
                class="icon-btn"
                :aria-label="isDarkTheme ? '浅色外观' : '深色外观'"
                @click="toggleTheme"
              >
                <AppIcon :icon="isDarkTheme ? Sun : Moon" />
              </button>
              <button
                type="button"
                class="icon-btn"
                aria-label="关闭"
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
              <span>连接</span>
            </button>
            <button
              type="button"
              role="tab"
              class="server-tab-btn"
              :class="{ 'is-active': activeTab === 'account' }"
              :aria-selected="activeTab === 'account'"
              @click="activeTab = 'account'"
            >
              <span>{{ isServerAuthenticated ? `@${serverModeState.user?.username}` : '账号' }}</span>
            </button>
            <button
              type="button"
              role="tab"
              class="server-tab-btn"
              :class="{ 'is-active': activeTab === 'profile' }"
              :aria-selected="activeTab === 'profile'"
              @click="activeTab = 'profile'"
            >
              <span>画像</span>
            </button>
          </nav>

          <p v-if="errorNotice" class="server-alert is-error" role="alert">{{ errorNotice }}</p>
          <p v-else-if="statusNotice" class="server-alert is-ok" role="status">{{ statusNotice }}</p>

          <div class="server-drawer-body">
            <!-- TAB 1: Mode & Service Status -->
            <template v-if="activeTab === 'connection'">
              <div v-if="!isThinClientMode" class="server-block">
                <div class="mode-segmented" role="radiogroup" aria-label="运行方式">
                  <button
                    type="button"
                    role="radio"
                    class="mode-seg-btn"
                    :class="{ 'is-active': !isServerMode }"
                    :aria-checked="!isServerMode"
                    @click="handleSwitchMode('local')"
                  >
                    本地演示
                  </button>
                  <button
                    type="button"
                    role="radio"
                    class="mode-seg-btn"
                    :class="{ 'is-active': isServerMode }"
                    :aria-checked="isServerMode"
                    @click="handleSwitchMode('server')"
                  >
                    在线服务
                  </button>
                </div>
              </div>

              <div class="server-block">
                <label class="server-label" for="server-base-url-input">服务地址</label>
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
                    <span>{{ serverModeState.loadingInfo ? '检测中' : '检测' }}</span>
                  </button>
                </div>
              </div>

              <div v-if="serverModeState.serverInfo" class="server-telemetry-grid">
                <div class="telemetry-row">
                  <div class="telemetry-head">
                    <AppIcon :icon="Cpu" />
                    <span>推理模型</span>
                    <span
                      class="status-text-tag"
                      :class="serverModeState.serverInfo.model.healthy ? 'is-green' : 'is-amber'"
                    >
                      {{ serverModeState.serverInfo.model.healthy ? '就绪' : '待启动' }}
                    </span>
                  </div>
                  <p class="telemetry-main">{{ formatServerModelShort(serverModeState.serverInfo.model.modelId) }}</p>
                </div>

                <div class="telemetry-row">
                  <div class="telemetry-head">
                    <AppIcon :icon="Database" />
                    <span>档案存储</span>
                    <span
                      class="status-text-tag"
                      :class="serverModeState.serverInfo.storage.healthy ? 'is-green' : 'is-amber'"
                    >
                      {{ serverModeState.serverInfo.storage.healthy ? '正常' : '异常' }}
                    </span>
                  </div>
                  <p v-if="serverConcurrency" class="telemetry-meta">
                    并发 {{ serverConcurrency.sessionWorkers }} · 进行中 {{ serverConcurrency.activeSessions }} · 排队 {{ serverConcurrency.queuedSessions }}
                  </p>
                </div>

                <div class="telemetry-row">
                  <div class="telemetry-head">
                    <AppIcon :icon="Layers" />
                    <span>调度策略</span>
                    <button
                      type="button"
                      class="status-text-tag status-toggle-btn"
                      :class="serverModeState.serverInfo.orchestrator.enabled ? 'is-blue' : 'is-muted'"
                      :disabled="orchBusy || !serverModeState.serverInfo.orchestrator.available"
                      @click="handleSwitchOrchestrator({ enabled: !serverModeState.serverInfo.orchestrator.enabled })"
                    >
                      {{ serverModeState.serverInfo.orchestrator.enabled ? '已开启' : '已关闭' }}
                    </button>
                  </div>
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
                </div>
              </div>
            </template>

            <!-- TAB 2: Multi-User Account & Cloud Sync -->
            <template v-else-if="activeTab === 'account'">
              <div v-if="isServerAuthenticated && serverModeState.user" class="server-block">
                <div class="account-head">
                  <div class="account-avatar">{{ serverModeState.user.displayName.slice(0, 1).toUpperCase() }}</div>
                  <div>
                    <p class="account-name">{{ serverModeState.user.displayName }}</p>
                    <p class="account-sub">@{{ serverModeState.user.username }}</p>
                  </div>
                </div>
                <div class="account-actions">
                  <button
                    type="button"
                    class="server-btn-primary"
                    :disabled="syncBusy"
                    @click="handleManualSync"
                  >
                    <AppIcon :icon="Refresh" />
                    <span>{{ syncBusy ? '同步中' : '同步数据' }}</span>
                  </button>
                  <button type="button" class="server-btn-ghost" @click="handleLogout">
                    <AppIcon :icon="Logout" />
                    <span>退出</span>
                  </button>
                </div>
              </div>

              <form v-else class="server-block auth-form" @submit.prevent="handleAuthSubmit">
                <div class="mode-segmented">
                  <button
                    type="button"
                    class="mode-seg-btn"
                    :class="{ 'is-active': authMode === 'login' }"
                    @click="authMode = 'login'"
                  >
                    登录
                  </button>
                  <button
                    type="button"
                    class="mode-seg-btn"
                    :class="{ 'is-active': authMode === 'register' }"
                    @click="authMode = 'register'"
                  >
                    注册
                  </button>
                </div>

                <label class="server-field">
                  <span>用户名</span>
                  <input
                    v-model="authUsername"
                    type="text"
                    class="server-input"
                    autocomplete="username"
                    placeholder="用户名"
                    required
                  />
                </label>

                <label v-if="authMode === 'register'" class="server-field">
                  <span>昵称</span>
                  <input
                    v-model="authDisplayName"
                    type="text"
                    class="server-input"
                    placeholder="选填"
                  />
                </label>

                <label class="server-field">
                  <span>密码</span>
                  <input
                    v-model="authPassword"
                    type="password"
                    class="server-input"
                    :autocomplete="authMode === 'register' ? 'new-password' : 'current-password'"
                    placeholder="至少 4 位"
                    required
                  />
                </label>

                <button type="submit" class="server-btn-primary full-width" :disabled="authBusy">
                  <AppIcon :icon="Login" />
                  <span>{{ authBusy ? '提交中' : authMode === 'register' ? '注册并登录' : '登录' }}</span>
                </button>
              </form>
            </template>

            <!-- TAB 3: Personal Student Profile & Interactive Reference Persona Library -->
            <template v-else>
              <div v-if="!isServerAuthenticated" class="server-block">
                <div class="account-actions">
                  <button type="button" class="server-btn-primary" @click="activeTab = 'account'">
                    登录账号
                  </button>
                  <button
                    v-if="!isServerMode"
                    type="button"
                    class="server-btn-ghost"
                    @click="handleSwitchMode('server')"
                  >
                    切换在线服务
                  </button>
                </div>
              </div>

              <template v-else>
                <div v-if="serverModeState.profileData" class="twin-banner">
                  <div class="twin-stat">
                    <strong>{{ coveragePercent }}%</strong>
                    <span>完整度</span>
                  </div>
                  <div class="twin-stat">
                    <strong>{{ serverModeState.profileData.twin.turn_count }}</strong>
                    <span>讨论轮</span>
                  </div>
                  <div class="twin-stat">
                    <strong>{{ serverModeState.profileData.twin.streak }}天</strong>
                    <span>连续</span>
                  </div>
                </div>

                <form class="server-block profile-form" @submit.prevent="handleSaveProfile">
                  <div class="profile-grid-2">
                    <label class="server-field">
                      <span>院校层次</span>
                      <select v-model="formSchoolTier" class="server-input">
                        <option v-for="t in SCHOOL_TIER_OPTIONS" :key="t" :value="t">
                          {{ t || '未填' }}
                        </option>
                      </select>
                    </label>
                    <label class="server-field">
                      <span>年级</span>
                      <select v-model="formGrade" class="server-input">
                        <option v-for="g in GRADE_LABELS" :key="g" :value="g">
                          {{ g || '未填' }}
                        </option>
                      </select>
                    </label>
                  </div>

                  <div class="profile-grid-2">
                    <label class="server-field">
                      <span>专业</span>
                      <input v-model="formMajor" type="text" class="server-input" placeholder="专业" />
                    </label>
                    <label class="server-field">
                      <span>周时长</span>
                      <input v-model="formWeeklyHours" type="number" min="1" max="40" class="server-input" />
                    </label>
                  </div>

                  <div class="profile-grid-3">
                    <label class="server-field">
                      <span>GPA</span>
                      <input v-model="formGpa" type="number" step="0.01" min="0" max="5" class="server-input" placeholder="3.5" />
                    </label>
                    <label class="server-field">
                      <span>均分</span>
                      <input v-model="formAvgScore" type="number" step="0.5" min="0" max="100" class="server-input" placeholder="85" />
                    </label>
                    <label class="server-field">
                      <span>排名 %</span>
                      <input v-model="formRankPct" type="number" step="1" min="1" max="100" class="server-input" placeholder="15" />
                    </label>
                  </div>

                  <div class="server-field">
                    <span>意向方向</span>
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
                    <span>讨论目标</span>
                    <input v-model="formGoal" type="text" class="server-input" placeholder="核心问题" />
                  </label>

                  <label class="server-field">
                    <span>个人经历</span>
                    <textarea v-model="formExperience" rows="2" class="server-input" placeholder="课程、项目或时间限制" />
                  </label>

                  <button type="submit" class="server-btn-primary full-width" :disabled="profileBusy">
                    <AppIcon :icon="Check" />
                    <span>{{ profileBusy ? '保存中' : '保存画像' }}</span>
                  </button>
                </form>

                <div v-if="serverModeState.profileData?.lepis_matches.length" class="server-block">
                  <span class="server-label">相似群体</span>
                  <ul class="match-list">
                    <li v-for="m in serverModeState.profileData.lepis_matches.slice(0, 4)" :key="m.persona_id">
                      <button type="button" class="match-item-btn" @click="selectPersonaById(m.persona_id)">
                        <div class="match-top">
                          <strong>{{ m.synthetic_name }}</strong>
                          <span class="match-score">{{ Math.round(m.match_percentage) }}%</span>
                        </div>
                        <p class="match-cluster">{{ m.cluster_name }}</p>
                      </button>
                    </li>
                  </ul>
                </div>
              </template>

              <div v-if="serverModeState.lepisCatalog" class="server-block">
                <button
                  type="button"
                  class="server-btn-ghost full-width"
                  @click="showPersonaLibrary = !showPersonaLibrary"
                >
                  <AppIcon :icon="Sparkles" />
                  <span>{{ showPersonaLibrary ? '收起参考画像' : '参考画像库' }}</span>
                </button>

                <div v-if="showPersonaLibrary" class="lepis-preview">
                  <div v-if="serverModeState.lepisCatalog.students.length" class="lepis-group">
                    <span class="lepis-group-label">学生</span>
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
                    <span class="lepis-group-label">导师</span>
                    <div class="chip-row">
                      <button
                        v-for="t in serverModeState.lepisCatalog.teachers"
                        :key="t.persona_id"
                        type="button"
                        class="lepis-chip-btn"
                        :class="{ 'is-selected': selectedPersonaCard?.persona_id === t.persona_id }"
                        :aria-pressed="selectedPersonaCard?.persona_id === t.persona_id"
                        @click="selectPersonaCard(t)"
                      >
                        {{ t.synthetic_name }}
                      </button>
                    </div>
                  </div>

                  <Transition name="server-drawer-fade">
                    <div
                      v-if="selectedPersonaCard"
                      :key="selectedPersonaCard.persona_id"
                      class="lepis-detail-flat"
                      aria-live="polite"
                    >
                      <div class="lepis-detail-head">
                        <strong>{{ selectedPersonaCard.synthetic_name }}</strong>
                        <button
                          type="button"
                          class="icon-btn lepis-detail-close"
                          aria-label="收起"
                          @click="selectedPersonaCard = null"
                        >
                          <AppIcon :icon="X" />
                        </button>
                      </div>
                      <p v-if="selectedPersonaCard.cluster_name" class="lepis-detail-text">
                        {{ selectedPersonaCard.cluster_name }}
                      </p>
                      <ul v-if="selectedPersonaCard.highlights?.length" class="lepis-detail-list">
                        <li v-for="(hl, idx) in selectedPersonaCard.highlights" :key="idx">{{ hl }}</li>
                      </ul>
                      <p v-if="selectedTeacherDetail?.angle" class="lepis-detail-text">
                        {{ selectedTeacherDetail.angle }}
                      </p>
                      <button
                        v-if="selectedPersonaCard.role === 'student'"
                        type="button"
                        class="server-btn-primary full-width"
                        @click="applyStudentPersonaToSetup(selectedPersonaCard)"
                      >
                        <span>套用此画像</span>
                        <AppIcon :icon="ArrowRight" />
                      </button>
                    </div>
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
                  <span>{{ loadingCatalog ? '读取中' : '加载参考画像' }}</span>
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
  background: rgba(15, 23, 42, 0.16);
  backdrop-filter: blur(3px);
  -webkit-backdrop-filter: blur(3px);
  display: flex;
  align-items: flex-end;
  justify-content: center;
  padding: 12px;
}

:root[data-theme='dark'] .server-drawer-backdrop {
  background: rgba(2, 6, 15, 0.56);
}

@media (min-width: 640px) {
  .server-drawer-backdrop {
    align-items: center;
  }
}

.server-drawer-panel {
  width: min(100%, 412px);
  max-height: 82dvh;
  border-radius: 28px;
  --glass-tint: rgb(248 252 255 / 44%);
  --glass-blur: 3px;
  color: var(--text);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

:root[data-theme='dark'] .server-drawer-panel {
  --glass-tint: rgba(16, 25, 42, 0.72);
}

.server-drawer-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 18px 8px;
}

.server-drawer-title-wrap {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--text);
}

.server-head-actions {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.server-head-actions .icon-btn {
  color: var(--text);
}

.server-drawer-title {
  margin: 0;
  font-size: 16px;
  font-weight: 700;
  line-height: 1.3;
}

/* Flat typographic tab bar — hierarchy by weight & accent underline, no nested pill box */
.server-drawer-tabs {
  display: flex;
  align-items: center;
  gap: 20px;
  padding: 4px 18px 10px;
}

.server-tab-btn {
  position: relative;
  padding: 4px 0 6px;
  border: 0;
  background: transparent;
  color: #465568;
  font-size: 13.5px;
  font-weight: 500;
  white-space: nowrap;
  cursor: pointer;
}

:root[data-theme='dark'] .server-tab-btn {
  color: var(--text-secondary);
}

.server-tab-btn.is-active {
  color: var(--accent);
  font-weight: 700;
}

.server-tab-btn.is-active::after {
  content: '';
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 2px;
  border-radius: 999px;
  background: var(--accent);
}

.server-alert {
  margin: 0 18px 8px;
  font-size: 12.5px;
  line-height: 1.45;
}

.server-alert.is-error {
  color: var(--error);
}

.server-alert.is-ok {
  color: var(--accent);
}

.server-drawer-body {
  padding: 6px 18px 20px;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 18px;
}

.server-block {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.server-label {
  font-size: 12.5px;
  font-weight: 600;
  color: #3a4859;
}

:root[data-theme='dark'] .server-label {
  color: var(--text-secondary);
}

.mode-segmented {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

.mode-seg-btn {
  height: 38px;
  padding: 0 12px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.56);
  background: rgba(255, 255, 255, 0.28);
  color: var(--text);
  font-size: 13.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
}

:root[data-theme='dark'] .mode-seg-btn:not(.is-active) {
  background: rgba(255, 255, 255, 0.08);
  border-color: rgba(255, 255, 255, 0.2);
  color: var(--text);
}

.mode-seg-btn.is-active {
  border-color: var(--accent);
  background: var(--accent);
  color: #ffffff;
  font-weight: 600;
}

.server-url-row {
  display: flex;
  gap: 8px;
}

.server-input {
  width: 100%;
  min-width: 0;
  padding: 9px 12px;
  border-radius: 14px;
  border: 1px solid rgba(255, 255, 255, 0.62);
  background: rgba(255, 255, 255, 0.42);
  color: var(--text);
  font-size: 13.5px;
}

:root[data-theme='dark'] .server-input {
  background: rgba(15, 23, 38, 0.62);
  border-color: var(--input-border);
}

.server-input:focus {
  outline: none;
  border-color: var(--accent);
}

.server-btn-primary,
.server-btn-ghost {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  height: 38px;
  padding: 0 16px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  cursor: pointer;
  flex-shrink: 0;
}

.server-btn-primary {
  border: 0;
  background: var(--accent);
  color: #ffffff;
}

.server-btn-primary:disabled {
  opacity: 0.56;
  cursor: default;
}

.server-btn-ghost {
  border: 1px solid rgba(255, 255, 255, 0.62);
  background: rgba(255, 255, 255, 0.32);
  color: var(--text);
}

:root[data-theme='dark'] .server-btn-ghost {
  background: rgba(26, 38, 58, 0.56);
  border-color: var(--line);
}

.full-width {
  width: 100%;
}

/* Flat typographic telemetry rows — no nested card boxes or borders */
.server-telemetry-grid {
  display: flex;
  flex-direction: column;
  gap: 14px;
}

.telemetry-row {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.telemetry-head {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12.5px;
  font-weight: 600;
  color: #3a4859;
}

:root[data-theme='dark'] .telemetry-head {
  color: var(--text-secondary);
}

.telemetry-main {
  margin: 0;
  font-size: 14px;
  font-weight: 600;
  color: var(--text);
  word-break: break-all;
}

.telemetry-meta {
  margin: 0;
  font-size: 12.5px;
  color: #465568;
}

:root[data-theme='dark'] .telemetry-meta {
  color: var(--text-secondary);
}

.status-text-tag {
  margin-left: auto;
  font-size: 12px;
  font-weight: 600;
  background: transparent;
  border: 0;
  padding: 0;
}

.status-text-tag.is-green { color: var(--success); }
.status-text-tag.is-amber { color: var(--warning); }
.status-text-tag.is-blue { color: var(--accent); }
.status-text-tag.is-muted { color: var(--text-secondary); }

.status-toggle-btn {
  cursor: pointer;
}

.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 2px;
}

.account-head {
  display: flex;
  align-items: center;
  gap: 10px;
}

.account-avatar {
  width: 36px;
  height: 36px;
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
}

.account-sub {
  margin: 0;
  font-size: 12.5px;
  color: var(--text-secondary);
}

.account-actions {
  display: flex;
  gap: 8px;
}

.server-field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12px;
  color: #3a4859;
}

:root[data-theme='dark'] .server-field {
  color: var(--text-secondary);
}

/* Flat typographic stat strip — zero nested stat boxes */
.twin-banner {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
}

.twin-stat {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.twin-stat strong {
  font-size: 18px;
  font-weight: 700;
  color: var(--accent);
}

.twin-stat span {
  font-size: 11.5px;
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

.path-toggle-chip,
.lepis-chip-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 28px;
  padding: 0 11px;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.56);
  background: rgba(255, 255, 255, 0.30);
  color: var(--text);
  font-size: 12px;
  font-weight: 500;
  white-space: nowrap;
  cursor: pointer;
}

:root[data-theme='dark'] .path-toggle-chip:not(.is-selected),
:root[data-theme='dark'] .lepis-chip-btn:not(.is-selected) {
  background: rgba(255, 255, 255, 0.08);
  border-color: rgba(255, 255, 255, 0.2);
  color: var(--text);
}

.path-toggle-chip.is-selected,
.lepis-chip-btn.is-selected {
  border-color: var(--accent);
  background: var(--accent);
  color: #ffffff;
  font-weight: 600;
}

.match-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.match-item-btn {
  width: 100%;
  padding: 4px 0;
  border: 0;
  background: transparent;
  text-align: left;
  cursor: pointer;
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

.match-cluster {
  margin: 2px 0 0;
  font-size: 12px;
  color: var(--text-secondary);
}

.lepis-preview {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.lepis-group {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.lepis-group-label {
  font-size: 12px;
  font-weight: 600;
  color: var(--text-secondary);
}

.lepis-detail-flat {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding-top: 6px;
}

.lepis-detail-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 14.5px;
}

.lepis-detail-close {
  width: 28px;
  height: 28px;
}

.lepis-detail-list {
  margin: 0;
  padding-left: 16px;
  display: flex;
  flex-direction: column;
  gap: 3px;
  font-size: 12.5px;
  line-height: 1.5;
}

.lepis-detail-text {
  margin: 0;
  font-size: 12.5px;
  line-height: 1.5;
  color: var(--text-secondary);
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
