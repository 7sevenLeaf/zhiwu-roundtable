<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import {
  Check,
  Cloud,
  Cpu,
  Database,
  Layers,
  Login,
  Logout,
  Refresh,
  Server,
  ShieldCheck,
  User,
  X,
} from 'reicon-vue'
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
  type ServerStudentProfile,
} from '../services/serverMode'

type DrawerTab = 'connection' | 'account' | 'profile'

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
const showLepisLibrary = ref(false)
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

async function refreshServerStatus() {
  clearNotices()
  if (urlInput.value.trim() !== serverModeState.apiBaseUrl) {
    const ok = setServerApiBaseUrl(urlInput.value)
    if (!ok) {
      errorNotice.value = '服务器地址格式无效，请输入如 /api/v1、http://172.16.x.x:8000/api/v1 或 https://.../api/v1。'
      return
    }
  }
  try {
    const info = await fetchServerInfo()
    statusNotice.value = info.model.healthy
      ? `已连接服务器 · 本地量化模型 ${info.model.modelId} 就绪`
      : '已连接后端服务（本地量化模型正在准备或待启动）。'
    void fetchLepisPersonas().catch(() => {})
    if (isServerAuthenticated.value) {
      await fetchMyProfile().catch(() => {})
      hydrateProfileForm()
    }
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '无法连接服务器。'
  }
}

async function handleSwitchOrchestrator(input: { enabled?: boolean; topology?: string }) {
  clearNotices()
  orchBusy.value = true
  try {
    const updated = await updateServerOrchestrator(input)
    statusNotice.value = updated.enabled
      ? `编排器已热切换为 ${updated.topology}（LangGraph Pregel BSP）。`
      : '已切换为传统旁路顺序调度（legacy）。'
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '切换编排器失败，请检查后端状态。'
  } finally {
    orchBusy.value = false
  }
}

function handleSwitchMode(mode: AppRunMode) {
  clearNotices()
  setAppRunMode(mode)
  if (mode === 'server') {
    const modelLabel = formatServerModelShort(serverModeState.serverInfo?.model.modelId)
    statusNotice.value = `已切换到服务器模式：对话由服务器本地量化模型（${modelLabel === '在线' ? '远端模型' : modelLabel}）生成，画像与项目存于服务器 SQLite。`
    void refreshServerStatus()
  } else {
    statusNotice.value = '已切换到本地模式：完全离线运行，项目保存在本机浏览器 localStorage。'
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
      errorNotice.value = '请先在「连接与模式」中配置有效的服务器地址。'
      return
    }
  }
  authBusy.value = true
  try {
    if (authMode.value === 'register') {
      await registerServerUser(authUsername.value, authPassword.value, authDisplayName.value)
      statusNotice.value = '注册并登录成功，正在同步云端画像与项目…'
    } else {
      await loginServerUser(authUsername.value, authPassword.value)
      statusNotice.value = '登录成功，正在同步云端画像与项目…'
    }
    authPassword.value = ''
    await fetchServerInfo().catch(() => {})
    await fetchMyProfile().catch(() => {})
    hydrateProfileForm()
    syncedCount.value = await syncProjectsWithServer().catch(() => 0)
    statusNotice.value = `已登录 @${serverModeState.user?.username}，同步 ${syncedCount.value ?? 0} 个服务器项目。`
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '认证失败，请重试。'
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
    statusNotice.value = `同步完成：已加载 ${syncedCount.value} 个服务器项目与最新学生画像。`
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
  statusNotice.value = '已退出当前账号、吊销服务端访问令牌并清理当前视图中的云端会话，支持切换其他用户登录。'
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
    errorNotice.value = '请先登录服务器账号再保存学生画像。'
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
    statusNotice.value = '学生画像已持久化至服务器 SQLite，并已刷新 LEPIS V4 只读相似度匹配。'
  } catch (err) {
    errorNotice.value = err instanceof Error ? err.message : '保存画像失败，请检查输入范围。'
  } finally {
    profileBusy.value = false
  }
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
</script>

<template>
  <Teleport to="body">
    <Transition name="server-drawer-fade">
      <div
        v-if="serverModeState.drawerOpen"
        class="server-drawer-backdrop"
        role="dialog"
        aria-modal="true"
        aria-label="运行模式与服务器设置"
        @click.self="closeServerModeDrawer"
      >
        <section class="server-drawer-panel liquid-glass-modal">
          <header class="server-drawer-head">
            <div class="server-drawer-title-wrap">
              <AppIcon :icon="isServerMode ? Server : Cloud" />
              <div>
                <h2 class="server-drawer-title">{{ isThinClientMode ? '远端服务器与账号' : '运行模式与服务器' }}</h2>
                <p class="server-drawer-subtitle">
                  {{
                    isThinClientMode
                      ? '精简客户端 · 远端量化模型与云端学生画像'
                      : isServerMode
                        ? `服务器模式 · 本地量化模型${serverModeState.serverInfo?.model.modelId ? ` (${formatServerModelShort(serverModeState.serverInfo.model.modelId)})` : ''} + 云端画像`
                        : '本地离线模式 · 浏览器 localStorage'
                  }}
                </p>
              </div>
            </div>
            <button
              type="button"
              class="icon-btn"
              aria-label="关闭服务器设置"
              @click="closeServerModeDrawer"
            >
              <AppIcon :icon="X" />
            </button>
          </header>

          <nav class="server-drawer-tabs" role="tablist" aria-label="服务器面板分区">
            <button
              type="button"
              role="tab"
              class="server-tab-btn"
              :class="{ 'is-active': activeTab === 'connection' }"
              :aria-selected="activeTab === 'connection'"
              @click="activeTab = 'connection'"
            >
              <AppIcon :icon="Server" />
              <span>模式与状态</span>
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
              <span>学生画像</span>
            </button>
          </nav>

          <p v-if="errorNotice" class="server-alert is-error" role="alert">{{ errorNotice }}</p>
          <p v-else-if="statusNotice" class="server-alert is-ok" role="status">{{ statusNotice }}</p>

          <div class="server-drawer-body">
            <!-- TAB 1: Mode & Live Server Telemetry -->
            <template v-if="activeTab === 'connection'">
              <div v-if="!isThinClientMode" class="server-block">
                <label class="server-label">客户端运行模式</label>
                <div class="mode-segmented" role="radiogroup" aria-label="客户端运行模式">
                  <button
                    type="button"
                    role="radio"
                    class="mode-seg-btn"
                    :class="{ 'is-active': !isServerMode }"
                    :aria-checked="!isServerMode"
                    @click="handleSwitchMode('local')"
                  >
                    <strong>本地模式 (Local)</strong>
                    <span>纯前端规则 + 本机存储</span>
                  </button>
                  <button
                    type="button"
                    role="radio"
                    class="mode-seg-btn"
                    :class="{ 'is-active': isServerMode }"
                    :aria-checked="isServerMode"
                    @click="handleSwitchMode('server')"
                  >
                    <strong>服务器模式 (Server)</strong>
                    <span>本地量化模型 + SQLite 画像</span>
                  </button>
                </div>
              </div>

              <div class="server-block">
                <label class="server-label" for="server-base-url-input">服务器 API 地址（以 /api/v1 结尾）</label>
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
                    <span>{{ serverModeState.loadingInfo ? '检测中…' : '检测' }}</span>
                  </button>
                </div>
              </div>

              <div v-if="serverModeState.serverInfo" class="server-telemetry-grid">
                <article class="telemetry-card">
                  <div class="telemetry-head">
                    <AppIcon :icon="Cpu" />
                    <span>本地量化推理引擎</span>
                    <span
                      class="status-badge"
                      :class="serverModeState.serverInfo.model.healthy ? 'is-green' : 'is-amber'"
                    >
                      {{ serverModeState.serverInfo.model.healthy ? '在线就绪' : '未就绪' }}
                    </span>
                  </div>
                  <p class="telemetry-main">{{ serverModeState.serverInfo.model.modelId }}</p>
                  <p class="telemetry-meta">{{ serverModeState.serverInfo.model.baseUrl }}</p>
                  <span v-if="serverModeState.serverInfo.model.deepseekDisabled" class="mini-chip">
                    零 DeepSeek 外部 API 调用
                  </span>
                </article>

                <article class="telemetry-card">
                  <div class="telemetry-head">
                    <AppIcon :icon="Database" />
                    <span>服务器用户持久化</span>
                    <span
                      class="status-badge"
                      :class="serverModeState.serverInfo.storage.healthy ? 'is-green' : 'is-amber'"
                    >
                      {{ serverModeState.serverInfo.storage.backend }}
                    </span>
                  </div>
                  <p class="telemetry-main">多用户隔离 · 学生画像 / Twin / 项目持久化</p>
                  <p v-if="serverModeState.serverInfo.storage.path" class="telemetry-meta">
                    {{ serverModeState.serverInfo.storage.path }}
                  </p>
                  <span v-if="serverConcurrency" class="mini-chip">
                    并发会话池：{{ serverConcurrency.sessionWorkers }} 路（活跃 {{ serverConcurrency.activeSessions }} / 排队 {{ serverConcurrency.queuedSessions }}）
                  </span>
                </article>

                <article class="telemetry-card">
                  <div class="telemetry-head">
                    <AppIcon :icon="Layers" />
                    <span>可插拔多智能体编排器</span>
                    <button
                      type="button"
                      class="status-badge status-toggle-btn"
                      :class="serverModeState.serverInfo.orchestrator.enabled ? 'is-blue' : 'is-muted'"
                      :disabled="orchBusy || !serverModeState.serverInfo.orchestrator.available"
                      @click="handleSwitchOrchestrator({ enabled: !serverModeState.serverInfo.orchestrator.enabled })"
                    >
                      {{ serverModeState.serverInfo.orchestrator.enabled ? '已启用 · 点击旁路' : '旁路/传统 · 点击启用' }}
                    </button>
                  </div>
                  <p class="telemetry-main">
                    当前拓扑：{{ serverModeState.serverInfo.orchestrator.topology }}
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
                      {{ plug }}
                    </button>
                  </div>
                </article>
              </div>
              <p v-else class="server-hint">
                点击「检测」可实时查看服务器本地量化模型、SQLite 存储与可插拔编排器运行状态。
              </p>
            </template>

            <!-- TAB 2: Multi-User Account & Project Sync -->
            <template v-else-if="activeTab === 'account'">
              <div v-if="isServerAuthenticated && serverModeState.user" class="server-block account-card">
                <div class="account-head">
                  <div class="account-avatar">{{ serverModeState.user.displayName.slice(0, 1).toUpperCase() }}</div>
                  <div>
                    <p class="account-name">{{ serverModeState.user.displayName }}</p>
                    <p class="account-sub">@{{ serverModeState.user.username }} · 多用户隔离已开启</p>
                  </div>
                </div>
                <p class="server-hint">
                  当前用户在服务器模式下的圆桌项目与学生画像会自动同步到后端 SQLite，换设备或重启服务不丢失。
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
                    注册新用户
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
                  <span>昵称（可选）</span>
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
                    placeholder="至少 4 位密码"
                    required
                  />
                </label>

                <button type="submit" class="server-btn-primary full-width" :disabled="authBusy">
                  <AppIcon :icon="Login" />
                  <span>{{ authBusy ? '提交中…' : authMode === 'register' ? '注册并登录' : '登录服务器' }}</span>
                </button>
              </form>
            </template>

            <!-- TAB 3: Persisted Student Profile / Twin & Read-Only LEPIS V4 Matching -->
            <template v-else>
              <div v-if="!isServerAuthenticated" class="server-block">
                <p class="server-hint">
                  登录后可查看并编辑持久化在服务器上的个人学生画像（StudentProfile / StudentTwin），并实时计算与 LEPIS V4 群体画像库的只读相似度匹配。
                </p>
                <button type="button" class="server-btn-primary" @click="activeTab = 'account'">
                  前往登录 / 注册
                </button>
              </div>

              <template v-else>
                <div v-if="serverModeState.profileData" class="twin-banner">
                  <div class="twin-stat">
                    <strong>{{ coveragePercent }}%</strong>
                    <span>画像完整度</span>
                  </div>
                  <div class="twin-stat">
                    <strong>{{ serverModeState.profileData.twin.turn_count }}</strong>
                    <span>累计咨询轮</span>
                  </div>
                  <div class="twin-stat">
                    <strong>{{ serverModeState.profileData.twin.streak }} 天</strong>
                    <span>连续记录</span>
                  </div>
                  <div class="twin-stat">
                    <strong>M9 隔离</strong>
                    <span>群体画像只读</span>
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
                    <span>目标升学路径</span>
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
                    <span>核心升学目标</span>
                    <input
                      v-model="formGoal"
                      type="text"
                      class="server-input"
                      placeholder="例如：权衡保研夏令营与工程实习时间安排"
                    />
                  </label>

                  <label class="server-field">
                    <span>经历与约束补充</span>
                    <textarea
                      v-model="formExperience"
                      rows="2"
                      class="server-input"
                      placeholder="课程项目、科研经历、意向地区或时间限制…"
                    />
                  </label>

                  <button type="submit" class="server-btn-primary full-width" :disabled="profileBusy">
                    <AppIcon :icon="Check" />
                    <span>{{ profileBusy ? '保存中…' : '保存画像到服务器' }}</span>
                  </button>
                </form>

                <!-- Read-only LEPIS V4 Archetype Matches (M9 Isolated) -->
                <div v-if="serverModeState.profileData?.lepis_matches.length" class="server-block">
                  <div class="block-head">
                    <span class="server-label">LEPIS V4 群体画像相似度匹配（只读）</span>
                    <span class="mini-chip">M9 物理隔离</span>
                  </div>
                  <ul class="match-list">
                    <li
                      v-for="m in serverModeState.profileData.lepis_matches.slice(0, 4)"
                      :key="m.persona_id"
                      class="match-item"
                    >
                      <div class="match-top">
                        <strong>{{ m.synthetic_name }} · {{ m.persona_id }}</strong>
                        <span class="match-score">{{ Math.round(m.match_percentage) }}%</span>
                      </div>
                      <p class="match-cluster">{{ m.cluster_name }}</p>
                      <p v-if="m.reasons.length" class="match-reasons">{{ m.reasons.join(' · ') }}</p>
                    </li>
                  </ul>
                </div>
              </template>

              <!-- Optional Read-Only LEPIS V4 Persona Catalog Preview -->
              <div v-if="serverModeState.lepisCatalog" class="server-block">
                <button
                  type="button"
                  class="server-btn-ghost full-width"
                  @click="showLepisLibrary = !showLepisLibrary"
                >
                  {{
                    showLepisLibrary
                      ? '收起 LEPIS V4 精品画像库'
                      : `查看 LEPIS V4 精品画像库（${serverModeState.lepisCatalog.students.length} 学生 / ${serverModeState.lepisCatalog.teachers.length} 导师）`
                  }}
                </button>
                <div v-if="showLepisLibrary" class="lepis-preview">
                  <p class="telemetry-meta">底层群体画像仅作只读参考与相似度匹配，绝不被个人输入改写。</p>
                  <div class="chip-row">
                    <span
                      v-for="s in serverModeState.lepisCatalog.students"
                      :key="s.persona_id"
                      class="mini-chip"
                    >
                      {{ s.synthetic_name }} ({{ s.persona_id }})
                    </span>
                  </div>
                  <div class="chip-row">
                    <span
                      v-for="t in serverModeState.lepisCatalog.teachers"
                      :key="t.persona_id"
                      class="mini-chip is-teacher"
                    >
                      {{ t.synthetic_name }} ({{ t.persona_id }})
                    </span>
                  </div>
                </div>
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
  background: rgba(15, 23, 42, 0.34);
  backdrop-filter: blur(6px);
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
  width: min(100%, 460px);
  max-height: 86vh;
  border-radius: 24px;
  background: rgba(255, 255, 255, 0.94);
  border: 1px solid rgba(255, 255, 255, 0.72);
  box-shadow: 0 24px 60px rgba(15, 23, 42, 0.2);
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
  gap: 10px;
}

.server-drawer-title {
  margin: 0;
  font-size: 16px;
  font-weight: 600;
  line-height: 1.3;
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
  border: 1px solid transparent;
  border-radius: 12px;
  padding: 7px 8px;
  font-size: 13px;
  font-weight: 500;
  background: transparent;
  color: var(--text-secondary);
  cursor: pointer;
  transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease;
}

.server-tab-btn.is-active {
  background: var(--bg);
  color: var(--accent);
  border-color: rgba(0, 113, 227, 0.22);
  box-shadow: 0 2px 8px rgba(0, 113, 227, 0.08);
}

.server-alert {
  margin: 10px 16px 0;
  padding: 8px 12px;
  border-radius: 12px;
  font-size: 13px;
  line-height: 1.45;
}

.server-alert.is-error {
  background: #fef2f2;
  color: var(--error);
}

.server-alert.is-ok {
  background: var(--accent-soft);
  color: var(--accent-hover);
}

.server-drawer-body {
  padding: 14px 16px 18px;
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
  padding: 10px 12px;
  border-radius: 14px;
  border: 1px solid var(--line);
  background: var(--surface);
  cursor: pointer;
  display: flex;
  flex-direction: column;
  gap: 2px;
  transition: border-color 0.16s ease, background 0.16s ease;
}

.mode-seg-btn strong {
  font-size: 13px;
  font-weight: 600;
}

.mode-seg-btn span {
  font-size: 11px;
  color: var(--text-secondary);
}

.mode-seg-btn.is-active {
  border-color: var(--accent);
  background: var(--accent-soft);
  color: var(--accent-hover);
}

.server-url-row {
  display: flex;
  gap: 8px;
}

.server-input {
  width: 100%;
  padding: 8px 11px;
  border-radius: 12px;
  border: 1px solid var(--line);
  background: var(--bg);
  font-size: 13px;
}

.server-btn-primary,
.server-btn-ghost {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  border-radius: 12px;
  padding: 8px 13px;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  flex-shrink: 0;
}

.server-btn-primary {
  border: none;
  background: var(--accent);
  color: #ffffff;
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

.full-width {
  width: 100%;
}

.server-telemetry-grid {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.telemetry-card {
  padding: 11px 13px;
  border-radius: 14px;
  border: 1px solid var(--line);
  background: var(--surface);
  display: flex;
  flex-direction: column;
  gap: 4px;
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
  font-size: 13px;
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
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
}

.status-badge.is-green {
  background: #dcfce7;
  color: #166534;
}

.status-badge.is-amber {
  background: #fef3c7;
  color: #92400e;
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
  gap: 6px;
  margin-top: 2px;
}

.mini-chip {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  background: var(--accent-soft);
  color: var(--accent-hover);
  width: fit-content;
}

.mini-chip.is-teacher {
  background: #f3e8ff;
  color: #6b21a8;
}

.server-hint {
  margin: 0;
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.5;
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
  font-weight: 600;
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
  padding: 6px;
  font-size: 13px;
  background: transparent;
  color: var(--text-secondary);
  cursor: pointer;
}

.auth-switch-btn.is-active {
  background: var(--bg);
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
  padding: 8px 6px;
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
  font-size: 10px;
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
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 4px 10px;
  font-size: 12px;
  background: var(--bg);
  color: var(--text-secondary);
  cursor: pointer;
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
  padding: 9px 11px;
  border-radius: 12px;
  border: 1px solid var(--line);
  background: var(--surface);
}

.match-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 13px;
}

.match-score {
  font-weight: 700;
  color: var(--accent);
}

.match-cluster,
.match-reasons {
  margin: 2px 0 0;
  font-size: 11px;
  color: var(--text-secondary);
}

.lepis-preview {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px;
  border-radius: 12px;
  background: var(--surface);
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
