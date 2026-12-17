<script setup lang="ts">
import { menuMotion, vPress, vReveal } from '../../services/motion'
import { computed, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import {
  AlertCircle,
  ArrowRight,
  Check,
  Download,
  FileText,
  MoreH,
  Pen,
  Pin,
  Play,
  Plus,
  Refresh,
  Search,
  Sparkles,
  Trash2,
  X,
} from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import { avatarImage } from '../../services/avatars'
import { shareInterview } from '../../services/exportInterview'
import { resetHeaderState } from '../../services/headerState'
import { getLiveExport } from '../../services/live'
import { clearLastRoundtableIfMatches, recordLastRoundtable, replayIntro } from '../../services/onboarding'
import {
  allProjects,
  deleteProject,
  getLocalExport,
  getProjectSummary,
  renameProject,
  resetProjectSession,
  syncProjectsWithServer,
  togglePinProject,
  type ProjectSummaryMeta,
  type SidebarProject,
} from '../../services/projects'
import { defaultReplayCase, findReplayCase, getReplayExport } from '../../services/replay'
import { isServerAuthenticated } from '../../services/serverMode'
import { configureStage } from '../../services/stageState'

type FilterTab = 'all' | 'running' | 'completed'
type CardStatus = 'running' | 'completed' | 'failed'

interface EnrichedProject {
  project: SidebarProject
  meta: ProjectSummaryMeta
  cardStatus: CardStatus
  studentSummary: string
  goalPreview: string
  teacherCount: number
}

const router = useRouter()

const searchQuery = ref('')
const filterTab = ref<FilterTab>('all')
const editingKey = ref<string | null>(null)
const editingTitle = ref('')
const notice = ref('')
const noticeError = ref(false)
const openMenuKey = ref<string | null>(null)

function projectKey(p: SidebarProject) {
  return `${p.mode}:${p.id}`
}

function gradeLabel(grade?: number) {
  if (!grade) return ''
  const map: Record<number, string> = { 1: '大一', 2: '大二', 3: '大三', 4: '大四', 5: '研一' }
  return map[grade] ?? `${grade}年级`
}

function modeBadgeText(mode: SidebarProject['mode']) {
  if (mode === 'live') return '实时服务'
  if (mode === 'replay') return '精选演示'
  return '本地模拟'
}

function statusBadgeText(status: CardStatus) {
  if (status === 'completed') return '已结案'
  if (status === 'failed') return '生成中断'
  return '进行中'
}

function formatDate(ts: number) {
  const d = new Date(ts)
  const now = new Date()
  if (
    d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() &&
    d.getDate() === now.getDate()
  ) {
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`
  }
  return `${d.getMonth() + 1}月${d.getDate()}日`
}

const allEnriched = computed<EnrichedProject[]>(() =>
  allProjects.value.map((project) => {
    const meta = getProjectSummary(project)
    const isFailed = project.mode === 'live' && project.liveStatus === 'failed'
    const cardStatus: CardStatus = isFailed ? 'failed' : meta.status
    const cfg = project.config
    const parts: string[] = []
    if (cfg?.major) parts.push(cfg.major)
    if (cfg?.grade) parts.push(gradeLabel(cfg.grade))
    if (cfg?.weeklyHours) parts.push(`每周 ${cfg.weeklyHours}h`)
    const goalClean = (cfg?.goal ?? '').trim()
    const goalPreview = goalClean && goalClean !== project.title.trim() ? goalClean : ''
    const teacherCount = meta.roles.filter((r) => r.type === 'teacher').length

    return {
      project,
      meta,
      cardStatus,
      studentSummary: parts.join(' · '),
      goalPreview,
      teacherCount,
    }
  }),
)

const counts = computed(() => {
  let running = 0
  let completed = 0
  for (const item of allEnriched.value) {
    if (item.cardStatus === 'completed') completed++
    else running++
  }
  return {
    all: allEnriched.value.length,
    running,
    completed,
  }
})

const filteredProjects = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return allEnriched.value.filter(({ project, cardStatus, studentSummary, goalPreview }) => {
    if (filterTab.value === 'running' && cardStatus === 'completed') return false
    if (filterTab.value === 'completed' && cardStatus !== 'completed') return false
    if (!q) return true
    const haystack = `${project.title} ${studentSummary} ${goalPreview}`.toLowerCase()
    return haystack.includes(q)
  })
})

function goCreateNew() {
  void router.push({ name: 'setup' })
}

function openProject(project: SidebarProject) {
  const target = `/interviews/${project.mode}/${project.id}`
  recordLastRoundtable(target)
  void router.push({ name: 'interview', params: { mode: project.mode, id: project.id } })
}

function openResult(project: SidebarProject) {
  closeMoreMenu()
  void router.push({ name: 'result', params: { mode: project.mode, id: project.id } })
}

function openPrimaryAction(item: EnrichedProject) {
  if (item.cardStatus === 'completed') {
    openResult(item.project)
  } else {
    openProject(item.project)
  }
}

function toggleMoreMenu(project: SidebarProject) {
  const key = projectKey(project)
  openMenuKey.value = openMenuKey.value === key ? null : key
}

function closeMoreMenu() {
  openMenuKey.value = null
}

function startRename(project: SidebarProject) {
  closeMoreMenu()
  editingKey.value = projectKey(project)
  editingTitle.value = project.title
}

function commitRename(project: SidebarProject) {
  if (editingKey.value !== projectKey(project)) return
  renameProject(project.mode, project.id, editingTitle.value)
  editingKey.value = null
}

function handleTogglePin(project: SidebarProject) {
  togglePinProject(project.mode, project.id)
  closeMoreMenu()
}

function handleReset(project: SidebarProject) {
  resetProjectSession(project.mode, project.id)
  closeMoreMenu()
  openProject(project)
}

async function handleExport(project: SidebarProject) {
  closeMoreMenu()
  notice.value = ''
  noticeError.value = false
  try {
    let payload
    if (project.mode === 'replay') {
      const targetReplay = findReplayCase(project.id) ?? defaultReplayCase
      payload = getReplayExport(targetReplay)
    } else if (project.mode === 'local') {
      payload = getLocalExport(project.id)
    } else {
      payload = await getLiveExport(project.id, [])
    }
    const outcome = await shareInterview(payload)
    if (outcome === 'downloaded') notice.value = '已导出完整记录文件。'
    else if (outcome === 'shared') notice.value = '已调起系统分享。'
  } catch (err) {
    noticeError.value = true
    notice.value = err instanceof Error ? err.message : '导出失败，请稍后重试。'
  }
}

function handleDelete(project: SidebarProject) {
  closeMoreMenu()
  if (project.builtin) return
  deleteProject(project.mode, project.id)
  clearLastRoundtableIfMatches(`/interviews/${project.mode}/${project.id}`)
}

function handleReplayIntro() {
  replayIntro()
}

onMounted(() => {
  configureStage({
    visible: true,
    cameraMode: 'overview',
    studentCallout: false,
    editable: false,
    condensedProgress: 0.72,
  })
  resetHeaderState('我的记录')
  if (isServerAuthenticated.value) {
    void syncProjectsWithServer().catch(() => {})
  }
})
</script>

<template>
  <section class="projects-page projects-dashboard liquid-glass-sheet" aria-label="圆桌项目记录">
    <!-- Top Hero Strip: Stats + Primary CTA -->
    <header class="projects-hero">
      <div class="projects-hero-copy">
        <h1 class="projects-hero-title">我的圆桌记录</h1>
        <p class="projects-hero-sub">
          共 {{ counts.all }} 场圆桌 · {{ counts.running }} 场进行中 · {{ counts.completed }} 场已结案
        </p>
      </div>

      <div class="projects-hero-actions">
        <button
          type="button"
          class="projects-replay-btn"
          aria-label="重播开场动画"
          title="重播开场动画"
          @click="handleReplayIntro"
        >
          <AppIcon :icon="Sparkles" />
          <span class="projects-replay-label">开场动画</span>
        </button>

        <button type="button" class="projects-new-cta" @click="goCreateNew">
          <AppIcon :icon="Plus" />
          <span>开启新圆桌</span>
        </button>
      </div>
    </header>

    <!-- Search + Status Filters -->
    <div class="projects-controls-bar">
      <div class="projects-search-box">
        <AppIcon :icon="Search" />
        <input
          v-model="searchQuery"
          type="search"
          class="projects-search-input"
          placeholder="搜索标题、专业或讨论问题…"
          aria-label="搜索项目标题、专业或讨论问题"
        />
        <button
          v-if="searchQuery"
          type="button"
          class="teacher-search-clear"
          aria-label="清空搜索"
          @click="searchQuery = ''"
        >
          <AppIcon :icon="X" />
        </button>
      </div>

      <div class="projects-filter-tabs" role="tablist" aria-label="项目状态筛选">
        <button
          type="button"
          role="tab"
          class="filter-tag-pill"
          :class="{ 'is-active': filterTab === 'all' }"
          :aria-selected="filterTab === 'all'"
          @click="filterTab = 'all'"
        >
          全部 ({{ counts.all }})
        </button>
        <button
          type="button"
          role="tab"
          class="filter-tag-pill"
          :class="{ 'is-active': filterTab === 'running' }"
          :aria-selected="filterTab === 'running'"
          @click="filterTab = 'running'"
        >
          进行中 ({{ counts.running }})
        </button>
        <button
          type="button"
          role="tab"
          class="filter-tag-pill"
          :class="{ 'is-active': filterTab === 'completed' }"
          :aria-selected="filterTab === 'completed'"
          @click="filterTab = 'completed'"
        >
          已结案 ({{ counts.completed }})
        </button>
      </div>
    </div>

    <p v-if="notice" class="projects-notice" :class="{ 'is-error': noticeError }" role="status">
      {{ notice }}
    </p>

    <!-- Responsive Card Grid -->
    <ul v-if="filteredProjects.length" class="projects-card-grid desktop-card-grid-2">
      <li
        v-for="item in filteredProjects"
        :key="projectKey(item.project)"
        class="project-card liquid-glass"
        :class="{
          'is-flowing': item.meta.isFlowing,
          'is-completed': item.cardStatus === 'completed',
          'is-failed': item.cardStatus === 'failed',
          'is-menu-open': openMenuKey === projectKey(item.project),
        }"
      >
        <span v-if="item.meta.isFlowing" class="project-orbit-glow" aria-hidden="true" />

        <div class="project-card-inner">
          <!-- Top Meta Badges + More Menu -->
          <div class="project-card-head">
            <div class="project-card-badges">
              <span class="p-badge p-badge-mode" :data-mode="item.project.mode">
                {{ modeBadgeText(item.project.mode) }}
              </span>
              <span class="p-badge p-badge-status" :data-status="item.cardStatus">
                <i v-if="item.cardStatus === 'running'" class="p-status-pulse" aria-hidden="true" />
                {{ statusBadgeText(item.cardStatus) }}
              </span>
              <span v-if="item.project.pinned" class="p-badge p-badge-pin">置顶</span>
            </div>

            <div class="project-card-head-right">
              <span class="project-card-date">{{ formatDate(item.project.updatedAt) }}</span>
              <button
                type="button"
                class="icon-btn project-card-more-btn"
                :aria-expanded="openMenuKey === projectKey(item.project)"
                aria-label="更多项目操作"
                @click.stop="toggleMoreMenu(item.project)"
              >
                <AppIcon :icon="MoreH" />
              </button>

              <Transition name="glass-popover">
                <div
                  v-if="openMenuKey === projectKey(item.project)"
                  class="project-more-menu liquid-glass"
                  role="menu"
                  aria-label="项目操作选项"
                  @click.stop
                >
                  <button
                    type="button"
                    role="menuitem"
                    class="project-more-item"
                    @click="handleTogglePin(item.project)"
                  >
                    <AppIcon :icon="Pin" />
                    <span>{{ item.project.pinned ? '取消置顶' : '置顶记录' }}</span>
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    class="project-more-item"
                    @click="startRename(item.project)"
                  >
                    <AppIcon :icon="Pen" />
                    <span>重命名</span>
                  </button>
                  <button
                    v-if="item.cardStatus === 'completed'"
                    type="button"
                    role="menuitem"
                    class="project-more-item"
                    @click="openResult(item.project)"
                  >
                    <AppIcon :icon="FileText" />
                    <span>查看结案报告</span>
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    class="project-more-item"
                    @click="handleExport(item.project)"
                  >
                    <AppIcon :icon="Download" />
                    <span>导出记录</span>
                  </button>
                  <button
                    v-if="item.project.mode !== 'live'"
                    type="button"
                    role="menuitem"
                    class="project-more-item"
                    @click="handleReset(item.project)"
                  >
                    <AppIcon :icon="Refresh" />
                    <span>重新开始</span>
                  </button>
                  <button
                    v-if="!item.project.builtin"
                    type="button"
                    role="menuitem"
                    class="project-more-item is-danger"
                    @click="handleDelete(item.project)"
                  >
                    <AppIcon :icon="Trash2" />
                    <span>删除记录</span>
                  </button>
                </div>
              </Transition>
            </div>
          </div>

          <!-- Inline Rename Mode -->
          <div v-if="editingKey === projectKey(item.project)" class="project-row-rename">
            <input
              v-model="editingTitle"
              class="project-rename-input"
              type="text"
              maxlength="48"
              aria-label="重命名项目"
              @keydown.enter="commitRename(item.project)"
              @keydown.esc="editingKey = null"
            />
            <button type="button" class="icon-btn" aria-label="确认重命名" @click="commitRename(item.project)">
              <AppIcon :icon="Check" />
            </button>
            <button type="button" class="icon-btn" aria-label="取消重命名" @click="editingKey = null">
              <AppIcon :icon="X" />
            </button>
          </div>

          <!-- Card Main Body -->
          <button
            v-else
            type="button"
            class="project-card-body-btn"
            @click="openPrimaryAction(item)"
          >
            <h2 class="project-card-title">{{ item.project.title }}</h2>

            <p v-if="item.studentSummary" class="project-card-student">
              {{ item.studentSummary }}
            </p>

            <p v-if="item.goalPreview" class="project-card-goal">
              {{ item.goalPreview }}
            </p>

            <div class="project-card-metrics">
              <div class="project-progress-wrap">
                <div
                  class="project-progress-track"
                  role="progressbar"
                  :aria-valuenow="item.meta.progressPercent"
                  aria-valuemin="0"
                  aria-valuemax="100"
                >
                  <div
                    class="project-progress-fill"
                    :class="{ 'is-running': item.meta.isFlowing }"
                    :style="{ width: `${item.meta.progressPercent}%` }"
                  />
                </div>
                <span class="project-progress-num">{{ item.meta.turnText }}</span>
              </div>

              <div class="project-card-people" aria-label="参与角色">
                <div class="project-avatar-stack">
                  <template v-for="role in item.meta.roles.slice(0, 5)" :key="role.id">
                    <img
                      v-if="avatarImage(role)"
                      :src="avatarImage(role)"
                      :alt="role.name"
                      class="project-mini-avatar"
                    />
                    <span v-else class="project-mini-avatar project-mini-fallback">
                      {{ role.name.slice(0, 1) }}
                    </span>
                  </template>
                </div>
                <span class="project-people-count">
                  {{ item.teacherCount > 0 ? `${item.teacherCount} 位导师` : `${item.meta.roles.length} 位参与` }}
                </span>
              </div>
            </div>
          </button>

          <!-- Status-Aware Card Footer Actions -->
          <div class="project-card-actions">
            <template v-if="item.cardStatus === 'completed'">
              <button
                type="button"
                class="p-action-btn is-primary"
                @click="openResult(item.project)"
              >
                <AppIcon :icon="FileText" />
                <span>查看结案报告</span>
                <AppIcon :icon="ArrowRight" />
              </button>
              <button
                type="button"
                class="p-action-btn is-secondary"
                @click="openProject(item.project)"
              >
                <AppIcon :icon="Play" />
                <span>回看对话</span>
              </button>
            </template>

            <template v-else-if="item.cardStatus === 'failed'">
              <button
                type="button"
                class="p-action-btn is-warning"
                @click="openProject(item.project)"
              >
                <AppIcon :icon="AlertCircle" />
                <span>进入排查与重试</span>
                <AppIcon :icon="ArrowRight" />
              </button>
            </template>

            <template v-else>
              <button
                type="button"
                class="p-action-btn is-primary"
                @click="openProject(item.project)"
              >
                <AppIcon :icon="Play" />
                <span>继续圆桌</span>
                <AppIcon :icon="ArrowRight" />
              </button>
            </template>
          </div>
        </div>
      </li>
    </ul>

    <div v-else class="projects-empty-card">
      <p class="projects-empty-title">暂无符合条件的圆桌记录</p>
      <p class="projects-empty-sub">换个筛选关键词，或者立即开启一场新的多导师圆桌讨论。</p>
      <button type="button" class="projects-new-cta" @click="goCreateNew">
        <AppIcon :icon="Plus" />
        <span>开启新圆桌</span>
      </button>
    </div>

    <div v-if="openMenuKey" class="project-more-backdrop" @click="closeMoreMenu" />
  </section>
</template>

<style scoped>
.projects-dashboard {
  gap: 18px;
}

.projects-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
}

.projects-hero-copy {
  display: flex;
  flex-direction: column;
  gap: 3px;
  min-width: 0;
}

.projects-hero-title {
  margin: 0;
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--text);
}

.projects-hero-sub {
  margin: 0;
  font-size: 13px;
  color: var(--text-secondary);
}

.projects-hero-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}

.projects-replay-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  width: auto;
  min-width: 40px;
  white-space: nowrap;
  flex-shrink: 0;
  height: 38px;
  padding: 0 13px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--chip-bg);
  color: var(--text-secondary);
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 160ms ease, color 160ms ease, border-color 160ms ease;
}

.projects-replay-btn:hover {
  background: var(--surface-hover);
  color: var(--text);
  border-color: var(--line-strong);
}

.projects-replay-label {
  display: none;
}

@media (min-width: 640px) {
  .projects-replay-btn {
    min-width: 108px;
  }

  .projects-replay-label {
    display: inline;
  }
}

.projects-new-cta {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  width: auto;
  min-width: 128px;
  white-space: nowrap;
  flex-shrink: 0;
  height: 40px;
  padding: 0 18px;
  border: 0;
  border-radius: 999px;
  background: var(--accent);
  color: #ffffff;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  box-shadow: 0 6px 18px rgba(0, 113, 227, 0.24);
  transition: background-color 160ms ease, transform 160ms ease;
}

.projects-new-cta:hover {
  background: var(--accent-hover);
  transform: translateY(-1px);
}

.projects-new-cta:active {
  transform: scale(0.97);
}

.projects-controls-bar {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

@media (min-width: 768px) {
  .projects-controls-bar {
    flex-direction: row;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
  }
}

.projects-notice {
  margin: 0;
  padding: 9px 14px;
  border-radius: 14px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 13px;
  font-weight: 500;
}

.projects-notice.is-error {
  background: var(--error-soft);
  color: var(--error);
}

.projects-card-grid {
  list-style: none;
  margin: 0;
  padding: 0;
}

.project-card {
  position: relative;
  border-radius: 22px;
  overflow: visible;
}

.project-card.is-menu-open {
  z-index: 60;
}

.project-card-inner {
  position: relative;
  z-index: 2;
  height: 100%;
  padding: 16px 18px;
  border-radius: 22px;
  background: var(--glass-bg-strong);
  border: 1px solid var(--line);
  display: flex;
  flex-direction: column;
  gap: 12px;
  transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
}

.project-card:hover .project-card-inner {
  border-color: var(--accent-border);
  box-shadow: 0 10px 26px rgba(15, 23, 42, 0.08);
}

.project-card.is-failed .project-card-inner {
  border-color: rgba(217, 119, 6, 0.34);
}

.project-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}

.project-card-badges {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
  min-width: 0;
}

.p-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 24px;
  padding: 0 9px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  white-space: nowrap;
}

.p-badge-mode {
  background: var(--surface);
  color: var(--text-secondary);
  border: 1px solid var(--line);
}

.p-badge-mode[data-mode='live'] {
  background: var(--accent-soft);
  color: var(--accent);
  border-color: var(--accent-border);
}

.p-badge-mode[data-mode='replay'] {
  background: rgba(124, 58, 237, 0.12);
  color: #7c3aed;
  border-color: rgba(124, 58, 237, 0.24);
}

:root[data-theme='dark'] .p-badge-mode[data-mode='replay'] {
  color: #c4b5fd;
  background: rgba(167, 139, 250, 0.16);
  border-color: rgba(167, 139, 250, 0.3);
}

.p-badge-status[data-status='completed'] {
  background: var(--success-soft);
  color: var(--success);
}

.p-badge-status[data-status='running'] {
  background: var(--accent-soft);
  color: var(--accent);
}

.p-badge-status[data-status='failed'] {
  background: var(--warning-soft);
  color: var(--warning);
}

.p-badge-pin {
  background: var(--surface-hover);
  color: var(--text);
}

.p-status-pulse {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
  animation: pPulse 1.8s ease-in-out infinite;
}

@keyframes pPulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.75); }
}

.project-card-head-right {
  position: relative;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex-shrink: 0;
}

.project-card-date {
  font-size: 12px;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.project-card-more-btn {
  width: 30px;
  height: 30px;
  border-radius: 10px;
}

.project-card-body-btn {
  width: 100%;
  padding: 0;
  border: 0;
  background: transparent;
  text-align: left;
  display: flex;
  flex-direction: column;
  gap: 8px;
  cursor: pointer;
  flex: 1;
}

.project-card-title {
  margin: 0;
  font-size: 16.5px;
  font-weight: 700;
  line-height: 1.38;
  color: var(--text);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.project-card-student {
  margin: 0;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--accent);
}

.project-card-goal {
  margin: 0;
  font-size: 13px;
  line-height: 1.5;
  color: var(--text-secondary);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

.project-card-metrics {
  margin-top: auto;
  padding-top: 6px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-wrap: wrap;
}

.project-card-people {
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.project-people-count {
  font-size: 12px;
  color: var(--text-secondary);
  white-space: nowrap;
}

.project-card-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
}

.p-action-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  white-space: nowrap;
  height: 38px;
  padding: 0 14px;
  border-radius: 12px;
  border: 1px solid transparent;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 160ms ease, border-color 160ms ease, transform 140ms ease;
}

.p-action-btn:active {
  transform: scale(0.98);
}

.p-action-btn.is-primary {
  flex: 1;
  background: var(--accent);
  color: #ffffff;
}

.p-action-btn.is-primary:hover {
  background: var(--accent-hover);
}

.p-action-btn.is-secondary {
  width: auto;
  min-width: 108px;
  flex-shrink: 0;
  background: var(--surface);
  border-color: var(--line);
  color: var(--text);
}

.p-action-btn.is-secondary:hover {
  background: var(--surface-hover);
}

.p-action-btn.is-warning {
  flex: 1;
  background: var(--warning-soft);
  border-color: rgba(217, 119, 6, 0.35);
  color: var(--warning);
}

.projects-empty-card {
  padding: 44px 20px;
  border-radius: 22px;
  border: 1px dashed var(--line-strong);
  background: var(--surface);
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  gap: 10px;
}

.projects-empty-title {
  margin: 0;
  font-size: 16px;
  font-weight: 600;
  color: var(--text);
}

.projects-empty-sub {
  margin: 0 0 6px;
  font-size: 13.5px;
  color: var(--text-secondary);
}
</style>
