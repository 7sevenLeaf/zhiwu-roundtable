<script setup lang="ts">
import { menuMotion, vPress, vReveal } from '../../services/motion'
import { computed, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import {
  Check,
  Download,
  FileText,
  MoreH,
  Pen,
  Pin,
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
  type SidebarProject,
} from '../../services/projects'
import { defaultReplayCase, findReplayCase, getReplayExport } from '../../services/replay'
import { isServerAuthenticated } from '../../services/serverMode'
import { configureStage } from '../../services/stageState'

type FilterTab = 'all' | 'running' | 'completed'

const router = useRouter()

const searchQuery = ref('')
const filterTab = ref<FilterTab>('all')
const editingKey = ref<string | null>(null)
const editingTitle = ref('')
const notice = ref('')
const openMenuKey = ref<string | null>(null)

function projectKey(p: SidebarProject) {
  return `${p.mode}:${p.id}`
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

const enrichedProjects = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return allProjects.value
    .map((project) => ({
      project,
      meta: getProjectSummary(project),
      isFailed: project.mode === 'live' && project.liveStatus === 'failed',
    }))
    .filter(({ project, meta }) => {
      if (filterTab.value === 'running' && meta.status !== 'running') return false
      if (filterTab.value === 'completed' && meta.status !== 'completed') return false
      if (!q) return true
      const cfg = project.config
      const haystack = `${project.title} ${cfg?.major ?? ''} ${cfg?.goal ?? ''}`.toLowerCase()
      return haystack.includes(q)
    })
})

function openProject(project: SidebarProject) {
  const target = `/interviews/${project.mode}/${project.id}`
  recordLastRoundtable(target)
  void router.push({ name: 'interview', params: { mode: project.mode, id: project.id } })
}

function handleOpenResult(project: SidebarProject) {
  closeMoreMenu()
  void router.push({ name: 'result', params: { mode: project.mode, id: project.id } })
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
    editable: false,
    condensedProgress: 0.72,
  })
  resetHeaderState('项目')
  if (isServerAuthenticated.value) {
    void syncProjectsWithServer().catch(() => {})
  }
})
</script>

<template>
  <section class="projects-page liquid-glass-sheet" aria-label="圆桌项目列表">
    <div class="projects-toolbar">
      <div class="projects-search-box liquid-glass-pill">
        <AppIcon :icon="Search" />
        <input
          v-model="searchQuery"
          type="search"
          class="projects-search-input"
          placeholder="搜索项目标题"
          aria-label="搜索项目标题"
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

      <button
        type="button"
        class="icon-btn"
        aria-label="重播开场动画"
        title="重播开场动画"
        @click="handleReplayIntro"
      >
        <AppIcon :icon="Sparkles" />
      </button>
    </div>

    <div class="projects-filter-tabs" role="tablist" aria-label="项目状态筛选">
      <button
        type="button"
        role="tab"
        v-press
        class="filter-tag-pill"
        :class="{ 'is-active': filterTab === 'all' }"
        :aria-selected="filterTab === 'all'"
        @click="filterTab = 'all'"
      >
        全部
      </button>
      <button
        type="button"
        role="tab"
        v-press
        class="filter-tag-pill"
        :class="{ 'is-active': filterTab === 'running' }"
        :aria-selected="filterTab === 'running'"
        @click="filterTab = 'running'"
      >
        进行中
      </button>
      <button
        type="button"
        role="tab"
        v-press
        class="filter-tag-pill"
        :class="{ 'is-active': filterTab === 'completed' }"
        :aria-selected="filterTab === 'completed'"
        @click="filterTab = 'completed'"
      >
        已完成
      </button>
    </div>

    <p v-if="notice" class="status-text">{{ notice }}</p>

    <ul v-if="enrichedProjects.length" v-reveal="filterTab" class="projects-list">
      <li
        v-for="{ project, meta, isFailed } in enrichedProjects"
        :key="projectKey(project)"
        class="project-row project-card liquid-glass"
        :class="{
          'is-menu-open': openMenuKey === projectKey(project),
        }"
      >
        <span v-if="meta.isFlowing" class="project-orbit-glow" aria-hidden="true" />
        <div v-if="editingKey === projectKey(project)" class="project-row-rename">
          <input
            v-model="editingTitle"
            class="project-rename-input"
            type="text"
            maxlength="48"
            @keydown.enter="commitRename(project)"
            @keydown.esc="editingKey = null"
          />
          <button type="button" class="icon-btn" aria-label="确认重命名" @click="commitRename(project)">
            <AppIcon :icon="Check" />
          </button>
          <button type="button" class="icon-btn" aria-label="取消重命名" @click="editingKey = null">
            <AppIcon :icon="X" />
          </button>
        </div>

        <div v-else class="project-row-main">
          <button type="button" class="project-row-hit" @click="openProject(project)">
            <div class="project-row-top">
              <span class="project-row-title">
                <span v-if="project.pinned" class="project-pin-dot" aria-label="已置顶" />
                {{ project.title }}
                <span v-if="isFailed" class="project-failed-tag">中断</span>
              </span>
            </div>

            <div class="project-row-bottom">
              <div class="project-progress-wrap">
                <div
                  class="project-progress-track"
                  role="progressbar"
                  :aria-valuenow="meta.progressPercent"
                  aria-valuemin="0"
                  aria-valuemax="100"
                >
                  <div
                    class="project-progress-fill"
                    :class="{ 'is-running': meta.isFlowing }"
                    :style="{ width: `${meta.progressPercent}%` }"
                  />
                </div>
                <span class="project-progress-num">{{ meta.turnText }}</span>
              </div>

              <div class="project-avatar-stack" aria-label="参与角色">
                <template v-for="role in meta.roles.slice(0, 4)" :key="role.id">
                  <img
                    v-if="avatarImage(role)"
                    :src="avatarImage(role)"
                    :alt="role.name"
                    class="project-mini-avatar"
                  />
                  <span v-else class="project-mini-avatar project-mini-fallback">{{ role.name.slice(0, 1) }}</span>
                </template>
              </div>
            </div>
          </button>

          <div class="project-row-right">
            <span class="project-row-date">{{ formatDate(project.updatedAt) }}</span>
            <button
              type="button"
              class="icon-btn project-row-more"
              :aria-expanded="openMenuKey === projectKey(project)"
              aria-label="项目操作"
              @click.stop="toggleMoreMenu(project)"
            >
              <AppIcon :icon="MoreH" />
            </button>

            <Transition v-bind="menuMotion">
              <div
                v-if="openMenuKey === projectKey(project)"
                class="project-more-menu liquid-glass"
                role="menu"
                aria-label="项目操作选项"
                @click.stop
              >
                <button type="button" role="menuitem" class="project-more-item" @click="handleTogglePin(project)">
                  <AppIcon :icon="Pin" />
                  <span>{{ project.pinned ? '取消置顶' : '置顶' }}</span>
                </button>
                <button type="button" role="menuitem" class="project-more-item" @click="startRename(project)">
                  <AppIcon :icon="Pen" />
                  <span>重命名</span>
                </button>
                <button type="button" role="menuitem" class="project-more-item" @click="handleOpenResult(project)">
                  <AppIcon :icon="FileText" />
                  <span>查看结果</span>
                </button>
                <button type="button" role="menuitem" class="project-more-item" @click="handleExport(project)">
                  <AppIcon :icon="Download" />
                  <span>导出记录</span>
                </button>
                <button
                  v-if="project.mode !== 'live'"
                  type="button"
                  role="menuitem"
                  class="project-more-item"
                  @click="handleReset(project)"
                >
                  <AppIcon :icon="Refresh" />
                  <span>重新开始</span>
                </button>
                <button
                  v-if="!project.builtin"
                  type="button"
                  role="menuitem"
                  class="project-more-item is-danger"
                  @click="handleDelete(project)"
                >
                  <AppIcon :icon="Trash2" />
                  <span>删除</span>
                </button>
              </div>
            </Transition>
          </div>
        </div>
      </li>
    </ul>

    <div v-else v-reveal class="projects-empty">
      <p>暂无符合条件的圆桌项目</p>
    </div>

    <div v-if="openMenuKey" class="project-more-backdrop" @click="closeMoreMenu" />
  </section>
</template>

<style scoped>
.project-failed-tag {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 6px;
  border-radius: 999px;
  background: var(--warning-soft);
  color: var(--warning);
  font-size: 11px;
  font-weight: 500;
  vertical-align: middle;
}
</style>
