<script setup lang="ts">
import { computed, nextTick, onUnmounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  AngleRight,
  Download,
  FileText,
  Folder,
  MoreH,
  Pen,
  Pin,
  Plus,
  Refresh,
  Search,
  Sidebar,
  Trash2,
  Users,
  X,
} from 'reicon-vue'
import { shareInterview } from '../services/exportInterview'
import { liveBaseUrl } from '../services/live'
import {
  allProjects,
  deleteProject,
  getLocalExport,
  renameProject,
  resetProjectSession,
  togglePinProject,
} from '../services/projects'
import type { ProjectMode, SidebarProject } from '../services/projects'
import { defaultReplayCase, getReplayExport } from '../services/replay'
import AppIcon from './AppIcon.vue'

defineProps<{
  mobileOpen: boolean
}>()

const emit = defineEmits<{
  toggleCollapse: []
  closeMobile: []
}>()

const route = useRoute()
const router = useRouter()

const query = ref('')
const showSearch = ref(false)
const editingKey = ref<string | null>(null)
const editingValue = ref('')
const activeMenuItem = ref<SidebarProject | null>(null)
const menuPos = ref({ top: 0, left: 0 })
const submenuOpen = ref(false)
const submenuEl = ref<HTMLElement | null>(null)
const toastText = ref('')

const OPEN_DELAY_MS = 120
const CLOSE_DELAY_MS = 240
let openTimer: number | undefined
let closeTimer: number | undefined
let lastPointer: { x: number; y: number } | null = null

function projectKey(p: Pick<SidebarProject, 'mode' | 'id'>) {
  return `${p.mode}:${p.id}`
}

const filteredProjects = computed(() => {
  const q = query.value.trim().toLowerCase()
  if (!q) return allProjects.value
  return allProjects.value.filter((p) => p.title.toLowerCase().includes(q))
})

const pinnedProjects = computed(() => filteredProjects.value.filter((p) => p.pinned))
const regularProjects = computed(() => filteredProjects.value.filter((p) => !p.pinned))

function isActive(p: SidebarProject) {
  return route.params.mode === p.mode && route.params.id === p.id
}

function isMenuOpenFor(p: SidebarProject) {
  return activeMenuItem.value !== null && projectKey(activeMenuItem.value) === projectKey(p)
}

function modeBadge(mode: ProjectMode) {
  if (mode === 'replay') return '演示'
  if (mode === 'live') return '实时'
  return '模拟'
}

function clearTimers() {
  if (openTimer !== undefined) window.clearTimeout(openTimer)
  if (closeTimer !== undefined) window.clearTimeout(closeTimer)
  openTimer = undefined
  closeTimer = undefined
}

function closeMenus() {
  clearTimers()
  activeMenuItem.value = null
  submenuOpen.value = false
  lastPointer = null
}

function pointSign(
  p1: { x: number; y: number },
  p2: { x: number; y: number },
  p3: { x: number; y: number },
) {
  return (p1.x - p3.x) * (p2.y - p3.y) - (p2.x - p3.x) * (p1.y - p3.y)
}

function isInsideSafeTriangle(current: { x: number; y: number }) {
  if (!lastPointer || !submenuEl.value || !submenuOpen.value) return false
  const rect = submenuEl.value.getBoundingClientRect()
  if (rect.width === 0 || rect.height === 0) return false
  const edgeX = current.x <= rect.left ? rect.left : rect.right
  const topCorner = { x: edgeX, y: rect.top }
  const bottomCorner = { x: edgeX, y: rect.bottom }
  const d1 = pointSign(current, lastPointer, topCorner)
  const d2 = pointSign(current, topCorner, bottomCorner)
  const d3 = pointSign(current, bottomCorner, lastPointer)
  const hasNeg = d1 < 0 || d2 < 0 || d3 < 0
  const hasPos = d1 > 0 || d2 > 0 || d3 > 0
  return !(hasNeg && hasPos)
}

function onSubTriggerEnter(event: MouseEvent) {
  lastPointer = { x: event.clientX, y: event.clientY }
  if (closeTimer !== undefined) {
    window.clearTimeout(closeTimer)
    closeTimer = undefined
  }
  openTimer = window.setTimeout(() => {
    submenuOpen.value = true
  }, OPEN_DELAY_MS)
}

function onOtherItemEnter(event: MouseEvent) {
  const current = { x: event.clientX, y: event.clientY }
  if (submenuOpen.value && isInsideSafeTriangle(current)) {
    lastPointer = current
    return
  }
  lastPointer = current
  if (openTimer !== undefined) window.clearTimeout(openTimer)
  closeTimer = window.setTimeout(() => {
    submenuOpen.value = false
  }, CLOSE_DELAY_MS)
}

function onMenuLeave() {
  clearTimers()
  closeTimer = window.setTimeout(() => {
    submenuOpen.value = false
  }, CLOSE_DELAY_MS)
}

function openProject(p: SidebarProject) {
  closeMenus()
  emit('closeMobile')
  void router.push({ name: 'interview', params: { mode: p.mode, id: p.id } })
}

function createNew() {
  closeMenus()
  emit('closeMobile')
  void router.push({ name: 'setup' })
}

function toggleMenu(p: SidebarProject, event: MouseEvent) {
  if (isMenuOpenFor(p)) {
    closeMenus()
    return
  }
  clearTimers()
  const btn = event.currentTarget as HTMLElement | null
  const rect = btn?.getBoundingClientRect()
  if (rect) {
    const top = Math.min(rect.bottom + 4, window.innerHeight - 220)
    const left = Math.min(Math.max(12, rect.left - 112), window.innerWidth - 320)
    menuPos.value = { top: Math.max(12, top), left: Math.max(12, left) }
  }
  activeMenuItem.value = p
  submenuOpen.value = false
}

async function startRename(p: SidebarProject) {
  closeMenus()
  editingKey.value = projectKey(p)
  editingValue.value = p.title
  await nextTick()
  const input = document.getElementById(`rename-${p.id}`) as HTMLInputElement | null
  input?.focus()
  input?.select()
}

function commitRename(p: SidebarProject) {
  if (editingKey.value !== projectKey(p)) return
  renameProject(p.mode, p.id, editingValue.value)
  editingKey.value = null
}

function cancelRename() {
  editingKey.value = null
}

function handlePin(p: SidebarProject) {
  togglePinProject(p.mode, p.id)
  closeMenus()
}

function handleResult(p: SidebarProject) {
  closeMenus()
  emit('closeMobile')
  void router.push({ name: 'result', params: { mode: p.mode, id: p.id } })
}

function handleReset(p: SidebarProject) {
  resetProjectSession(p.mode, p.id)
  closeMenus()
  emit('closeMobile')
  void router.push({ name: 'interview', params: { mode: p.mode, id: p.id } })
}

async function handleExport(p: SidebarProject) {
  closeMenus()
  try {
    if (p.mode === 'replay') {
      const file = getReplayExport(defaultReplayCase)
      await shareInterview(file)
      toastText.value = '已导出演示记录'
    } else if (p.mode === 'local') {
      const file = getLocalExport(p.id)
      await shareInterview(file)
      toastText.value = '已导出项目记录'
    } else {
      void router.push({ name: 'result', params: { mode: p.mode, id: p.id } })
    }
  } catch {
    toastText.value = '完成访谈后可导出'
  }
  window.setTimeout(() => { toastText.value = '' }, 2400)
}

function handleDelete(p: SidebarProject) {
  closeMenus()
  const wasActive = isActive(p)
  if (deleteProject(p.mode, p.id) && wasActive) {
    void router.push({ name: 'setup' })
  }
}

onUnmounted(clearTimers)
</script>

<template>
  <div
    v-if="mobileOpen"
    class="sidebar-backdrop"
    aria-hidden="true"
    @click="emit('closeMobile')"
  />

  <aside
    class="agent-sidebar"
    :class="{ 'is-mobile-open': mobileOpen }"
    aria-label="项目侧边栏"
    @click.self="closeMenus"
  >
    <div class="sidebar-head">
      <button type="button" class="brand-btn" @click="createNew">
        <AppIcon :icon="Users" />
        <span>智晤圆桌</span>
      </button>

      <div class="sidebar-head-actions">
        <button
          type="button"
          class="icon-btn"
          aria-label="搜索项目"
          :aria-pressed="showSearch"
          @click="showSearch = !showSearch"
        >
          <AppIcon :icon="Search" />
        </button>
        <button
          type="button"
          class="icon-btn desktop-only-btn"
          aria-label="收起侧边栏"
          @click="emit('toggleCollapse')"
        >
          <AppIcon :icon="Sidebar" />
        </button>
        <button
          v-if="mobileOpen"
          type="button"
          class="icon-btn mobile-only-btn"
          data-sidebar-close
          aria-label="关闭侧边栏"
          @click="emit('closeMobile')"
        >
          <AppIcon :icon="X" />
        </button>
      </div>
    </div>

    <div class="sidebar-primary">
      <button type="button" class="new-project-btn" @click="createNew">
        <AppIcon :icon="Plus" />
        <span>新建圆桌</span>
      </button>

      <div v-if="showSearch" class="sidebar-search">
        <input
          v-model="query"
          type="search"
          class="sidebar-search-input"
          placeholder="搜索圆桌项目…"
          aria-label="搜索圆桌项目"
        />
      </div>
    </div>

    <div class="sidebar-scroll">
      <section v-if="pinnedProjects.length" class="sidebar-group" aria-label="置顶项目">
        <div class="sidebar-group-title">置顶</div>
        <ul class="project-list">
          <li
            v-for="item in pinnedProjects"
            :key="projectKey(item)"
            class="project-row intent-zone"
            :class="{ 'is-active': isActive(item) }"
            :data-intent-active="isMenuOpenFor(item) || isActive(item)"
          >
            <input
              v-if="editingKey === projectKey(item)"
              :id="`rename-${item.id}`"
              v-model="editingValue"
              class="rename-input"
              @keydown.enter.prevent="commitRename(item)"
              @keydown.esc.prevent="cancelRename"
              @blur="commitRename(item)"
            />
            <template v-else>
              <button type="button" class="project-link" @click="openProject(item)">
                <AppIcon :icon="Pin" />
                <span class="project-title">{{ item.title }}</span>
                <span class="project-tag">{{ modeBadge(item.mode) }}</span>
              </button>
              <button
                type="button"
                class="icon-btn intent-reveal"
                :data-always-visible="isMenuOpenFor(item)"
                :aria-label="`操作 ${item.title}`"
                :aria-expanded="isMenuOpenFor(item)"
                @click.stop="toggleMenu(item, $event)"
              >
                <AppIcon :icon="MoreH" />
              </button>
            </template>
          </li>
        </ul>
      </section>

      <section class="sidebar-group" aria-label="圆桌项目">
        <div class="sidebar-group-title">项目</div>
        <ul v-if="regularProjects.length" class="project-list">
          <li
            v-for="item in regularProjects"
            :key="projectKey(item)"
            class="project-row intent-zone"
            :class="{ 'is-active': isActive(item) }"
            :data-intent-active="isMenuOpenFor(item) || isActive(item)"
          >
            <input
              v-if="editingKey === projectKey(item)"
              :id="`rename-${item.id}`"
              v-model="editingValue"
              class="rename-input"
              @keydown.enter.prevent="commitRename(item)"
              @keydown.esc.prevent="cancelRename"
              @blur="commitRename(item)"
            />
            <template v-else>
              <button type="button" class="project-link" @click="openProject(item)">
                <AppIcon :icon="Folder" />
                <span class="project-title">{{ item.title }}</span>
                <span class="project-tag">{{ modeBadge(item.mode) }}</span>
              </button>
              <button
                type="button"
                class="icon-btn intent-reveal"
                :data-always-visible="isMenuOpenFor(item)"
                :aria-label="`操作 ${item.title}`"
                :aria-expanded="isMenuOpenFor(item)"
                @click.stop="toggleMenu(item, $event)"
              >
                <AppIcon :icon="MoreH" />
              </button>
            </template>
          </li>
        </ul>
        <p v-else class="meta-text" style="padding: 8px 12px">无匹配项目</p>
      </section>
    </div>

    <div class="sidebar-foot">
      <span class="meta-text">{{ toastText || (liveBaseUrl ? '实时服务已接入' : '本地模拟与演示') }}</span>
    </div>
  </aside>

  <Teleport to="body">
    <div v-if="activeMenuItem" class="menu-click-guard" @click="closeMenus" />
    <div
      v-if="activeMenuItem"
      class="project-menu"
      :style="{ top: `${menuPos.top}px`, left: `${menuPos.left}px` }"
      role="menu"
      @mouseleave="onMenuLeave"
      @mousemove="(e) => { lastPointer = { x: e.clientX, y: e.clientY } }"
    >
      <div class="project-menu-col">
        <button type="button" class="menu-item-btn" role="menuitem" @mouseenter="onOtherItemEnter" @click="handlePin(activeMenuItem)">
          <span class="menu-item-label"><AppIcon :icon="Pin" /><span>{{ activeMenuItem.pinned ? '取消置顶' : '置顶' }}</span></span>
        </button>
        <button type="button" class="menu-item-btn" role="menuitem" @mouseenter="onOtherItemEnter" @click="startRename(activeMenuItem)">
          <span class="menu-item-label"><AppIcon :icon="Pen" /><span>重命名</span></span>
        </button>
        <button
          type="button"
          class="menu-item-btn"
          :class="{ 'is-active': submenuOpen }"
          role="menuitem"
          aria-haspopup="menu"
          :aria-expanded="submenuOpen"
          @mouseenter="onSubTriggerEnter"
          @click="submenuOpen = !submenuOpen"
        >
          <span class="menu-item-label"><AppIcon :icon="FileText" /><span>更多操作</span></span>
          <AppIcon :icon="AngleRight" />
        </button>
        <button
          v-if="!activeMenuItem.builtin"
          type="button"
          class="menu-item-btn menu-item-danger"
          role="menuitem"
          @mouseenter="onOtherItemEnter"
          @click="handleDelete(activeMenuItem)"
        >
          <span class="menu-item-label"><AppIcon :icon="Trash2" /><span>删除</span></span>
        </button>
      </div>
      <div v-if="submenuOpen" ref="submenuEl" class="project-menu-col" role="menu">
        <button type="button" class="menu-item-btn" role="menuitem" @click="handleResult(activeMenuItem)">
          <span class="menu-item-label"><AppIcon :icon="FileText" /><span>查看结果</span></span>
        </button>
        <button type="button" class="menu-item-btn" role="menuitem" @click="handleExport(activeMenuItem)">
          <span class="menu-item-label"><AppIcon :icon="Download" /><span>导出 JSON</span></span>
        </button>
        <button v-if="activeMenuItem.mode !== 'live'" type="button" class="menu-item-btn" role="menuitem" @click="handleReset(activeMenuItem)">
          <span class="menu-item-label"><AppIcon :icon="Refresh" /><span>重新开始</span></span>
        </button>
      </div>
    </div>
  </Teleport>
</template>
