<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import {
  Download,
  FileText,
  Folder,
  MoreH,
  Pen,
  Pin,
  Plus,
  Refresh,
  Search,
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
  closeMobile: []
}>()

const route = useRoute()
const router = useRouter()

const query = ref('')
const showSearch = ref(false)
const editingKey = ref<string | null>(null)
const editingValue = ref('')
const activeMenuItem = ref<SidebarProject | null>(null)
const actionSheet = ref<HTMLDialogElement | null>(null)
const toastText = ref('')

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

function modeBadge(mode: ProjectMode) {
  if (mode === 'replay') return '演示'
  if (mode === 'live') return '实时'
  return '模拟'
}

async function openActionSheet(p: SidebarProject) {
  activeMenuItem.value = p
  await nextTick()
  if (actionSheet.value && !actionSheet.value.open) {
    actionSheet.value.showModal()
  }
}

function closeActionSheet() {
  if (actionSheet.value?.open) actionSheet.value.close()
  activeMenuItem.value = null
}

function openProject(p: SidebarProject) {
  closeActionSheet()
  emit('closeMobile')
  void router.push({ name: 'interview', params: { mode: p.mode, id: p.id } })
}

function createNew() {
  closeActionSheet()
  emit('closeMobile')
  void router.push({ name: 'setup' })
}

async function startRename(p: SidebarProject) {
  closeActionSheet()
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
  closeActionSheet()
}

function handleResult(p: SidebarProject) {
  closeActionSheet()
  emit('closeMobile')
  void router.push({ name: 'result', params: { mode: p.mode, id: p.id } })
}

function handleReset(p: SidebarProject) {
  resetProjectSession(p.mode, p.id)
  closeActionSheet()
  emit('closeMobile')
  void router.push({ name: 'interview', params: { mode: p.mode, id: p.id } })
}

async function handleExport(p: SidebarProject) {
  closeActionSheet()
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
      emit('closeMobile')
      void router.push({ name: 'result', params: { mode: p.mode, id: p.id } })
    }
  } catch {
    toastText.value = '完成访谈后可导出'
  }
  window.setTimeout(() => { toastText.value = '' }, 2400)
}

function handleDelete(p: SidebarProject) {
  closeActionSheet()
  const wasActive = isActive(p)
  if (deleteProject(p.mode, p.id) && wasActive) {
    emit('closeMobile')
    void router.push({ name: 'setup' })
  }
}
</script>

<template>
  <Transition name="drawer-fade">
    <div
      v-if="mobileOpen"
      class="sidebar-backdrop"
      aria-hidden="true"
      @click="emit('closeMobile')"
    />
  </Transition>

  <aside
    class="agent-sidebar"
    :class="{ 'is-open': mobileOpen }"
    :inert="!mobileOpen"
    aria-label="圆桌项目抽屉"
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
          v-if="mobileOpen"
          type="button"
          class="icon-btn"
          data-sidebar-close
          aria-label="关闭项目抽屉"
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
            class="project-row"
            :class="{ 'is-active': isActive(item) }"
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
                class="icon-btn"
                :aria-label="`操作 ${item.title}`"
                @click.stop="openActionSheet(item)"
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
            class="project-row"
            :class="{ 'is-active': isActive(item) }"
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
                class="icon-btn"
                :aria-label="`操作 ${item.title}`"
                @click.stop="openActionSheet(item)"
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

  <dialog ref="actionSheet" class="mobile-action-sheet" aria-label="项目操作" @click.self="closeActionSheet" @close="activeMenuItem = null">
    <div v-if="activeMenuItem" class="sheet-body">
      <div class="sheet-header">
        <span class="sheet-title">{{ activeMenuItem.title }}</span>
      </div>
      <div class="sheet-actions">
        <button type="button" class="sheet-btn" @click="handlePin(activeMenuItem)">
          <AppIcon :icon="Pin" />
          <span>{{ activeMenuItem.pinned ? '取消置顶' : '置顶项目' }}</span>
        </button>
        <button type="button" class="sheet-btn" @click="startRename(activeMenuItem)">
          <AppIcon :icon="Pen" />
          <span>重命名</span>
        </button>
        <button type="button" class="sheet-btn" @click="handleResult(activeMenuItem)">
          <AppIcon :icon="FileText" />
          <span>查看结果</span>
        </button>
        <button type="button" class="sheet-btn" @click="handleExport(activeMenuItem)">
          <AppIcon :icon="Download" />
          <span>导出 JSON</span>
        </button>
        <button v-if="activeMenuItem.mode !== 'live'" type="button" class="sheet-btn" @click="handleReset(activeMenuItem)">
          <AppIcon :icon="Refresh" />
          <span>重新开始</span>
        </button>
        <button v-if="!activeMenuItem.builtin" type="button" class="sheet-btn sheet-btn-danger" @click="handleDelete(activeMenuItem)">
          <AppIcon :icon="Trash2" />
          <span>删除项目</span>
        </button>
      </div>
      <button type="button" class="btn btn-secondary btn-block" @click="closeActionSheet">取消</button>
    </div>
  </dialog>
</template>
