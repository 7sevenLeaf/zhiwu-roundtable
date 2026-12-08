<script setup lang="ts">
import { computed, onUnmounted, ref } from 'vue'
import { Check, Plus, Search, X } from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import { TEACHER_FILTER_TAGS, type RankedTeacher, type TeacherFilterTag } from '../services/personas'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  teachers: RankedTeacher[]
  selectedRoleIds: string[]
}>()

const emit = defineEmits<{
  add: [role: RoleSnapshot]
  remove: [role: RoleSnapshot]
  dragState: [active: boolean]
}>()

const searchQuery = ref('')
const activeTag = ref<TeacherFilterTag>('全部')

const touchDragRole = ref<RoleSnapshot | null>(null)
const ghostPos = ref({ x: 0, y: 0 })
const pointerStart = ref({ x: 0, y: 0, pointerId: -1 })
let pendingRole: RoleSnapshot | null = null
let suppressNextClick = false

const filteredTeachers = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return props.teachers.filter((item) => {
    if (activeTag.value !== '全部' && !item.tags.includes(activeTag.value)) return false
    if (!q) return true
    const haystack = `${item.role.name} ${item.role.expertise} ${item.brief} ${item.tags.join(' ')}`.toLowerCase()
    return haystack.includes(q)
  })
})

function isSelected(id: string) {
  return props.selectedRoleIds.includes(id)
}

function shortName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function isOverDropZone(clientX: number, clientY: number) {
  const dropzone = document.querySelector('[data-roundtable-dropzone]')
  if (!dropzone) return false
  const rect = dropzone.getBoundingClientRect()
  return clientX >= rect.left && clientX <= rect.right && clientY >= rect.top && clientY <= rect.bottom
}

function onPointerDown(event: PointerEvent, role: RoleSnapshot) {
  if (event.pointerType === 'mouse' && event.button !== 0) return
  if (isSelected(role.id)) return
  pendingRole = role
  pointerStart.value = { x: event.clientX, y: event.clientY, pointerId: event.pointerId }
  window.addEventListener('pointermove', onWindowPointerMove, { passive: false })
  window.addEventListener('pointerup', onWindowPointerUp)
  window.addEventListener('pointercancel', onWindowPointerCancel)
}

function onWindowPointerMove(event: PointerEvent) {
  if (!pendingRole || event.pointerId !== pointerStart.value.pointerId) return
  const dx = event.clientX - pointerStart.value.x
  const dy = event.clientY - pointerStart.value.y

  if (!touchDragRole.value) {
    if (Math.abs(dx) > 12 && Math.abs(dx) > Math.abs(dy) * 1.15) {
      cleanupTouchDrag()
      return
    }
    if (dy > 14 && Math.abs(dy) >= Math.abs(dx)) {
      touchDragRole.value = pendingRole
      ghostPos.value = { x: event.clientX, y: event.clientY }
      suppressNextClick = true
      emit('dragState', true)
      event.preventDefault()
    }
    return
  }

  event.preventDefault()
  ghostPos.value = { x: event.clientX, y: event.clientY }
  emit('dragState', isOverDropZone(event.clientX, event.clientY))
}

function onWindowPointerUp(event: PointerEvent) {
  if (touchDragRole.value && isOverDropZone(event.clientX, event.clientY)) {
    emit('add', touchDragRole.value)
  }
  cleanupTouchDrag()
  if (suppressNextClick) {
    window.setTimeout(() => { suppressNextClick = false }, 80)
  }
}

function onWindowPointerCancel() {
  cleanupTouchDrag()
}

function cleanupTouchDrag() {
  pendingRole = null
  touchDragRole.value = null
  emit('dragState', false)
  window.removeEventListener('pointermove', onWindowPointerMove)
  window.removeEventListener('pointerup', onWindowPointerUp)
  window.removeEventListener('pointercancel', onWindowPointerCancel)
}

function onDragStart(event: DragEvent, role: RoleSnapshot) {
  if (isSelected(role.id)) {
    event.preventDefault()
    return
  }
  event.dataTransfer?.setData('application/x-roundtable-role', role.id)
  if (event.dataTransfer) event.dataTransfer.effectAllowed = 'copy'
  emit('dragState', true)
}

function onDragEnd() {
  emit('dragState', false)
}

function onCardClick(role: RoleSnapshot) {
  if (suppressNextClick) return
  if (isSelected(role.id)) emit('remove', role)
  else emit('add', role)
}

onUnmounted(cleanupTouchDrag)
</script>

<template>
  <section class="teacher-picker-strip liquid-glass-bar" aria-label="推荐老师画像列表">
    <div class="teacher-filter-row">
      <div class="teacher-search-box">
        <AppIcon :icon="Search" />
        <input
          v-model="searchQuery"
          type="search"
          class="teacher-search-input"
          placeholder="搜索老师方向"
          aria-label="搜索老师方向"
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

      <div class="teacher-tag-scroll" role="tablist" aria-label="老师检索标签">
        <button
          v-for="tag in TEACHER_FILTER_TAGS"
          :key="tag"
          type="button"
          role="tab"
          class="filter-tag-pill"
          :class="{ 'is-active': activeTag === tag }"
          :aria-selected="activeTag === tag"
          @click="activeTag = tag"
        >
          {{ tag }}
        </button>
      </div>
    </div>

    <div class="teacher-card-rail" role="list">
      <button
        v-for="item in filteredTeachers"
        :key="item.role.id"
        type="button"
        role="listitem"
        class="persona-card teacher-rail-card"
        :class="{ 'is-selected': isSelected(item.role.id), 'is-recommended': item.recommended }"
        :draggable="!isSelected(item.role.id)"
        @pointerdown="onPointerDown($event, item.role)"
        @dragstart="onDragStart($event, item.role)"
        @dragend="onDragEnd"
        @click="onCardClick(item.role)"
      >
        <div class="persona-card-top">
          <img
            v-if="avatarImage(item.role)"
            :src="avatarImage(item.role)"
            :alt="item.role.name"
            class="avatar-img avatar-sm"
          />
          <span v-else class="avatar-circle avatar-sm avatar-teacher-a">{{ shortName(item.role.name).slice(0, 1) }}</span>
          <div class="persona-card-head">
            <span class="persona-card-name">
              {{ shortName(item.role.name) }}
              <span v-if="item.recommended" class="recommend-dot" title="推荐" aria-label="推荐" />
            </span>
            <span class="persona-card-tag">{{ item.role.expertise }}</span>
          </div>
          <span class="teacher-card-action" :class="{ 'is-added': isSelected(item.role.id) }" aria-hidden="true">
            <AppIcon :icon="isSelected(item.role.id) ? Check : Plus" />
          </span>
        </div>
        <p class="persona-card-brief">{{ item.brief }}</p>
      </button>

      <p v-if="!filteredTeachers.length" class="teacher-empty-tip">暂无匹配老师</p>
    </div>

    <Teleport to="body">
      <div
        v-if="touchDragRole"
        class="role-drag-ghost"
        :style="{ left: `${ghostPos.x}px`, top: `${ghostPos.y}px` }"
        aria-hidden="true"
      >
        <img
          v-if="avatarImage(touchDragRole)"
          :src="avatarImage(touchDragRole)"
          :alt="touchDragRole.name"
          class="avatar-img avatar-xs"
        />
        <span>{{ shortName(touchDragRole.name) }}</span>
      </div>
    </Teleport>
  </section>
</template>
