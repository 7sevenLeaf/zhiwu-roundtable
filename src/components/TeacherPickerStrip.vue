<script setup lang="ts">
import { vPress, vReveal } from '../services/motion'
import { computed, onUnmounted, ref, watch } from 'vue'
import { ArrowLeft, ArrowRight, Check, Plus, Search, Stop, VolumeUp, X } from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import { TEACHER_FILTER_TAGS, type RankedTeacher } from '../services/personas'
import { stopSpeech, toggleSpeak, ttsState } from '../services/tts'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  teachers: RankedTeacher[]
  selectedRoleIds: string[]
}>()

const emit = defineEmits<{
  add: [role: RoleSnapshot]
  remove: [role: RoleSnapshot]
  dragState: [dragging: boolean]
}>()

const searchQuery = ref('')
const activeTag = ref<string>('全部')
const activeIndex = ref(0)

const filteredTeachers = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return props.teachers.filter((item) => {
    if (activeTag.value !== '全部' && !item.tags.includes(activeTag.value)) return false
    if (!q) return true
    const haystack = `${item.role.name} ${item.role.expertise} ${item.brief} ${item.selfIntro} ${item.tags.join(' ')}`.toLowerCase()
    return haystack.includes(q)
  })
})

watch(filteredTeachers, (list) => {
  if (!list.length) activeIndex.value = 0
  else if (activeIndex.value >= list.length) activeIndex.value = 0
})

const activeItem = computed(() => filteredTeachers.value[activeIndex.value])

function isSelected(id: string) {
  return props.selectedRoleIds.includes(id)
}

function shortName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function handlePrev() {
  const len = filteredTeachers.value.length
  if (!len) return
  activeIndex.value = (activeIndex.value - 1 + len) % len
}

function handleNext() {
  const len = filteredTeachers.value.length
  if (!len) return
  activeIndex.value = (activeIndex.value + 1) % len
}

function cardTransformStyle(index: number) {
  const len = filteredTeachers.value.length
  const isActive = index === activeIndex.value
  const isLeft = len > 1 && index === (activeIndex.value - 1 + len) % len
  const isRight = len > 1 && index === (activeIndex.value + 1) % len
  if (isActive) {
    return {
      zIndex: 3,
      opacity: 1,
      transform: 'translate3d(0, 0, 0) scale(1) rotateY(0deg)',
    }
  }
  if (isLeft) {
    return {
      zIndex: 2,
      opacity: 0.9,
      transform: 'translate3d(-24%, 6px, 0) scale(0.84) rotateY(14deg)',
    }
  }
  if (isRight) {
    return {
      zIndex: 2,
      opacity: 0.9,
      transform: 'translate3d(24%, 6px, 0) scale(0.84) rotateY(-14deg)',
    }
  }
  return {
    zIndex: 1,
    opacity: 0,
    pointerEvents: 'none' as const,
    transform: 'translate3d(0, 12px, 0) scale(0.76)',
  }
}

function isPreviewSpeaking(roleId: string) {
  return ttsState.speakingKey === `teacher-intro:${roleId}`
}

function handlePreviewVoice(item: RankedTeacher) {
  toggleSpeak(
    `teacher-intro:${item.role.id}`,
    item.selfIntro || item.brief,
    item.role.id,
    item.role.name,
  )
}

const touchDragRole = ref<RoleSnapshot | null>(null)
const ghostPos = ref({ x: 0, y: 0 })
let dragStart = { x: 0, y: 0 }
let pendingDragRole: RoleSnapshot | null = null
let draggingActive = false
let suppressNextClick = false

function onCardPointerDown(event: PointerEvent, index: number, role: RoleSnapshot) {
  if (index !== activeIndex.value) return
  if (event.button !== 0 && event.pointerType === 'mouse') return
  dragStart = { x: event.clientX, y: event.clientY }
  pendingDragRole = role
  draggingActive = false
  window.addEventListener('pointermove', onWindowPointerMove)
  window.addEventListener('pointerup', onWindowPointerUp)
  window.addEventListener('pointercancel', onWindowPointerCancel)
}

function onWindowPointerMove(event: PointerEvent) {
  if (!pendingDragRole) return
  const dx = event.clientX - dragStart.x
  const dy = event.clientY - dragStart.y
  if (!draggingActive && dy > 16 && Math.abs(dy) > Math.abs(dx)) {
    draggingActive = true
    touchDragRole.value = pendingDragRole
    emit('dragState', true)
  }
  if (draggingActive) {
    ghostPos.value = { x: event.clientX, y: event.clientY }
  }
}

function onWindowPointerUp(event: PointerEvent) {
  const role = pendingDragRole
  const wasDragging = draggingActive
  const dx = event.clientX - dragStart.x
  const dy = event.clientY - dragStart.y
  cleanupTouchDrag()

  if (wasDragging && role) {
    suppressNextClick = true
    window.setTimeout(() => { suppressNextClick = false }, 220)
    const dropzone = document.querySelector('[data-roundtable-dropzone]')
    if (dropzone) {
      const rect = dropzone.getBoundingClientRect()
      if (
        event.clientX >= rect.left &&
        event.clientX <= rect.right &&
        event.clientY >= rect.top &&
        event.clientY <= rect.bottom
      ) {
        emit('add', role)
      }
    }
    return
  }

  if (Math.abs(dx) > 36 && Math.abs(dx) > Math.abs(dy) * 1.2) {
    suppressNextClick = true
    window.setTimeout(() => { suppressNextClick = false }, 220)
    if (dx < 0) handleNext()
    else handlePrev()
  }
}

function onWindowPointerCancel() {
  cleanupTouchDrag()
}

function cleanupTouchDrag() {
  const wasDragging = draggingActive
  pendingDragRole = null
  draggingActive = false
  touchDragRole.value = null
  if (wasDragging) emit('dragState', false)
  window.removeEventListener('pointermove', onWindowPointerMove)
  window.removeEventListener('pointerup', onWindowPointerUp)
  window.removeEventListener('pointercancel', onWindowPointerCancel)
}

function onDeckCardClick(index: number, role: RoleSnapshot) {
  if (suppressNextClick) return
  if (index !== activeIndex.value) {
    activeIndex.value = index
    return
  }
  toggleTeacher(role)
}

function toggleTeacher(role: RoleSnapshot) {
  if (isSelected(role.id)) emit('remove', role)
  else emit('add', role)
}

onUnmounted(() => {
  cleanupTouchDrag()
  if (ttsState.speakingKey?.startsWith('teacher-intro:')) stopSpeech()
})
</script>

<template>
  <section class="teacher-circular-overlay liquid-glass-sheet" aria-label="推荐老师画像列表">
    <div class="teacher-filter-row">
      <div class="teacher-search-box liquid-glass-pill">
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

    <div v-if="activeItem" class="ct-stage-grid">
      <div class="ct-image-deck" role="list" aria-label="老师卡片堆叠">
        <button
          v-for="(item, index) in filteredTeachers"
          :key="item.role.id"
          type="button"
          role="listitem"
          class="ct-card-photo"
          :class="{
            'is-active': index === activeIndex,
            'is-seated': isSelected(item.role.id),
            'is-recommended': item.recommended,
          }"
          :style="cardTransformStyle(index)"
          :aria-label="`${shortName(item.role.name)} · ${item.role.expertise}`"
          @pointerdown="onCardPointerDown($event, index, item.role)"
          @click="onDeckCardClick(index, item.role)"
        >
          <img
            v-if="avatarImage(item.role)"
            :src="avatarImage(item.role)"
            :alt="item.role.name"
            class="ct-photo-img"
          />
          <span v-else class="ct-photo-fallback">{{ shortName(item.role.name).slice(0, 1) }}</span>

          <span v-if="isSelected(item.role.id)" class="ct-seated-badge" aria-label="已入座">
            <AppIcon :icon="Check" />
          </span>
        </button>
      </div>

      <div class="ct-info-col">
        <div v-reveal="activeItem.role.id" class="ct-copy">
          <div class="ct-name-row">
            <span class="ct-name">{{ shortName(activeItem.role.name) }}</span>
            <span v-if="activeItem.matchPercent" class="ct-match-pill">{{ activeItem.matchPercent }}%</span>
            <span v-if="activeItem.recommended" class="recommend-dot" title="推荐" aria-label="推荐" />
            <button
              v-if="ttsState.supported"
              type="button"
              class="ct-voice-btn"
              :class="{ 'is-speaking': isPreviewSpeaking(activeItem.role.id) }"
              :aria-label="isPreviewSpeaking(activeItem.role.id) ? '停止试听' : `试听${shortName(activeItem.role.name)}声线`"
              @click="handlePreviewVoice(activeItem)"
            >
              <AppIcon :icon="isPreviewSpeaking(activeItem.role.id) ? Stop : VolumeUp" />
            </button>
          </div>
          <h3 class="ct-designation ct-flow-shimmer">{{ activeItem.role.expertise }}</h3>
          <p class="ct-quote">{{ activeItem.matchReasons[0] || activeItem.selfIntro || activeItem.brief }}</p>
        </div>

        <div class="ct-controls-row">
          <div class="ct-arrow-group">
            <button
              type="button"
              class="ct-arrow-btn"
              aria-label="上一位老师"
              @click="handlePrev"
            >
              <AppIcon :icon="ArrowLeft" />
            </button>
            <button
              type="button"
              class="ct-arrow-btn"
              aria-label="下一位老师"
              @click="handleNext"
            >
              <AppIcon :icon="ArrowRight" />
            </button>
          </div>

          <button
            type="button"
            v-press
            class="ct-seat-btn"
            :class="{ 'is-seated': isSelected(activeItem.role.id) }"
            @click="toggleTeacher(activeItem.role)"
          >
            <AppIcon :icon="isSelected(activeItem.role.id) ? Check : Plus" />
            <span>{{ isSelected(activeItem.role.id) ? '已入座' : '入座' }}</span>
          </button>
        </div>
      </div>
    </div>

    <p v-else class="teacher-empty-tip">暂无匹配老师</p>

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
