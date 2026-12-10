<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { ArrowLeft, ArrowRight, Check, Plus, Search, X } from 'reicon-vue'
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
const activeIndex = ref(0)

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

watch(filteredTeachers, (list) => {
  if (activeIndex.value >= list.length) activeIndex.value = 0
})

const activeItem = computed(() => filteredTeachers.value[activeIndex.value] ?? null)

function isSelected(id: string) {
  return props.selectedRoleIds.includes(id)
}

function shortName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function splitFlowTokens(text: string): string[] {
  // Split into 2-char Chinese/word chunks for fluid staggered blur-flow animation
  const tokens: string[] = []
  const chars = Array.from(text)
  for (let i = 0; i < chars.length; i += 2) {
    tokens.push(chars.slice(i, i + 2).join(''))
  }
  return tokens
}

function handlePrev() {
  const len = filteredTeachers.value.length
  if (len <= 1) return
  activeIndex.value = (activeIndex.value - 1 + len) % len
}

function handleNext() {
  const len = filteredTeachers.value.length
  if (len <= 1) return
  activeIndex.value = (activeIndex.value + 1) % len
}

function cardTransformStyle(index: number) {
  const len = filteredTeachers.value.length
  if (len === 0) return {}

  // Compute signed circular offset relative to activeIndex so ALL cards render in the 3D stack
  let d = (index - activeIndex.value + len) % len
  if (d > len / 2) d -= len

  if (d === 0) {
    return {
      zIndex: len + 4,
      opacity: 1,
      pointerEvents: 'auto' as const,
      transform: 'translateX(0px) translateY(0px) scale(1) rotateY(0deg) rotateZ(0deg)',
    }
  }

  const absD = Math.abs(d)
  const sign = d < 0 ? -1 : 1
  // Compact fan so stacked cards show the real count without overlapping the right-hand text
  const tx = sign > 0
    ? Math.min(24, 8 + (absD - 1) * 4.8)
    : -Math.min(28, 10 + (absD - 1) * 5.2)
  const ty = -Math.min(20, 7 + (absD - 1) * 3.8)
  const scale = Math.max(0.72, 0.89 - (absD - 1) * 0.048)
  const rotY = -sign * Math.min(18, 10 + (absD - 1) * 2.8)
  const rotZ = sign * Math.min(6, 2.2 + (absD - 1) * 1.2)
  const opacity = Math.max(0.56, 0.94 - (absD - 1) * 0.1)

  return {
    zIndex: Math.max(1, len + 4 - absD),
    opacity,
    pointerEvents: 'auto' as const,
    transform: `translateX(${tx}px) translateY(${ty}px) scale(${scale}) rotateY(${rotY}deg) rotateZ(${rotZ}deg)`,
  }
}

function isOverDropZone(clientX: number, clientY: number) {
  const dropzone = document.querySelector('[data-roundtable-dropzone]')
  if (!dropzone) return false
  const rect = dropzone.getBoundingClientRect()
  return clientX >= rect.left && clientX <= rect.right && clientY >= rect.top + 140 && clientY <= rect.bottom
}

function onCardPointerDown(event: PointerEvent, index: number, role: RoleSnapshot) {
  if (index !== activeIndex.value) return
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
    if (Math.abs(dx) > 16 && Math.abs(dx) > Math.abs(dy) * 1.2) {
      cleanupTouchDrag()
      if (dx < 0) handleNext()
      else handlePrev()
      suppressNextClick = true
      window.setTimeout(() => { suppressNextClick = false }, 80)
      return
    }
    if (dy > 16 && Math.abs(dy) >= Math.abs(dx)) {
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

onUnmounted(cleanupTouchDrag)
</script>

<template>
  <section class="teacher-circular-overlay" aria-label="推荐老师画像列表">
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
        <Transition name="ct-blur-swap" mode="out-in">
          <div :key="activeItem.role.id" class="ct-copy">
            <div class="ct-name-row">
              <span class="ct-name">{{ shortName(activeItem.role.name) }}</span>
              <span v-if="activeItem.recommended" class="recommend-dot" title="推荐" aria-label="推荐" />
            </div>
            <h3 class="ct-designation ct-flow-shimmer">{{ activeItem.role.expertise }}</h3>
            <p class="ct-quote">
              <span
                v-for="(tok, idx) in splitFlowTokens(activeItem.brief)"
                :key="idx"
                class="ct-flow-token"
                :style="{ animationDelay: `${40 + idx * 22}ms` }"
              >{{ tok }}</span>
            </p>
          </div>
        </Transition>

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
