<script setup lang="ts">
import { vPress, vReveal } from '../services/motion'
import { computed, onUnmounted, ref, watch } from 'vue'
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Plus,
  Search,
  ShieldCheck,
  Sparkles,
  Stop,
  VolumeUp,
  X,
} from 'reicon-vue'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import { TEACHER_FILTER_TAGS, type RankedTeacher, type TeacherFilterTag } from '../services/personas'
import { getRoleTheme } from '../services/roleTheme'
import { previewRoleVoice, stopSpeech, ttsState } from '../services/tts'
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

const stripEl = ref<HTMLElement | null>(null)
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
    const haystack = [
      item.role.name,
      item.role.expertise,
      item.brief,
      item.stanceTag,
      item.selfIntro,
      item.tags.join(' '),
      item.matchReasons.join(' '),
    ]
      .join(' ')
      .toLowerCase()
    return haystack.includes(q)
  })
})

watch(filteredTeachers, (list) => {
  if (activeIndex.value >= list.length) activeIndex.value = 0
})

const activeItem = computed(() => filteredTeachers.value[activeIndex.value] ?? null)

const activeTheme = computed(() => {
  const item = activeItem.value
  if (!item) return null
  return getRoleTheme(item.role.id, item.role.name, item.role.expertise)
})

function isSelected(id: string) {
  return props.selectedRoleIds.includes(id)
}

function shortName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function isPreviewSpeaking(roleId: string): boolean {
  return ttsState.speakingKey === `preview:${roleId}`
}

function handlePreviewVoice(item: RankedTeacher) {
  previewRoleVoice(item.role.id, item.role.name, item.selfIntro)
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

function cardTransformStyle(index: number, item: RankedTeacher) {
  const len = filteredTeachers.value.length
  if (len === 0) return {}

  let d = (index - activeIndex.value + len) % len
  if (d > len / 2) d -= len

  if (d === 0) {
    return {
      zIndex: len + 4,
      opacity: 1,
      pointerEvents: 'auto' as const,
      borderColor: item.accent,
      transform: 'translateX(0px) translateY(0px) scale(1) rotateY(0deg) rotateZ(0deg)',
    }
  }

  const absD = Math.abs(d)
  const sign = d < 0 ? -1 : 1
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
  const stripBottom = stripEl.value ? stripEl.value.getBoundingClientRect().bottom - 10 : rect.top + 140
  const minY = Math.max(rect.top + 80, Math.min(stripBottom, rect.bottom - 70))
  return clientX >= rect.left && clientX <= rect.right && clientY >= minY && clientY <= rect.bottom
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
  emit('dragState', true)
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

onUnmounted(() => {
  cleanupTouchDrag()
  if (ttsState.speakingKey?.startsWith('preview:')) {
    stopSpeech()
  }
})
</script>

<template>
  <section ref="stripEl" class="teacher-circular-overlay liquid-glass-sheet sp-teacher-strip" aria-label="智能推荐导师列表">
    <div class="teacher-filter-row">
      <div class="teacher-search-box liquid-glass-pill">
        <AppIcon :icon="Search" />
        <input
          v-model="searchQuery"
          type="search"
          class="teacher-search-input"
          placeholder="搜索导师姓名、专长或立场"
          aria-label="搜索导师姓名、专长或立场"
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

      <div class="teacher-tag-scroll" role="tablist" aria-label="导师方向筛选">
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

    <div v-if="activeItem && activeTheme" class="ct-stage-grid sp-teacher-grid">
      <div class="ct-image-deck sp-teacher-deck" role="list" aria-label="导师卡片堆叠">
        <button
          v-for="(item, index) in filteredTeachers"
          :key="item.role.id"
          type="button"
          role="listitem"
          class="ct-card-photo sp-teacher-photo"
          :class="{
            'is-active': index === activeIndex,
            'is-seated': isSelected(item.role.id),
            'is-recommended': item.recommended,
          }"
          :style="cardTransformStyle(index, item)"
          :aria-label="`${shortName(item.role.name)} · ${item.role.expertise} · 匹配 ${item.matchPercent}%`"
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

          <span
            v-if="isSelected(item.role.id)"
            class="ct-seated-badge"
            :style="{ background: item.accent }"
            aria-label="已入座"
          >
            <AppIcon :icon="Check" />
          </span>
          <span
            v-else-if="index === activeIndex"
            class="sp-photo-match-pill"
            :style="{ background: item.accent }"
          >
            {{ item.matchPercent }}%
          </span>
        </button>
      </div>

      <div class="ct-info-col sp-teacher-info">
        <Transition name="ct-blur-swap" mode="out-in">
          <div :key="activeItem.role.id" class="sp-teacher-copy">
            <div class="sp-teacher-badges-row">
              <span class="sp-teacher-name">{{ shortName(activeItem.role.name) }}</span>
              <span
                class="sp-match-pill"
                :class="{ 'is-top': activeItem.recommended }"
                :style="{
                  '--role-accent': activeItem.accent,
                  borderColor: activeTheme.border,
                }"
              >
                <AppIcon v-if="activeItem.recommended" :icon="Sparkles" />
                <span>匹配 {{ activeItem.matchPercent }}%</span>
              </span>
              <span
                class="sp-stance-pill"
                :style="{
                  color: activeItem.accent,
                  borderColor: activeTheme.border,
                  background: `color-mix(in srgb, ${activeItem.accent} 12%, transparent)`,
                }"
              >
                {{ activeItem.stanceTag }}
              </span>
            </div>

            <div class="sp-teacher-title-row">
              <h3 class="sp-teacher-expertise">{{ activeItem.role.expertise }}</h3>
              <button
                v-if="ttsState.supported"
                type="button"
                class="sp-voice-preview-btn"
                :class="{ 'is-speaking': isPreviewSpeaking(activeItem.role.id) }"
                :style="{ '--role-accent': activeItem.accent }"
                :aria-label="isPreviewSpeaking(activeItem.role.id) ? '停止试听声线' : `听${shortName(activeItem.role.name)}声线与自述`"
                @click="handlePreviewVoice(activeItem)"
              >
                <AppIcon :icon="isPreviewSpeaking(activeItem.role.id) ? Stop : VolumeUp" />
                <span>{{ isPreviewSpeaking(activeItem.role.id) ? '播报中' : `听 TA 声线 · ${activeTheme.voiceProfile.toneLabel}` }}</span>
                <span v-if="isPreviewSpeaking(activeItem.role.id)" class="sp-voice-wave" aria-hidden="true">
                  <i /><i /><i />
                </span>
              </button>
            </div>

            <!-- First-Person Teacher Self-Introduction -->
            <p
              class="sp-teacher-self-intro"
              :style="{ borderLeftColor: activeItem.accent }"
            >
              「{{ activeItem.selfIntro }}」
            </p>

            <!-- Human-Readable Recommendation Reasons -->
            <ul v-if="activeItem.matchReasons.length" class="sp-teacher-reasons">
              <li v-for="(reason, rIdx) in activeItem.matchReasons.slice(0, 2)" :key="rIdx">
                <span class="sp-reason-dot" :style="{ background: activeItem.accent }" aria-hidden="true" />
                <span>{{ reason }}</span>
              </li>
            </ul>

            <!-- Role Boundary / Avoid Tip -->
            <p class="sp-teacher-boundary">
              <AppIcon :icon="ShieldCheck" />
              <span>边界提示：{{ activeTheme.avoid || activeItem.role.knowledgeBoundary }}</span>
            </p>
          </div>
        </Transition>

        <div class="ct-controls-row sp-teacher-controls">
          <div class="sp-controls-left">
            <div class="ct-arrow-group">
              <button
                type="button"
                class="ct-arrow-btn"
                aria-label="上一位导师"
                @click="handlePrev"
              >
                <AppIcon :icon="ArrowLeft" />
              </button>
              <button
                type="button"
                class="ct-arrow-btn"
                aria-label="下一位导师"
                @click="handleNext"
              >
                <AppIcon :icon="ArrowRight" />
              </button>
            </div>
            <span class="sp-deck-counter">{{ activeIndex + 1 }} / {{ filteredTeachers.length }}</span>
            <span class="sp-drag-hint">可向下拖入圆桌</span>
          </div>

          <button
            type="button"
            class="ct-seat-btn sp-seat-action-btn"
            :class="{ 'is-seated': isSelected(activeItem.role.id) }"
            :style="isSelected(activeItem.role.id) ? { background: activeItem.accent, borderColor: activeItem.accent } : undefined"
            @click="toggleTeacher(activeItem.role)"
          >
            <AppIcon :icon="isSelected(activeItem.role.id) ? Check : Plus" />
            <span>{{ isSelected(activeItem.role.id) ? '已入席' : '邀请入席' }}</span>
          </button>
        </div>
      </div>
    </div>

    <p v-else class="teacher-empty-tip">暂无符合筛选条件的导师</p>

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
        <span>拖入圆桌 · {{ shortName(touchDragRole.name) }}</span>
      </div>
    </Teleport>
  </section>
</template>
