<script setup lang="ts">
import { reducedMotion } from '../services/motion'
import { computed, onUnmounted, ref, watch } from 'vue'
import { Stop, VolumeUp } from 'reicon-vue'
import { studentPersonaAvatar } from '../services/avatars'
import type { StudentPersona } from '../services/personas'
import { stopSpeech, toggleSpeak, ttsState } from '../services/tts'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  personas: StudentPersona[]
  activeId: string
  similarityMap?: Record<string, number>
  matchReasonsMap?: Record<string, string[]>
}>()

const emit = defineEmits<{
  select: [persona: StudentPersona]
  confirm: [persona: StudentPersona]
}>()

// Pair into 2-column rows so each row expands horizontally when a card is clicked
const rows = computed(() => {
  const result: { items: { persona: StudentPersona; index: number }[]; hasActive: boolean }[] = []
  for (let i = 0; i < props.personas.length; i += 2) {
    const slice = props.personas.slice(i, i + 2).map((persona, offset) => ({
      persona,
      index: i + offset,
    }))
    result.push({
      items: slice,
      hasActive: slice.some((entry) => entry.persona.id === props.activeId),
    })
  }
  return result
})

const list = ref<HTMLElement>()
watch(() => props.activeId, (id) => {
  if (!id || !list.value || !window.matchMedia('(max-width: 480px)').matches) return
  const row = list.value.querySelector<HTMLElement>('.cc-row.has-active')
  if (row) {
    list.value.scrollBy({
      top: row.getBoundingClientRect().top - list.value.getBoundingClientRect().top,
      behavior: reducedMotion.matches ? 'instant' : 'smooth',
    })
  }
}, { flush: 'post' })

function gradeChar(grade: number) {
  return ['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, grade - 1))] ?? String(grade)
}

function topReason(persona: StudentPersona): string {
  const custom = props.matchReasonsMap?.[persona.id]
  if (custom?.length) return custom[0]
  return persona.selfIntro || persona.background
}

function speakKeyFor(persona: StudentPersona) {
  return `stu-intro:${persona.id}`
}

function isSpeaking(persona: StudentPersona) {
  return ttsState.speakingKey === speakKeyFor(persona)
}

function handleSpeak(persona: StudentPersona) {
  toggleSpeak(speakKeyFor(persona), persona.selfIntro || persona.background, 'stu-default', persona.name)
}

onUnmounted(() => {
  if (ttsState.speakingKey?.startsWith('stu-intro:')) stopSpeech()
})
</script>

<template>
  <div ref="list" class="cc-rows-2col" role="listbox" aria-label="学生画像两列展开列表">
    <div
      v-for="(row, rowIdx) in rows"
      :key="rowIdx"
      class="cc-row"
      :class="{ 'has-active': row.hasActive }"
    >
      <div
        v-for="{ persona, index } in row.items"
        :key="persona.id"
        role="option"
        :aria-selected="activeId === persona.id"
        class="cc-row-card"
        :class="{
          active: activeId === persona.id,
          collapsed: row.hasActive && activeId !== persona.id,
        }"
        tabindex="0"
        @click="emit('select', persona)"
        @keydown.enter.prevent="emit('select', persona)"
      >
        <div
          class="cc-img"
          :style="{ backgroundImage: `url('${studentPersonaAvatar(index)}')` }"
        />

        <!-- Collapsed sibling vertical wordmark -->
        <div class="cc-v-title">{{ persona.name }}</div>

        <!-- Compact 2-col preview (when row has no active card) -->
        <div class="cc-compact-overlay">
          <div class="cc-compact-top">
            <span class="cc-idx">{{ String(index + 1).padStart(2, '0') }}</span>
            <span v-if="similarityMap?.[persona.id] !== undefined" class="cc-sim-badge">
              {{ similarityMap[persona.id] }}%
            </span>
          </div>
          <div class="cc-compact-foot">
            <span class="cc-compact-name">{{ persona.name }}</span>
            <span class="cc-compact-tag">{{ persona.shortTag }}</span>
          </div>
        </div>

        <!-- Full horizontal expanded details -->
        <div class="cc-content">
          <div class="cc-head-row">
            <span class="cc-idx">{{ String(index + 1).padStart(2, '0') }} / {{ String(personas.length).padStart(2, '0') }}</span>
            <span v-if="similarityMap?.[persona.id] !== undefined" class="cc-sim-badge">
              匹配 {{ similarityMap[persona.id] }}% · {{ persona.major }}
            </span>
            <span v-else class="cc-badge">{{ persona.major }} · 大{{ gradeChar(persona.grade) }}</span>
          </div>

          <div class="cc-detail-body">
            <div class="cc-title">{{ persona.name }}</div>
            <p class="cc-desc">{{ topReason(persona) }}</p>
            <p class="cc-confusion">{{ persona.confusion }}</p>
          </div>

          <div class="cc-meta">
            <span class="cc-hours">每周 {{ persona.weeklyHours }}h</span>
            <div class="cc-meta-actions">
              <button
                v-if="ttsState.supported"
                type="button"
                class="cc-tts-btn"
                :class="{ 'is-speaking': isSpeaking(persona) }"
                :tabindex="activeId === persona.id ? 0 : -1"
                :aria-label="isSpeaking(persona) ? '停止朗读自述' : `试听${persona.name}自述`"
                @click.stop="handleSpeak(persona)"
              >
                <AppIcon :icon="isSpeaking(persona) ? Stop : VolumeUp" />
              </button>
              <button
                type="button"
                class="cc-cta"
                :tabindex="activeId === persona.id ? 0 : -1"
                @click.stop="emit('confirm', persona)"
              >
                <span>确认画像</span>
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <path d="M7 17 17 7M8 7h9v9" />
                </svg>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
