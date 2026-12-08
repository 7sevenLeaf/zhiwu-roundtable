<script setup lang="ts">
import { computed } from 'vue'
import studentAvatar from '../assets/avatars/student.png'
import type { StudentPersona } from '../services/personas'

const props = defineProps<{
  personas: StudentPersona[]
  activeId: string
}>()

const emit = defineEmits<{
  select: [persona: StudentPersona]
  confirm: [persona: StudentPersona]
}>()

const items = computed(() => props.personas.slice(0, 5))

const toneFilters = [
  'hue-rotate(0deg) saturate(1.04)',
  'hue-rotate(-14deg) saturate(0.95)',
  'hue-rotate(16deg) saturate(1.06)',
  'hue-rotate(-26deg) saturate(0.9)',
  'hue-rotate(28deg) saturate(0.96)',
]

function gradeChar(grade: number) {
  return ['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, grade - 1))] ?? String(grade)
}
</script>

<template>
  <div class="cc-cards" role="listbox" aria-label="学生画像手风琴列表">
    <div
      v-for="(persona, index) in items"
      :key="persona.id"
      role="option"
      :aria-selected="activeId === persona.id"
      class="cc-card"
      :class="{ active: activeId === persona.id }"
      tabindex="0"
      @click="emit('select', persona)"
      @keydown.enter.prevent="emit('select', persona)"
    >
      <div
        class="cc-img"
        :style="{
          backgroundImage: `url('${studentAvatar}')`,
          '--cc-tone': toneFilters[index % toneFilters.length],
        }"
      />

      <div class="cc-v-title">{{ persona.name }}</div>

      <div class="cc-content">
        <div class="cc-head-row">
          <span class="cc-idx">{{ String(index + 1).padStart(2, '0') }} / {{ String(items.length).padStart(2, '0') }}</span>
          <span class="cc-badge">{{ persona.major }} · 大{{ gradeChar(persona.grade) }}</span>
        </div>

        <div class="cc-detail-body">
          <div class="cc-title">{{ persona.name }}</div>
          <p class="cc-desc">{{ persona.background }}</p>
          <p class="cc-confusion">{{ persona.confusion }}</p>
        </div>

        <div class="cc-meta">
          <span class="cc-hours">每周 {{ persona.weeklyHours }}h</span>
          <button
            type="button"
            class="cc-cta"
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
</template>
