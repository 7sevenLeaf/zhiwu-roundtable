<script setup lang="ts">
import { computed, nextTick, onUnmounted, useId } from 'vue'
import { AngleUp, ArrowRight, Sparkles, Stop, VolumeUp } from 'reicon-vue'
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

const listId = useId()

// Keep a pair together when one of the two profiles opens across both columns.
const rows = computed(() => {
  const result: { items: StudentPersona[]; hasActive: boolean }[] = []
  for (let i = 0; i < props.personas.length; i += 2) {
    const slice = props.personas.slice(i, i + 2)
    result.push({
      items: slice,
      hasActive: slice.some((persona) => persona.id === props.activeId),
    })
  }
  return result
})

async function togglePersona(persona: StudentPersona) {
  emit('select', persona)
  await nextTick()
  // Opening a profile also collapses the previously open row, which may sit above it.
  const header = document.getElementById(`${listId}-${persona.id}`)
  header?.focus({ preventScroll: true })
  header?.scrollIntoView({ block: 'nearest' })
}

function gradeChar(grade: number) {
  return ['一', '二', '三', '四', '五'][Math.max(0, Math.min(4, grade - 1))] ?? String(grade)
}

function reasonsFor(persona: StudentPersona): string[] {
  const custom = props.matchReasonsMap?.[persona.id]
  if (custom?.length) return custom.slice(0, 3)
  return [
    `阶段特征：${persona.shortTag} · 每周 ${persona.weeklyHours} 小时`,
    `核心诉求：${persona.coreNeeds.slice(0, 2).join('、')}`,
  ]
}

function speakKeyFor(persona: StudentPersona): string {
  return `stu-intro:${persona.id}`
}

function isSpeakingPersona(persona: StudentPersona): boolean {
  return ttsState.speakingKey === speakKeyFor(persona)
}

function handleSpeakIntro(persona: StudentPersona) {
  toggleSpeak(speakKeyFor(persona), persona.selfIntro, 'stu-default', persona.name)
}

onUnmounted(() => {
  if (ttsState.speakingKey?.startsWith('stu-intro:')) {
    stopSpeech()
  }
})
</script>

<template>
  <div class="cc-rows-2col sp-student-accordion" role="group" aria-label="学生画像推荐列表">
    <div
      v-for="(row, rowIdx) in rows"
      :key="rowIdx"
      class="cc-row sp-student-row"
      :class="{ 'has-active': row.hasActive }"
    >
      <div
        v-for="persona in row.items"
        :key="persona.id"
        class="cc-row-card sp-student-card"
        :class="{
          active: activeId === persona.id,
          collapsed: row.hasActive && activeId !== persona.id,
        }"
      >
        <button
          :id="`${listId}-${persona.id}`"
          type="button"
          class="student-summary"
          :aria-expanded="activeId === persona.id"
          @click="togglePersona(persona)"
        >
          <img
            :src="studentPersonaAvatar(personas.findIndex(item => item.id === persona.id))"
            alt=""
            class="student-portrait"
            draggable="false"
          />
          <span class="student-caption">
            <span class="sp-hero-name-line">
              <strong class="sp-hero-name">{{ persona.name }}</strong>
              <span v-if="similarityMap?.[persona.id] !== undefined" class="sp-hero-sim">
                匹配 {{ similarityMap[persona.id] }}%
              </span>
            </span>
            <span class="sp-hero-sub">
              {{ activeId === persona.id ? `${persona.major} · 大${gradeChar(persona.grade)}` : persona.shortTag }}
              · <span>{{ persona.weeklyHours }} 小时/周</span>
            </span>
            <span class="student-brief">{{ persona.brief }}</span>
          </span>
          <AppIcon v-if="row.hasActive" :icon="activeId === persona.id ? AngleUp : ArrowRight" />
        </button>

        <div v-if="activeId === persona.id" class="sp-expanded-shell">
          <div class="sp-expanded-body">
            <blockquote class="sp-self-intro-bubble">
              <div class="student-intro-head">
                <span class="sp-intro-kicker">画像自述</span>
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="sp-tts-btn"
                  :class="{ 'is-speaking': isSpeakingPersona(persona) }"
                  :aria-label="isSpeakingPersona(persona) ? `停止播放${persona.name}的自述` : `试听${persona.name}的画像自述`"
                  @click="handleSpeakIntro(persona)"
                >
                  <AppIcon :icon="isSpeakingPersona(persona) ? Stop : VolumeUp" />
                  <span>{{ isSpeakingPersona(persona) ? '停止' : '试听自述' }}</span>
                  <span v-if="isSpeakingPersona(persona)" class="sp-voice-wave" aria-hidden="true">
                    <i /><i /><i />
                  </span>
                </button>
              </div>
              <p class="sp-intro-text">「{{ persona.selfIntro }}」</p>
            </blockquote>

            <!-- Why it matches you (local + LEPIS fused reasons) -->
            <div class="sp-match-reason-box">
              <div class="sp-match-reason-head">
                <AppIcon :icon="Sparkles" />
                <span>为什么像你</span>
              </div>
              <ul class="sp-match-reason-list">
                <li v-for="(reason, rIdx) in reasonsFor(persona)" :key="rIdx">
                  {{ reason }}
                </li>
              </ul>
            </div>

            <!-- Core Needs & Courses Badges -->
            <div class="sp-meta-chip-groups">
              <div class="sp-chip-line">
                <span class="sp-chip-label">核心诉求</span>
                <div class="sp-chip-wrap">
                  <span v-for="need in persona.coreNeeds" :key="need" class="sp-need-chip">
                    {{ need }}
                  </span>
                </div>
              </div>
              <div class="sp-chip-line">
                <span class="sp-chip-label">已修与约束</span>
                <div class="sp-chip-wrap">
                  <span v-for="course in persona.courses" :key="course" class="sp-course-chip">
                    {{ course }}
                  </span>
                  <span class="sp-hours-chip">每周 {{ persona.weeklyHours }}h</span>
                </div>
              </div>
            </div>

            <p v-if="persona.riskFocus" class="sp-risk-note">
              主要顾虑：{{ persona.riskFocus }}
            </p>

            <div class="sp-expanded-actions">
              <button
                type="button"
                class="sp-collapse-btn"
                @click="togglePersona(persona)"
              >
                收起
              </button>
              <button
                type="button"
                class="sp-confirm-btn"
                @click="emit('confirm', persona)"
              >
                <span>用此画像去选导师</span>
                <AppIcon :icon="ArrowRight" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
