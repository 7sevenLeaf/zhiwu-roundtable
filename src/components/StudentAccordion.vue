<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { reducedMotion } from '../services/motion'
import { ArrowRight, Sparkles, Stop, VolumeUp } from 'reicon-vue'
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

// Pair into 2-column rows; when a card is active, row stacks cleanly so the expanded card gets 100% width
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
watch(() => props.activeId, id => {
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
  <div class="cc-rows-2col sp-student-accordion" role="listbox" aria-label="学生画像推荐列表">
    <div
      v-for="(row, rowIdx) in rows"
      :key="rowIdx"
      class="cc-row sp-student-row"
      :class="{ 'has-active': row.hasActive }"
    >
      <div
        v-for="{ persona, index } in row.items"
        :key="persona.id"
        role="option"
        :aria-selected="activeId === persona.id"
        class="cc-row-card sp-student-card"
        :class="{
          active: activeId === persona.id,
          collapsed: row.hasActive && activeId !== persona.id,
        }"
        tabindex="0"
        @click="emit('select', persona)"
        @keydown.enter.prevent="emit('select', persona)"
        @keydown.space.prevent="emit('select', persona)"
      >
        <div
          v-if="!row.hasActive"
          class="cc-img"
          :style="{ backgroundImage: `url('${studentPersonaAvatar(index)}')` }"
        />

        <!-- Compact 2-col preview (when row has no active card) -->
        <div v-if="!row.hasActive" class="cc-compact-overlay sp-compact-overlay">
          <div class="cc-compact-top">
            <span class="cc-idx">{{ String(index + 1).padStart(2, '0') }}</span>
            <span v-if="similarityMap?.[persona.id] !== undefined" class="cc-sim-badge sp-sim-pill">
              匹配 {{ similarityMap[persona.id] }}%
            </span>
          </div>
          <div class="cc-compact-foot">
            <span class="cc-compact-name">{{ persona.name }}</span>
            <span class="cc-compact-tag">{{ persona.shortTag }} · {{ persona.weeklyHours }}h/周</span>
            <span class="sp-compact-brief">{{ persona.brief }}</span>
          </div>
        </div>

        <!-- Compact Horizontal Sibling Bar (replaces vertical black bar when sibling in same row is expanded) -->
        <div v-else-if="activeId !== persona.id" class="sp-collapsed-sibling">
          <img
            :src="studentPersonaAvatar(index)"
            :alt="persona.name"
            class="sp-sibling-avatar"
          />
          <div class="sp-sibling-meta">
            <div class="sp-sibling-title-line">
              <strong class="sp-sibling-name">{{ persona.name }}</strong>
              <span class="sp-sibling-tag">{{ persona.shortTag }} · {{ persona.weeklyHours }}h/周</span>
            </div>
            <span class="sp-sibling-brief">{{ persona.brief }}</span>
          </div>
          <div class="sp-sibling-right">
            <span v-if="similarityMap?.[persona.id] !== undefined" class="sp-sibling-sim">
              匹配 {{ similarityMap[persona.id] }}%
            </span>
            <span class="sp-sibling-cta">
              <span>查看</span>
              <AppIcon :icon="ArrowRight" />
            </span>
          </div>
        </div>

        <!-- Expanded High-Contrast Persona Self-Intro & Smart Match Card (Full 100% Width) -->
        <div v-else class="sp-expanded-shell" @click.stop>
          <div class="sp-expanded-hero">
            <div class="sp-expanded-hero-top">
              <div class="sp-hero-identity">
                <img
                  :src="studentPersonaAvatar(index)"
                  :alt="persona.name"
                  class="sp-hero-avatar"
                />
                <div class="sp-hero-meta">
                  <div class="sp-hero-name-line">
                    <strong class="sp-hero-name">{{ persona.name }}</strong>
                    <span v-if="similarityMap?.[persona.id] !== undefined" class="sp-hero-sim">
                      匹配 {{ similarityMap[persona.id] }}%
                    </span>
                  </div>
                  <span class="sp-hero-sub">
                    {{ persona.major }} · 大{{ gradeChar(persona.grade) }} · 每周 {{ persona.weeklyHours }} 小时
                  </span>
                </div>
              </div>

              <button
                v-if="ttsState.supported"
                type="button"
                class="sp-tts-btn"
                :class="{ 'is-speaking': isSpeakingPersona(persona) }"
                :aria-label="isSpeakingPersona(persona) ? `停止播放${persona.name}的自述` : `试听${persona.name}的画像自述`"
                @click.stop="handleSpeakIntro(persona)"
              >
                <AppIcon :icon="isSpeakingPersona(persona) ? Stop : VolumeUp" />
                <span>{{ isSpeakingPersona(persona) ? '停止' : '试听自述' }}</span>
                <span v-if="isSpeakingPersona(persona)" class="sp-voice-wave" aria-hidden="true">
                  <i /><i /><i />
                </span>
              </button>
            </div>
          </div>

          <div class="sp-expanded-body">
            <!-- First-Person Persona Self-Introduction -->
            <blockquote class="sp-self-intro-bubble">
              <span class="sp-intro-kicker">画像自述</span>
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
                @click.stop="emit('select', persona)"
              >
                收起
              </button>
              <button
                type="button"
                class="sp-confirm-btn"
                @click.stop="emit('confirm', persona)"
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
