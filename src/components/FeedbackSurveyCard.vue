<script setup lang="ts">
import { computed, reactive, ref, watch } from 'vue'
import { CheckCircle, Download, Edit, Search, Star, ThumbsUp } from 'reicon-vue'
import type { RoleSnapshot, Turn } from '../domain/interview'
import {
  exportFeedbackReport,
  FEEDBACK_DIMENSIONS,
  FEEDBACK_PRESET_TAGS,
  feedbackState,
  getFeedbackSummaryStats,
  getSessionFeedback,
  saveSessionFeedback,
  type FeedbackRatings,
  type SessionFeedback,
} from '../services/feedback'
import { getRoleTheme } from '../services/roleTheme'
import AppIcon from './AppIcon.vue'
import '../styles/result-rag.css'

const props = withDefaults(defineProps<{
  sessionKey: string
  mode: 'live' | 'replay' | 'local'
  projectTitle: string
  turns?: Turn[]
  roles?: RoleSnapshot[]
}>(), {
  turns: () => [],
  roles: () => [],
})

const emit = defineEmits<{
  submitted: [feedback: SessionFeedback]
}>()

const SHORT_LABELS: Record<keyof FeedbackRatings, string> = {
  personaAccuracy: '画像还原',
  matchQuality: '推荐匹配',
  contentDepth: '内容深度',
  roleDistinctness: '角色区分',
  evidenceTrust: '依据可信',
}

const ratings = reactive<FeedbackRatings>({
  personaAccuracy: 5,
  matchQuality: 5,
  contentDepth: 5,
  roleDistinctness: 5,
  evidenceTrust: 5,
})

const hoverRatings = reactive<Partial<Record<keyof FeedbackRatings, number>>>({})
const selectedTags = ref<string[]>([])
const comment = ref('')
const isEditing = ref(true)
const exportNotice = ref('')

const savedRecord = computed<SessionFeedback | undefined>(() =>
  feedbackState.bySession[props.sessionKey],
)

const hasSubmitted = computed(() => Boolean(savedRecord.value?.submittedAt))
const showReceipt = computed(() => hasSubmitted.value && !isEditing.value)

const summaryStats = computed(() => {
  void Object.keys(feedbackState.bySession).length
  return getFeedbackSummaryStats()
})

const roleMap = computed(() => new Map(props.roles.map((r) => [r.id, r])))
const turnMap = computed(() => new Map(props.turns.map((t) => [t.id, t])))

function mapReactionTurns(ids: string[]) {
  return ids.map((turnId) => {
    const turn = turnMap.value.get(turnId)
    const role = turn ? roleMap.value.get(turn.roleId) : undefined
    const shortName = (role?.name || '导师').split('·')[0]?.trim() || '导师'
    const theme = getRoleTheme(role?.id || '', role?.name, role?.expertise)
    return {
      turnId,
      speaker: shortName,
      round: turn ? (turn.round ?? turn.seq) : 0,
      accent: theme.accent,
    }
  })
}

const helpfulHighlights = computed(() => mapReactionTurns(savedRecord.value?.helpfulTurnIds ?? []))
const digDeeperHighlights = computed(() => mapReactionTurns(savedRecord.value?.digDeeperTurnIds ?? []))

const currentAverage = computed(() => {
  const source = showReceipt.value && savedRecord.value ? savedRecord.value.ratings : ratings
  const sum = FEEDBACK_DIMENSIONS.reduce((acc, dim) => acc + source[dim.key], 0)
  return (sum / FEEDBACK_DIMENSIONS.length).toFixed(1)
})

function hydrateFromSaved() {
  const existing = getSessionFeedback(props.sessionKey)
  exportNotice.value = ''
  if (existing && existing.submittedAt) {
    ratings.personaAccuracy = existing.ratings.personaAccuracy
    ratings.matchQuality = existing.ratings.matchQuality
    ratings.contentDepth = existing.ratings.contentDepth
    ratings.roleDistinctness = existing.ratings.roleDistinctness
    ratings.evidenceTrust = existing.ratings.evidenceTrust
    selectedTags.value = [...existing.tags]
    comment.value = existing.comment
    isEditing.value = false
  } else {
    ratings.personaAccuracy = 5
    ratings.matchQuality = 5
    ratings.contentDepth = 5
    ratings.roleDistinctness = 5
    ratings.evidenceTrust = 5
    selectedTags.value = []
    comment.value = ''
    isEditing.value = true
  }
}

watch(() => props.sessionKey, hydrateFromSaved, { immediate: true })

function setDimensionRating(key: keyof FeedbackRatings, value: number) {
  ratings[key] = value
}

function displayedScore(key: keyof FeedbackRatings): number {
  return hoverRatings[key] ?? ratings[key]
}

function toggleTag(tag: string) {
  selectedTags.value = selectedTags.value.includes(tag)
    ? selectedTags.value.filter((t) => t !== tag)
    : [...selectedTags.value, tag]
}

function handleSubmit() {
  const saved = saveSessionFeedback({
    sessionKey: props.sessionKey,
    mode: props.mode,
    projectTitle: props.projectTitle,
    ratings: { ...ratings },
    tags: [...selectedTags.value],
    comment: comment.value,
  })
  isEditing.value = false
  exportNotice.value = ''
  emit('submitted', saved)
}

function startEdit() {
  const existing = savedRecord.value
  if (existing) {
    ratings.personaAccuracy = existing.ratings.personaAccuracy
    ratings.matchQuality = existing.ratings.matchQuality
    ratings.contentDepth = existing.ratings.contentDepth
    ratings.roleDistinctness = existing.ratings.roleDistinctness
    ratings.evidenceTrust = existing.ratings.evidenceTrust
    selectedTags.value = [...existing.tags]
    comment.value = existing.comment
  }
  isEditing.value = true
}

function handleExportSummary() {
  exportFeedbackReport()
  exportNotice.value = '已导出评测汇总'
}
</script>

<template>
  <section class="feedback-card liquid-glass" aria-labelledby="feedback-survey-heading">
    <header class="feedback-head">
      <h2 id="feedback-survey-heading" class="feedback-title">
        {{ showReceipt ? '评测回执' : '体验评分' }}
      </h2>
      <div class="feedback-score-inline" aria-label="综合评分">
        <AppIcon :icon="Star" />
        <strong>{{ currentAverage }}</strong>
      </div>
    </header>

    <!-- Micro-feedback captured during the conversation -->
    <div v-if="helpfulHighlights.length || digDeeperHighlights.length" class="feedback-micro-chips">
      <span v-for="item in helpfulHighlights" :key="`help-${item.turnId}`" class="feedback-micro-chip">
        <AppIcon :icon="ThumbsUp" />
        <span>{{ item.speaker }}<template v-if="item.round"> #{{ item.round }}</template></span>
      </span>
      <span v-for="item in digDeeperHighlights" :key="`deep-${item.turnId}`" class="feedback-micro-chip">
        <AppIcon :icon="Search" />
        <span>{{ item.speaker }}<template v-if="item.round"> #{{ item.round }}</template></span>
      </span>
    </div>

    <!-- SUBMITTED RECEIPT -->
    <div v-if="showReceipt && savedRecord" class="feedback-receipt-grid">
      <ul class="feedback-meter-list">
        <li v-for="dim in FEEDBACK_DIMENSIONS" :key="dim.key" class="feedback-meter-row">
          <div class="feedback-meter-head">
            <span>{{ SHORT_LABELS[dim.key] }}</span>
            <strong>{{ savedRecord.ratings[dim.key] }}.0</strong>
          </div>
          <div class="feedback-meter-track" role="progressbar" :aria-valuenow="savedRecord.ratings[dim.key]" aria-valuemin="1" aria-valuemax="5">
            <div class="feedback-meter-fill" :style="{ width: `${(savedRecord.ratings[dim.key] / 5) * 100}%` }" />
          </div>
        </li>
      </ul>

      <div v-if="savedRecord.tags.length" class="feedback-receipt-tags">
        <span v-for="tag in savedRecord.tags" :key="tag" class="feedback-receipt-tag">{{ tag }}</span>
      </div>

      <p v-if="savedRecord.comment" class="feedback-receipt-comment">“{{ savedRecord.comment }}”</p>

      <div class="feedback-stats-kpis">
        <div class="feedback-kpi">
          <strong>{{ summaryStats.totalSubmissions }}</strong>
          <span>已评场次</span>
        </div>
        <div class="feedback-kpi">
          <strong>{{ summaryStats.overallAverage.toFixed(1) }}</strong>
          <span>综合均分</span>
        </div>
        <div class="feedback-kpi">
          <strong>{{ summaryStats.totalHelpfulTurns + summaryStats.totalDigDeeperTurns }}</strong>
          <span>观点标注</span>
        </div>
      </div>

      <div class="feedback-receipt-actions">
        <button type="button" class="report-btn is-secondary" @click="startEdit">
          <AppIcon :icon="Edit" />
          <span>修改</span>
        </button>
        <button type="button" class="report-btn is-secondary" @click="handleExportSummary">
          <AppIcon :icon="Download" />
          <span>导出汇总</span>
        </button>
      </div>

      <p v-if="exportNotice" class="feedback-notice" role="status">{{ exportNotice }}</p>
    </div>

    <!-- COMPACT SIGNIFIER-DRIVEN SURVEY FORM -->
    <form v-else class="feedback-form" @submit.prevent="handleSubmit">
      <div class="feedback-dimensions-grid">
        <div v-for="dim in FEEDBACK_DIMENSIONS" :key="dim.key" class="feedback-dim-row">
          <span class="feedback-dim-label">{{ SHORT_LABELS[dim.key] }}</span>
          <div
            class="feedback-stars"
            role="radiogroup"
            :aria-label="SHORT_LABELS[dim.key]"
            @mouseleave="hoverRatings[dim.key] = undefined"
          >
            <button
              v-for="score in [1, 2, 3, 4, 5]"
              :key="score"
              type="button"
              role="radio"
              class="feedback-star-btn"
              :class="{ 'is-filled': score <= displayedScore(dim.key) }"
              :aria-checked="ratings[dim.key] === score"
              :aria-label="`${SHORT_LABELS[dim.key]} ${score} 分`"
              @mouseenter="hoverRatings[dim.key] = score"
              @focus="hoverRatings[dim.key] = score"
              @blur="hoverRatings[dim.key] = undefined"
              @click="setDimensionRating(dim.key, score)"
            >
              <AppIcon :icon="Star" />
            </button>
          </div>
          <span class="feedback-score-num">{{ displayedScore(dim.key) }}</span>
        </div>
      </div>

      <div class="feedback-tag-cloud" role="group" aria-label="体验标签">
        <button
          v-for="tag in FEEDBACK_PRESET_TAGS"
          :key="tag"
          type="button"
          class="feedback-tag-chip"
          :class="{ 'is-selected': selectedTags.includes(tag) }"
          :aria-pressed="selectedTags.includes(tag)"
          @click="toggleTag(tag)"
        >
          {{ tag }}
        </button>
      </div>

      <textarea
        v-model="comment"
        class="feedback-textarea"
        maxlength="1000"
        rows="2"
        placeholder="补充想法…"
        aria-label="补充想法"
      />

      <button type="submit" class="btn btn-primary btn-block">
        <AppIcon :icon="CheckCircle" />
        <span>提交评价</span>
      </button>
    </form>
  </section>
</template>
