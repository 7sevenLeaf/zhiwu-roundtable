<script setup lang="ts">
import { vPress, vReveal } from '../../services/motion'
import { computed, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import {
  ArrowLeft,
  ArrowRight,
  Check,
  DocumentDownload,
  Download,
  Printer,
  Stop,
  VolumeUp,
} from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import FeedbackSurveyCard from '../../components/FeedbackSurveyCard.vue'
import HighlightText from '../../components/HighlightText.vue'
import StringTieEnvelope from '../../components/StringTieEnvelope.vue'
import type { Evidence, Recommendation, RoleSnapshot, SessionResult } from '../../domain/interview'
import { recommendationParts } from '../../domain/speech'
import { avatarImage } from '../../services/avatars'
import { ExportFileError, exportInterviewMarkdown, shareInterview } from '../../services/exportInterview'
import { feedbackState, type SessionFeedback } from '../../services/feedback'
import { resetHeaderState } from '../../services/headerState'
import {
  activeLiveBaseUrl,
  getLiveEvidence,
  getLiveExport,
  getLiveOrchestrator,
  getLiveResult,
  getLiveSnapshot,
  latestLiveSnapshot,
  liveEvidenceCache,
  LiveError,
  liveMessage,
  prefetchLiveEvidence,
  probeLiveBaseUrl,
  rememberLiveSnapshot,
  type OrchestratorTrace,
} from '../../services/live'
import { closeDetail, foreground, online } from '../../services/platform'
import { findProject, getLocalExport, getLocalSimulation, getLocalSnapshot } from '../../services/projects'
import { findReplayCase, getReplayExport, jumpReplayToFrame, replayFrame } from '../../services/replay'
import { getRoleTheme } from '../../services/roleTheme'
import { serverModeState } from '../../services/serverMode'
import { configureStage } from '../../services/stageState'
import { isDarkTheme } from '../../services/theme'
import { stopSpeech, toggleSpeak, ttsState } from '../../services/tts'
import '../../styles/result-rag.css'

const props = defineProps<{
  mode: 'live' | 'replay' | 'local'
  id: string
}>()

const router = useRouter()
const replay = computed(() => (props.mode === 'replay' ? findReplayCase(props.id) : undefined))
const localSim = computed(() => (props.mode === 'local' ? getLocalSimulation(props.id) : undefined))
const liveResult = ref<SessionResult>()
const orchestratorTrace = ref<OrchestratorTrace | null>(null)
const loading = ref(false)
const message = ref('')
const exportingKind = ref<'md' | 'json' | null>(null)
const exportMessage = ref('')
const activeTeacher = ref<'all' | string>('all')
const activeKind = ref<'all' | Recommendation['kind']>('all')
const checkedQuestions = ref<Record<string, boolean>>({})

const snapshot = computed(() => {
  if (replay.value) return replay.value.snapshots[replay.value.snapshots.length - 1] ?? replayFrame(replay.value)
  if (localSim.value) return getLocalSnapshot(props.id)
  return props.mode === 'live' && latestLiveSnapshot.value?.id === props.id ? latestLiveSnapshot.value : undefined
})

const result = computed(() => {
  if (replay.value) return replay.value.result
  if (localSim.value) return localSim.value.result
  return liveResult.value?.sessionId === props.id ? liveResult.value : undefined
})

const sessionKey = computed(() => `${props.mode}:${props.id}`)
const sessionFeedback = computed<SessionFeedback | undefined>(() => feedbackState.bySession[sessionKey.value])
const projectTitle = computed(() =>
  findProject(props.mode, props.id)?.title ?? replay.value?.title ?? localSim.value?.title ?? '访谈结果',
)

const evidencePool = computed<Evidence[]>(() => {
  const base = replay.value?.evidence ?? localSim.value?.evidence ?? result.value?.evidenceIndex ?? []
  if (props.mode !== 'live') return base
  const byId = new Map<string, Evidence>()
  for (const item of base) byId.set(item.id, item)
  const prefix = `${props.id}::`
  for (const [cacheKey, cached] of Object.entries(liveEvidenceCache)) {
    if (!cacheKey.startsWith(prefix)) continue
    const existing = byId.get(cached.id)
    if (!existing || (!existing.excerpt && cached.excerpt) || (!existing.sourceUrl && cached.sourceUrl)) {
      byId.set(cached.id, cached)
    }
  }
  return [...byId.values()]
})

const completed = computed(() => snapshot.value?.status === 'completed')
const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()
const turnRoundNumbers = computed(() =>
  new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.round ?? turn.seq]) ?? []),
)
const roleMap = computed(() => new Map(snapshot.value?.roles.map((role) => [role.id, role]) ?? []))

const totalRoundsText = computed(() => {
  const snap = snapshot.value
  if (!snap) return '访谈结案'
  const rounds = snap.progress.completedRounds ?? snap.turns.length
  return `${rounds} 轮讨论`
})

const gradeText = computed(() => {
  const g = snapshot.value?.config.grade ?? 2
  return ['大一', '大二', '大三', '大四', '研一'][Math.max(0, Math.min(4, g - 1))] ?? `大${g}`
})

const WEEKLY_HOURS_CONSTRAINT_RE = /(?:每周\s*(?:仅|约|只有|最多|不超过)?\s*\d+(?:\.\d+)?\s*(?:小时|h)|(?:\d+(?:\.\d+)?)\s*(?:小时|h)\s*\/\s*周)/i

const effectiveWeeklyHours = computed(() =>
  result.value?.effectiveConstraints?.weeklyHours ?? snapshot.value?.config.weeklyHours ?? 8,
)

const effectiveHoursOverridden = computed(() => {
  const ec = result.value?.effectiveConstraints
  if (!ec) return false
  if (ec.hoursOverridden) return true
  return (
    typeof ec.weeklyHours === 'number' &&
    snapshot.value?.config.weeklyHours !== undefined &&
    ec.weeklyHours !== snapshot.value.config.weeklyHours
  )
})

const displayConstraints = computed<string[]>(() => {
  const ec = result.value?.effectiveConstraints
  const excluded = (ec?.excludedResources ?? [])
    .map((item) => item.trim())
    .filter(Boolean)
    .map((item) => (/^(?:无|没有|不能|零|禁用)/.test(item) ? item : `无${item}`))
  const extra = (ec?.extraConstraints ?? []).map((item) => item.trim()).filter(Boolean)
  const initial = (snapshot.value?.config.constraints ?? []).map((item) => item.trim()).filter(Boolean)
  const combined = Array.from(new Set([...excluded, ...extra, ...initial]))
  if (!effectiveHoursOverridden.value) return combined
  return combined.filter((item) => !WEEKLY_HOURS_CONSTRAINT_RE.test(item))
})

interface TeacherView {
  role: RoleSnapshot
  shortName: string
  stanceTag: string
  angle: string
  keyClaim: string
  turnsCount: number
  avatarClass: string
}

const teachers = computed<TeacherView[]>(() => {
  const snap = snapshot.value
  if (!snap) return []
  return snap.roles
    .filter((role) => role.type === 'teacher')
    .map((role, index) => {
      const theme = getRoleTheme(role.id, role.name, role.expertise)
      const recs = result.value?.recommendations.filter((item) => item.roleId === role.id) ?? []
      const roleTurns = snap.turns.filter((turn) => turn.roleId === role.id)
      const fallbackTurnText = roleTurns.at(-1)?.text ?? ''
      const keyClaim = recs[0]?.text || (fallbackTurnText.length > 84 ? `${fallbackTurnText.slice(0, 84)}…` : fallbackTurnText) || theme.angle
      return {
        role,
        shortName: role.name.split('·')[0]?.trim() || role.name,
        stanceTag: theme.stanceTag,
        angle: theme.angle,
        keyClaim,
        turnsCount: roleTurns.length,
        avatarClass: index === 1 ? 'avatar-teacher-b' : 'avatar-teacher-a',
      }
    })
})

const teacherById = computed(() => new Map(teachers.value.map((t) => [t.role.id, t])))

const executiveConsensus = computed(() => {
  const recs = result.value?.recommendations ?? []
  const top = recs.find((r) => r.kind === 'model_inference') ?? recs.find((r) => r.kind === 'fact') ?? recs[0]
  if (top) return top.text
  if (result.value?.reportSummary?.coreThesis) return result.value.reportSummary.coreThesis
  return '各位导师已完成多视角推演，请先从可执行建议中选择最小验证闭环。'
})

const envelopeTopic = computed(() => {
  const raw = (snapshot.value?.config.goal || '').trim()
  return raw.length > 34 ? `${raw.slice(0, 32)}…` : raw
})

const envelopeNote = computed(() => {
  const full = executiveConsensus.value.trim()
  const text = full.length <= 76 ? full : `${full.slice(0, 74).replace(/[，、；：,;:]+$/, '')}…`
  return {
    kicker: '核心结论',
    text,
    cta: '查看建议',
    hint: '点击蓝扣拆阅结论',
  }
})

const KIND_FILTERS: ReadonlyArray<{ value: 'all' | Recommendation['kind']; label: string }> = [
  { value: 'all', label: '全部类型' },
  { value: 'fact', label: '客观事实' },
  { value: 'role_opinion', label: '导师观点' },
  { value: 'model_inference', label: '综合推演' },
]

function kindLabel(kind: Recommendation['kind']) {
  if (kind === 'fact') return '客观事实'
  if (kind === 'model_inference') return '综合推演'
  return '导师观点'
}

const allRecommendations = computed(() =>
  (result.value?.recommendations ?? []).map((item) => {
    const teacher = teacherById.value.get(item.roleId)
    const fallbackRole = roleMap.value.get(item.roleId)
    const roundNum = turnRoundNumbers.value.get(item.turnId)
    const speakerName = teacher?.role.name ?? fallbackRole?.name ?? '圆桌导师'
    return {
      item,
      teacher,
      roundNum,
      parts: recommendationParts(item.text, item.headline),
      kindText: kindLabel(item.kind),
      contextNote: roundNum !== undefined ? `${speakerName} · 第 ${roundNum} 轮建议引证` : `${speakerName} · 结案引证`,
    }
  }),
)

const filteredRecommendations = computed(() =>
  allRecommendations.value.filter(({ item }) => {
    if (activeTeacher.value !== 'all' && item.roleId !== activeTeacher.value) return false
    if (activeKind.value !== 'all' && item.kind !== activeKind.value) return false
    return true
  }),
)

const evidenceLibrary = computed(() => {
  const map = new Map<string, Evidence>()
  for (const item of result.value?.evidenceIndex ?? []) map.set(item.id, item)
  for (const item of evidencePool.value) {
    const existing = map.get(item.id)
    if (!existing || (!existing.excerpt && item.excerpt) || (!existing.sourceUrl && item.sourceUrl)) {
      map.set(item.id, item)
    }
  }
  for (const rec of result.value?.recommendations ?? []) {
    for (const id of rec.evidenceIds) if (!map.has(id)) map.set(id, { id, status: 'pending' })
  }
  return [...map.values()].map((entry, idx) => ({ index: idx + 1, entry }))
})

const orchestratorMetrics = computed(() => {
  const trace = orchestratorTrace.value
  if (!trace) return null
  const batches = trace.parallelBatches ?? []
  const agVals = batches.map((b) => b.agreement).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  const distVals = batches.map((b) => b.distinctness).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  return {
    steps: trace.steps,
    converged: trace.converged,
    agreementPct: agVals.length ? Math.round((agVals.reduce((a, b) => a + b, 0) / agVals.length) * 100) : null,
    distinctnessPct: distVals.length ? Math.round((distVals.reduce((a, b) => a + b, 0) / distVals.length) * 100) : null,
  }
})

let readGeneration = 0
let reading = false
let disposed = false

watch(
  () => [props.mode, props.id] as const,
  () => {
    activeTeacher.value = 'all'
    activeKind.value = 'all'
    orchestratorTrace.value = null
    exportMessage.value = ''
    checkedQuestions.value = {}
    if (replay.value && replay.value.snapshots.length > 0) {
      jumpReplayToFrame(replay.value, replay.value.snapshots.length - 1)
    }
    resetHeaderState(`${projectTitle.value} · 结果`)
    configureStage({ visible: false })
  },
  { immediate: true },
)

onUnmounted(() => {
  disposed = true
  readGeneration++
  stopSpeech()
})

async function loadResult(ticket = ++readGeneration) {
  const id = props.id
  if (disposed || props.mode !== 'live' || !online.value || !foreground.value || reading) return
  reading = true
  loading.value = true
  message.value = ''
  try {
    if (!activeLiveBaseUrl()) await probeLiveBaseUrl().catch(() => '')
    if (ticket !== readGeneration) return
    const current = snapshot.value ?? await getLiveSnapshot(id)
    if (ticket !== readGeneration) return
    rememberLiveSnapshot(current)
    if (current.status !== 'completed') {
      await router.replace({ name: 'interview', params: { mode: 'live', id } })
      return
    }
    const [next, trace] = await Promise.all([getLiveResult(current), getLiveOrchestrator(id)])
    if (ticket !== readGeneration) return
    liveResult.value = next
    orchestratorTrace.value = trace
    const idsToPrefetch = Array.from(
      new Set([
        ...next.evidenceIndex.map((e) => e.id),
        ...next.recommendations.flatMap((r) => r.evidenceIds),
      ]),
    )
    if (idsToPrefetch.length) void prefetchLiveEvidence(id, idsToPrefetch)
  } catch (error) {
    if (ticket !== readGeneration) return
    if (error instanceof LiveError && error.status === 409) {
      await router.replace({ name: 'interview', params: { mode: 'live', id } })
    } else {
      message.value = liveMessage(error)
    }
  } finally {
    loading.value = false
    reading = false
    if (ticket !== readGeneration) void loadResult(readGeneration)
  }
}

watch(
  [() => props.mode, () => props.id, online, foreground, () => serverModeState.mode, () => serverModeState.apiBaseUrl],
  () => { void loadResult() },
  { immediate: true },
)

function openEvidence(source: Evidence, event: MouseEvent, contextNote?: string) {
  const id = props.id
  const load = props.mode === 'live' ? () => getLiveEvidence(id, source.id) : undefined
  if (load && !online.value) {
    void evidenceDialog.value?.open(
      source,
      event,
      async () => { throw new LiveError('联网后可查看在线资料详情。') },
      contextNote,
    )
  } else {
    void evidenceDialog.value?.open(source, event, load, contextNote)
  }
}

function speakRecommendation(rec: (typeof allRecommendations.value)[number]) {
  toggleSpeak(
    `rec:${rec.item.id}`,
    `${rec.teacher?.shortName ?? '导师'}建议：${rec.item.text}`,
    rec.item.roleId,
    rec.teacher?.role.name,
  )
}

function toggleCheckQuestion(question: string) {
  checkedQuestions.value = { ...checkedQuestions.value, [question]: !checkedQuestions.value[question] }
}

function scrollToRecommendations() {
  document.getElementById('recommendations-section')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

async function exportMarkdownReport() {
  if (!completed.value || !snapshot.value || !result.value || exportingKind.value) return
  exportingKind.value = 'md'
  exportMessage.value = ''
  try {
    const outcome = await exportInterviewMarkdown({
      title: projectTitle.value,
      mode: props.mode,
      snapshot: snapshot.value,
      result: result.value,
      evidence: evidencePool.value,
      orchestratorTrace: orchestratorTrace.value,
      feedback: sessionFeedback.value ?? null,
    })
    exportMessage.value = {
      canceled: '已取消分享报告',
      downloaded: '已下载阅读版报告（.md）',
      shared: '已调起系统分享',
    }[outcome]
  } catch (error) {
    exportMessage.value = error instanceof ExportFileError ? error.message : liveMessage(error)
  } finally {
    exportingKind.value = null
  }
}

async function exportJsonArchive() {
  if (!completed.value || exportingKind.value) return
  const { id, mode } = props
  exportingKind.value = 'json'
  exportMessage.value = ''
  try {
    const file = replay.value
      ? getReplayExport(replay.value)
      : localSim.value
        ? getLocalExport(id)
        : await getLiveExport(id, result.value?.evidenceIndex ?? [])
    if (disposed || props.id !== id || props.mode !== mode) return
    const outcome = await shareInterview(file)
    exportMessage.value = {
      canceled: '已取消分享',
      downloaded: '已下载数据档案（.json）',
      shared: '已调起系统分享',
    }[outcome]
  } catch (error) {
    exportMessage.value = error instanceof ExportFileError ? error.message : liveMessage(error)
  } finally {
    exportingKind.value = null
  }
}

function printReport() {
  exportMessage.value = ''
  window.print()
}
</script>

<template>
  <section class="result-stage" aria-labelledby="result-title">
    <div class="top-nav">
      <RouterLink v-slot="{ href, navigate }" custom :to="{ name: 'interview', params: { mode, id } }">
        <a class="back-link" :href="href" @click="closeDetail() ? $event.preventDefault() : navigate($event)">
          <AppIcon :icon="ArrowLeft" />
          <span>返回对话</span>
        </a>
      </RouterLink>
    </div>

    <StringTieEnvelope
      class="result-envelope-hero"
      title-id="result-title"
      :meta="['智晤圆桌', totalRoundsText, '访谈结案']"
      title="访谈"
      title-accent="结果"
      :topic="envelopeTopic"
      :note="envelopeNote"
      :paper="isDarkTheme ? '#162033' : '#ffffff'"
      :ink="isDarkTheme ? '#090e18' : '#0d1115'"
      :accent="isDarkTheme ? '#4da3ff' : '#0071e3'"
      :cord="isDarkTheme ? '#58a8ff' : '#1e6de8'"
      @action="scrollToRecommendations"
    />

    <!-- Compact Student Constraint Line (reflects latest followup constraints) -->
    <div v-if="snapshot" class="res-profile-line liquid-glass">
      <span>
        {{ snapshot.config.major }} · {{ gradeText }} · 每周 {{ effectiveWeeklyHours }} 小时<template v-if="effectiveHoursOverridden">（按追问更新）</template>
      </span>
      <span v-if="displayConstraints.length" class="res-constraints-inline">
        {{ displayConstraints.slice(0, 3).join(' · ') }}
      </span>
    </div>

    <div v-if="message" class="notice-text">
      <p class="field-error" role="alert">{{ message }}</p>
      <div>
        <button type="button" class="btn btn-secondary" :disabled="!online" @click="() => loadResult()">重新读取</button>
      </div>
    </div>

    <template v-if="completed && result && snapshot">
      <!-- Filter Tabs (matches 07-interview-result.png) -->
      <div id="recommendations-section" class="res-filters">
        <div v-if="teachers.length > 1" class="filter-tabs" role="group" aria-label="按教师筛选">
          <button
            type="button"
            v-press
            class="filter-tab"
            :aria-pressed="activeTeacher === 'all'"
            @click="activeTeacher = 'all'"
          >
            全部教师
          </button>
          <button
            v-for="teacher in teachers"
            :key="teacher.role.id"
            type="button"
            v-press
            class="filter-tab"
            :aria-pressed="activeTeacher === teacher.role.id"
            @click="activeTeacher = teacher.role.id"
          >
            {{ teacher.shortName }}
          </button>
        </div>

        <div class="res-kind-tabs" role="group" aria-label="按依据类型筛选">
          <button
            v-for="kf in KIND_FILTERS"
            :key="kf.value"
            type="button"
            class="res-kind-pill"
            :class="{ 'is-active': activeKind === kf.value }"
            :aria-pressed="activeKind === kf.value"
            @click="activeKind = kf.value"
          >
            {{ kf.label }}
          </button>
        </div>
      </div>

      <!-- Clean Liquid-Glass Recommendation Cards (exact 07-interview-result.png look) -->
      <div v-if="filteredRecommendations.length" v-reveal="`${activeTeacher}-${activeKind}`" class="recommendation-list">
        <article
          v-for="rec in filteredRecommendations"
          :key="rec.item.id"
          class="rec-editorial-card liquid-glass"
        >
          <div class="res-card-top-meta">
            <span class="res-kind-tag">{{ rec.kindText }}</span>
            <button
              v-if="ttsState.supported"
              type="button"
              class="res-tts-btn"
              :aria-label="ttsState.speakingKey === `rec:${rec.item.id}` ? '停止播报' : '语音播报'"
              @click="speakRecommendation(rec)"
            >
              <AppIcon :icon="ttsState.speakingKey === `rec:${rec.item.id}` ? Stop : VolumeUp" />
            </button>
          </div>

          <div v-for="(part, index) in rec.parts" :key="index" class="speech-part" :data-kind="part.kind">
            <span class="speech-label">{{ part.kind }}</span>
            <component :is="index === 0 ? 'h3' : 'p'">
              <HighlightText
                :text="part.text"
                :highlights="rec.item.highlightSpans?.length ? rec.item.highlightSpans : rec.item.highlights"
              />
            </component>
          </div>

          <p class="speech-part meta-text" data-kind="讨论">
            适用条件：<HighlightText :text="rec.item.conditions.join('、') || '暂无记录'" />
          </p>

          <div v-if="rec.item.pendingChecks.length" class="speech-part detail-block" data-kind="问题">
            <span class="meta-text">待核实事项</span>
            <ul class="plain-list">
              <li v-for="check in rec.item.pendingChecks" :key="check" class="meta-text">{{ check }}</li>
            </ul>
          </div>

          <EvidenceLinks
            v-if="rec.item.evidenceIds.length"
            :ids="rec.item.evidenceIds"
            :evidence="evidencePool"
            :remote="mode === 'live'"
            compact
            @open="(ev, evt) => openEvidence(ev, evt, rec.contextNote)"
          />
          <p v-else class="meta-text" style="margin: 0; font-size: 13px;">基于角色经验综合判断</p>

          <div class="recommendation-foot">
            <RouterLink
              v-if="rec.roundNum !== undefined"
              class="btn-inline btn-inline-accent"
              :to="{ name: 'interview', params: { mode, id }, hash: `#turn-${rec.item.turnId}` }"
            >
              <span>回到第 {{ rec.roundNum }} 轮</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
          </div>

          <div v-if="rec.teacher" class="rec-signature">
            <div class="rec-signature-text">
              <span class="rec-signature-name">{{ rec.teacher.role.name }}</span>
              <span class="meta-text topic-dot">{{ rec.teacher.role.expertise }}</span>
            </div>
            <img
              v-if="avatarImage(rec.teacher.role)"
              class="avatar-signature"
              :src="avatarImage(rec.teacher.role)"
              :alt="rec.teacher.role.name"
            />
            <span v-else class="avatar-circle" :class="rec.teacher.avatarClass" aria-hidden="true">
              {{ rec.teacher.shortName.slice(0, 1) || '师' }}
            </span>
          </div>
        </article>
      </div>
      <p v-else class="meta-text">当前筛选条件下暂无建议，可切换「全部教师」查看完整结论。</p>

      <!-- Multi-Teacher Perspectives & Orchestrator Summary -->
      <section v-if="teachers.length > 1" class="section-stack" aria-labelledby="perspectives-heading">
        <div class="top-nav">
          <h2 id="perspectives-heading">多导师观点对比</h2>
          <span v-if="orchestratorMetrics" class="meta-text">
            {{ orchestratorMetrics.converged ? '已收敛' : `共 ${orchestratorMetrics.steps} 步` }}
            <template v-if="orchestratorMetrics.agreementPct !== null"> · 共识 {{ orchestratorMetrics.agreementPct }}%</template>
          </span>
        </div>
        <div class="res-perspectives">
          <article v-for="t in teachers" :key="t.role.id" class="res-perspective-item liquid-glass">
            <div class="res-perspective-head">
              <strong>{{ t.shortName }}</strong>
              <span class="meta-text">{{ t.stanceTag }} · {{ t.turnsCount }} 轮</span>
            </div>
            <p class="res-perspective-claim">“<HighlightText :text="t.keyClaim" />”</p>
          </article>
        </div>
      </section>

      <!-- Actionable Open Questions -->
      <section class="section-stack" aria-labelledby="open-questions">
        <div class="top-nav">
          <h2 id="open-questions">仍待核实的问题</h2>
          <span class="accent-value" style="font-size: 14px">{{ result.openQuestions.length }} 项</span>
        </div>
        <ul v-if="result.openQuestions.length" class="plain-list">
          <li v-for="question in result.openQuestions" :key="question">
            <button
              type="button"
              class="speech-part body-text res-check-item"
              :class="{ 'is-checked': checkedQuestions[question] }"
              data-kind="问题"
              :aria-pressed="Boolean(checkedQuestions[question])"
              @click="toggleCheckQuestion(question)"
            >
              <span class="res-check-mark" aria-hidden="true">
                <AppIcon v-if="checkedQuestions[question]" :icon="Check" />
              </span>
              <span>{{ question }}</span>
            </button>
          </li>
        </ul>
        <p v-else class="meta-text">暂无</p>
      </section>

      <!-- Consolidated RAG Evidence Library -->
      <section v-if="evidenceLibrary.length" id="evidence-library" class="section-stack" aria-labelledby="rag-library-heading">
        <div class="top-nav">
          <h2 id="rag-library-heading">本场参考依据</h2>
          <span class="accent-value" style="font-size: 14px">{{ evidenceLibrary.length }} 份</span>
        </div>
        <div class="res-ev-list">
          <button
            v-for="item in evidenceLibrary"
            :key="item.entry.id"
            type="button"
            class="res-ev-row liquid-glass"
            @click="openEvidence(item.entry, $event)"
          >
            <span class="res-ev-idx">[{{ item.index }}]</span>
            <span class="res-ev-title">{{ item.entry.label || '引用资料' }}</span>
            <span class="res-ev-status" :class="`is-${item.entry.status}`">
              {{ item.entry.status === 'available' ? '可溯源' : item.entry.status === 'restricted' ? '复核中' : '待核验' }}
            </span>
          </button>
        </div>
      </section>

      <!-- Interactive User Feedback Survey -->
      <FeedbackSurveyCard
        :session-key="sessionKey"
        :mode="mode"
        :project-title="projectTitle"
        :turns="snapshot.turns"
        :roles="snapshot.roles"
      />

      <!-- Clean Export Actions -->
      <section id="export-section" class="section-stack">
        <div class="res-export-row">
          <button
            type="button"
            class="btn btn-primary res-export-primary"
            :disabled="Boolean(exportingKind)"
            @click="exportMarkdownReport"
          >
            <AppIcon :icon="DocumentDownload" />
            <span>{{ exportingKind === 'md' ? '导出中…' : '导出报告' }}</span>
          </button>
          <button
            type="button"
            class="btn btn-secondary res-export-sec"
            :disabled="Boolean(exportingKind) || (mode === 'live' && !online)"
            @click="exportJsonArchive"
          >
            <AppIcon :icon="Download" />
            <span>JSON</span>
          </button>
          <button type="button" class="btn btn-secondary res-export-icon" aria-label="打印报告" @click="printReport">
            <AppIcon :icon="Printer" />
          </button>
        </div>
        <p v-if="exportMessage" class="meta-text" role="status">{{ exportMessage }}</p>
      </section>

      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <p v-else-if="!message" class="meta-text" role="status">
      {{ mode === 'live' ? (!online ? '联网后读取结果' : loading ? '正在读取结果…' : '等待读取结果…') : '完成全部轮次后即可查看结果。' }}
    </p>
  </section>
</template>
