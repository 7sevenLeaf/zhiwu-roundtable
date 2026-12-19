<script setup lang="ts">
import { reducedMotion, vPress } from '../../services/motion'
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import gsap from 'gsap'
import {
  AngleDown,
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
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
import type { Evidence, RoleSnapshot, SessionResult } from '../../domain/interview'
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

type ResultTab = 'recs' | 'evidence' | 'feedback'

const router = useRouter()
const replay = computed(() => (props.mode === 'replay' ? findReplayCase(props.id) : undefined))
const localSim = computed(() => (props.mode === 'local' ? getLocalSimulation(props.id) : undefined))
const liveResult = ref<SessionResult>()
const orchestratorTrace = ref<OrchestratorTrace | null>(null)
const loading = ref(false)
const message = ref('')
const exportingKind = ref<'md' | 'json' | null>(null)
const exportMessage = ref('')
const activeTab = ref<ResultTab>('recs')
const activeTeacher = ref<'all' | string>('all')
const checkedQuestions = ref<Record<string, boolean>>({})
const isRecsExpanded = ref(false)
const isAnimatingExpand = ref(false)
const deckIndex = ref(0)
const deckStageRef = ref<HTMLElement | null>(null)
const deckInfoRef = ref<HTMLElement | null>(null)
const cardStackRef = ref<HTMLElement | null>(null)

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
const feedbackScoreBadge = computed(() => {
  const fb = sessionFeedback.value
  if (!fb?.submittedAt) return ''
  const vals = Object.values(fb.ratings)
  return (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(1)
})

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

const interviewQuestion = computed(() => (snapshot.value?.config.goal || '').trim())

const metaSummaryLine = computed(() => {
  const snap = snapshot.value
  if (!snap) return ''
  const parts = [
    snap.config.major,
    gradeText.value,
    `${effectiveWeeklyHours.value}h/周`,
    ...displayConstraints.value,
  ].filter(Boolean)
  return parts.join(' · ')
})

interface TeacherView {
  role: RoleSnapshot
  shortName: string
  stanceTag: string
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
      const rawClaim = recs[0]?.text || fallbackTurnText || theme.angle
      const keyClaim = rawClaim.length > 64 ? `${rawClaim.slice(0, 62)}…` : rawClaim
      return {
        role,
        shortName: role.name.split('·')[0]?.trim() || role.name,
        stanceTag: theme.stanceTag,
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
  return '先锁定最小可行验证步骤，两周后按结果迭代。'
})

const envelopeNote = computed(() => {
  const full = executiveConsensus.value.trim()
  const text = full.length <= 54 ? full : `${full.slice(0, 52).replace(/[，、；：,;:]+$/, '')}…`
  return {
    kicker: '',
    text,
    cta: '直达建议',
  }
})

const allRecommendations = computed(() =>
  (result.value?.recommendations ?? []).map((item) => {
    const teacher = teacherById.value.get(item.roleId)
    const fallbackRole = roleMap.value.get(item.roleId)
    const roundNum = turnRoundNumbers.value.get(item.turnId)
    const speakerName = teacher?.role.name ?? fallbackRole?.name ?? '导师'
    return {
      item,
      teacher,
      roundNum,
      parts: recommendationParts(item.text, item.headline),
      contextNote: roundNum !== undefined ? `${speakerName} · 第 ${roundNum} 轮` : speakerName,
    }
  }),
)

const filteredRecommendations = computed(() =>
  allRecommendations.value.filter(({ item }) =>
    activeTeacher.value === 'all' || item.roleId === activeTeacher.value,
  ),
)

const activeDeckRec = computed(() => {
  const list = filteredRecommendations.value
  if (!list.length) return undefined
  return list[Math.min(deckIndex.value, list.length - 1)]
})

watch([filteredRecommendations, activeTeacher], () => {
  deckIndex.value = 0
})

function animateDeckInfo() {
  if (reducedMotion?.matches || !deckInfoRef.value) return
  gsap.killTweensOf(deckInfoRef.value)
  gsap.fromTo(
    deckInfoRef.value,
    { opacity: 0, y: 12, filter: 'blur(4px)' },
    {
      opacity: 1,
      y: 0,
      filter: 'blur(0px)',
      duration: 0.34,
      ease: 'power3.out',
      clearProps: 'transform,opacity,filter',
    },
  )
}

function goDeck(nextIdx: number) {
  const len = filteredRecommendations.value.length
  if (len <= 1) return
  deckIndex.value = ((nextIdx % len) + len) % len
  void nextTick(animateDeckInfo)
}

function prevDeck() {
  goDeck(deckIndex.value - 1)
}

function nextDeck() {
  goDeck(deckIndex.value + 1)
}

function deckCardStyle(index: number): Record<string, string | number> {
  const len = filteredRecommendations.value.length
  if (len <= 1 || index === deckIndex.value) {
    return {
      zIndex: 3,
      opacity: 1,
      pointerEvents: 'auto',
      transform: 'translateX(0px) translateY(0px) scale(1) rotateY(0deg)',
    }
  }
  const prevIdx = (deckIndex.value - 1 + len) % len
  const nextIdx = (deckIndex.value + 1) % len
  const gapX = typeof window !== 'undefined' && window.innerWidth >= 640 ? 28 : 16
  const liftY = Math.round(gapX * 0.65)
  if (index === prevIdx) {
    return {
      zIndex: 2,
      opacity: 0.92,
      pointerEvents: 'auto',
      transform: `translateX(-${gapX}px) translateY(-${liftY}px) scale(0.85) rotateY(15deg)`,
    }
  }
  if (index === nextIdx) {
    return {
      zIndex: 2,
      opacity: 0.92,
      pointerEvents: 'auto',
      transform: `translateX(${gapX}px) translateY(-${liftY}px) scale(0.85) rotateY(-15deg)`,
    }
  }
  return {
    zIndex: 1,
    opacity: 0,
    pointerEvents: 'none',
    transform: 'translateX(0px) translateY(0px) scale(0.78) rotateY(0deg)',
  }
}

async function toggleRecsExpanded() {
  if (isAnimatingExpand.value) return
  const wantExpand = !isRecsExpanded.value

  if (reducedMotion?.matches) {
    isRecsExpanded.value = wantExpand
    return
  }

  isAnimatingExpand.value = true
  try {
    if (wantExpand) {
      if (deckStageRef.value) {
        await new Promise<void>((resolve) => {
          gsap.to(deckStageRef.value, {
            opacity: 0,
            scale: 0.95,
            y: -10,
            duration: 0.18,
            ease: 'power2.in',
            onComplete: resolve,
          })
        })
      }
      isRecsExpanded.value = true
      await nextTick()
      const cards = cardStackRef.value?.querySelectorAll('.rec-editorial-card')
      if (cards?.length) {
        gsap.fromTo(
          cards,
          { opacity: 0, y: -34, scale: 0.9, rotateX: -7, transformOrigin: '50% 0%' },
          {
            opacity: 1,
            y: 0,
            scale: 1,
            rotateX: 0,
            duration: 0.54,
            stagger: 0.06,
            ease: 'back.out(1.38)',
            clearProps: 'transform,opacity',
          },
        )
      }
    } else {
      const cards = cardStackRef.value?.querySelectorAll('.rec-editorial-card')
      if (cards?.length) {
        await new Promise<void>((resolve) => {
          gsap.to(cards, {
            opacity: 0,
            y: -26,
            scale: 0.92,
            duration: 0.26,
            stagger: { each: 0.036, from: 'end' },
            ease: 'power3.in',
            onComplete: resolve,
          })
        })
      }
      isRecsExpanded.value = false
      await nextTick()
      if (deckStageRef.value) {
        gsap.fromTo(
          deckStageRef.value,
          { opacity: 0, scale: 0.93, y: 14 },
          {
            opacity: 1,
            scale: 1,
            y: 0,
            duration: 0.44,
            ease: 'back.out(1.4)',
            clearProps: 'transform,opacity',
          },
        )
      }
    }
  } finally {
    isAnimatingExpand.value = false
  }
}

function onDeckKeydown(e: KeyboardEvent) {
  if (activeTab.value !== 'recs' || isRecsExpanded.value) return
  const tag = (e.target as HTMLElement | null)?.tagName
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
  if (e.key === 'ArrowLeft') prevDeck()
  else if (e.key === 'ArrowRight') nextDeck()
}

onMounted(() => {
  window.addEventListener('keydown', onDeckKeydown)
})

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

const evidenceAndCheckCount = computed(
  () => evidenceLibrary.value.length + (result.value?.openQuestions.length ?? 0),
)

const orchestratorMetrics = computed(() => {
  const trace = orchestratorTrace.value
  if (!trace) return null
  const batches = trace.parallelBatches ?? []
  const agVals = batches.map((b) => b.agreement).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  return {
    steps: trace.steps,
    converged: trace.converged,
    agreementPct: agVals.length ? Math.round((agVals.reduce((a, b) => a + b, 0) / agVals.length) * 100) : null,
  }
})

let readGeneration = 0
let reading = false
let disposed = false

watch(
  () => [props.mode, props.id] as const,
  () => {
    activeTab.value = 'recs'
    activeTeacher.value = 'all'
    isRecsExpanded.value = false
    deckIndex.value = 0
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
  window.removeEventListener('keydown', onDeckKeydown)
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

function jumpToTeacherRecs(roleId: string) {
  activeTeacher.value = roleId
  activeTab.value = 'recs'
  document.getElementById('result-workspace')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

function scrollToWorkspace() {
  activeTab.value = 'recs'
  document.getElementById('result-workspace')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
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
      canceled: '已取消分享',
      downloaded: '已下载 .md 报告',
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
      downloaded: '已下载 .json 档案',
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
  <section class="result-stage res-compact-stage" aria-labelledby="result-title">
    <!-- Top Signifier Bar -->
    <div class="res-top-bar">
      <RouterLink v-slot="{ href, navigate }" custom :to="{ name: 'interview', params: { mode, id } }">
        <a class="back-link" :href="href" @click="closeDetail() ? $event.preventDefault() : navigate($event)">
          <AppIcon :icon="ArrowLeft" />
          <span>返回对话</span>
        </a>
      </RouterLink>

      <div v-if="completed && result" class="res-top-actions">
        <button
          type="button"
          class="res-tool-pill liquid-glass-pill"
          :disabled="Boolean(exportingKind)"
          aria-label="导出 Markdown 报告"
          @click="exportMarkdownReport"
        >
          <AppIcon :icon="DocumentDownload" />
          <span>{{ exportingKind === 'md' ? '…' : '导出' }}</span>
        </button>
        <button
          type="button"
          class="res-tool-pill liquid-glass-pill"
          :disabled="Boolean(exportingKind) || (mode === 'live' && !online)"
          aria-label="导出 JSON 数据档案"
          @click="exportJsonArchive"
        >
          <AppIcon :icon="Download" />
          <span>JSON</span>
        </button>
        <button
          type="button"
          class="res-tool-pill liquid-glass-pill is-icon"
          aria-label="打印报告"
          @click="printReport"
        >
          <AppIcon :icon="Printer" />
        </button>
      </div>
    </div>

    <p v-if="exportMessage" class="res-toast" role="status">{{ exportMessage }}</p>

    <!-- Tactile String-Tie Envelope Hero -->
    <StringTieEnvelope
      class="result-envelope-hero"
      title-id="result-title"
      :meta="[]"
      title="访谈"
      title-accent="结果"
      :note="envelopeNote"
      :paper="isDarkTheme ? '#162033' : '#ffffff'"
      :ink="isDarkTheme ? '#090e18' : '#0d1115'"
      :accent="isDarkTheme ? '#4da3ff' : '#0071e3'"
      :cord="isDarkTheme ? '#58a8ff' : '#1e6de8'"
      @action="scrollToWorkspace"
    />

    <!-- Separate Liquid-Glass Tinted Blocks for Question & Background -->
    <div v-if="interviewQuestion || metaSummaryLine" class="res-brief-stack">
      <p v-if="interviewQuestion" class="res-tint-block is-question liquid-glass">
        <span class="res-tint-k">问题</span>
        <span>{{ interviewQuestion }}</span>
      </p>
      <p v-if="metaSummaryLine" class="res-tint-block is-context liquid-glass">
        <span class="res-tint-k">背景</span>
        <span>{{ metaSummaryLine }}</span>
      </p>
    </div>

    <div v-if="message" class="notice-text">
      <p class="field-error" role="alert">{{ message }}</p>
      <button type="button" class="btn btn-secondary" :disabled="!online" @click="() => loadResult()">重新读取</button>
    </div>

    <!-- Flat 3-Tab Workspace -->
    <template v-if="completed && result && snapshot">
      <div id="result-workspace" class="res-workspace">
        <nav class="res-tabs" role="tablist" aria-label="结果视图">
          <button
            type="button"
            role="tab"
            class="res-tab-btn"
            :class="{ 'is-active': activeTab === 'recs' }"
            :aria-selected="activeTab === 'recs'"
            @click="activeTab = 'recs'"
          >
            <span>建议</span>
            <em class="res-tab-num">{{ allRecommendations.length }}</em>
          </button>
          <button
            type="button"
            role="tab"
            class="res-tab-btn"
            :class="{ 'is-active': activeTab === 'evidence' }"
            :aria-selected="activeTab === 'evidence'"
            @click="activeTab = 'evidence'"
          >
            <span>对比与依据</span>
            <em v-if="evidenceAndCheckCount" class="res-tab-num">{{ evidenceAndCheckCount }}</em>
          </button>
          <button
            type="button"
            role="tab"
            class="res-tab-btn"
            :class="{ 'is-active': activeTab === 'feedback' }"
            :aria-selected="activeTab === 'feedback'"
            @click="activeTab = 'feedback'"
          >
            <span>{{ feedbackScoreBadge ? `${feedbackScoreBadge}分` : '评价' }}</span>
          </button>
        </nav>

        <!-- TAB 1: Stacked 3D Deck (default) + GSAP Silky Vertical Expand -->
        <div v-if="activeTab === 'recs'" class="res-tab-pane">
          <div class="res-rec-toolbar">
            <div v-if="teachers.length > 1" class="res-teacher-bar" role="group" aria-label="按导师筛选">
              <button
                type="button"
                v-press
                class="res-teacher-tab"
                :class="{ 'is-active': activeTeacher === 'all' }"
                :aria-pressed="activeTeacher === 'all'"
                @click="activeTeacher = 'all'"
              >
                全部
              </button>
              <button
                v-for="teacher in teachers"
                :key="teacher.role.id"
                type="button"
                v-press
                class="res-teacher-tab"
                :class="{ 'is-active': activeTeacher === teacher.role.id }"
                :aria-pressed="activeTeacher === teacher.role.id"
                @click="activeTeacher = teacher.role.id"
              >
                {{ teacher.shortName }}
              </button>
            </div>

            <button
              v-if="filteredRecommendations.length > 1"
              type="button"
              class="res-expand-toggle"
              :class="{ 'is-expanded': isRecsExpanded }"
              :disabled="isAnimatingExpand"
              :aria-expanded="isRecsExpanded"
              @click="toggleRecsExpanded"
            >
              <span>{{ isRecsExpanded ? '收起堆叠' : '展开全部' }}</span>
              <AppIcon :icon="AngleDown" />
            </button>
          </div>

          <template v-if="filteredRecommendations.length">
            <!-- DEFAULT: Borderless Stacked Deck (Left: 3D Avatar Stack, Right: Conclusion bounded to portrait, Bottom: Horizontal 条件/待核) -->
            <div v-if="!isRecsExpanded && activeDeckRec" ref="deckStageRef" class="res-deck-stage">
              <div class="res-deck-hero">
                <div class="res-deck-visual" aria-label="导师头像卡片堆叠">
                  <button
                    v-for="(rec, idx) in filteredRecommendations"
                    :key="rec.item.id"
                    type="button"
                    class="res-deck-card"
                    :style="deckCardStyle(idx)"
                    :aria-label="`切换至${rec.teacher?.shortName ?? '导师'}建议`"
                    @click="goDeck(idx)"
                  >
                    <img
                      v-if="rec.teacher && avatarImage(rec.teacher.role)"
                      :src="avatarImage(rec.teacher.role)"
                      :alt="rec.teacher.role.name"
                      class="res-deck-photo"
                    />
                    <span
                      v-else
                      class="res-deck-fallback"
                      :class="rec.teacher?.avatarClass || 'avatar-teacher-a'"
                    >
                      {{ (rec.teacher?.shortName || '导').slice(0, 1) }}
                    </span>
                  </button>
                </div>

                <div ref="deckInfoRef" class="res-deck-copy">
                  <header class="res-rec-head">
                    <div v-if="activeDeckRec.teacher" class="res-rec-author">
                      <strong class="res-deck-name">{{ activeDeckRec.teacher.shortName }}</strong>
                    </div>

                    <div class="res-rec-tools">
                      <button
                        v-if="ttsState.supported"
                        type="button"
                        class="res-icon-action"
                        :class="{ 'is-active': ttsState.speakingKey === `rec:${activeDeckRec.item.id}` }"
                        :aria-label="ttsState.speakingKey === `rec:${activeDeckRec.item.id}` ? '停止朗读' : '朗读建议'"
                        @click="speakRecommendation(activeDeckRec)"
                      >
                        <AppIcon :icon="ttsState.speakingKey === `rec:${activeDeckRec.item.id}` ? Stop : VolumeUp" />
                      </button>
                      <RouterLink
                        v-if="activeDeckRec.roundNum !== undefined"
                        class="res-jump-link"
                        :to="{ name: 'interview', params: { mode, id }, hash: `#turn-${activeDeckRec.item.turnId}` }"
                      >
                        <span>#{{ activeDeckRec.roundNum }}</span>
                        <AppIcon :icon="ArrowUpRight" />
                      </RouterLink>
                    </div>
                  </header>

                  <div class="res-deck-conclusion">
                    <template v-for="(part, index) in activeDeckRec.parts" :key="index">
                      <h3 v-if="index === 0" class="res-rec-title">
                        <HighlightText
                          :text="part.text"
                          :highlights="activeDeckRec.item.highlightSpans?.length ? activeDeckRec.item.highlightSpans : activeDeckRec.item.highlights"
                        />
                      </h3>
                      <p v-else class="res-rec-body">
                        <HighlightText
                          :text="part.text"
                          :highlights="activeDeckRec.item.highlightSpans?.length ? activeDeckRec.item.highlightSpans : activeDeckRec.item.highlights"
                        />
                      </p>
                    </template>
                  </div>
                </div>
              </div>

              <div
                v-if="activeDeckRec.item.conditions.length || activeDeckRec.item.pendingChecks.length"
                class="res-deck-details-row"
                :class="{ 'is-single': !(activeDeckRec.item.conditions.length && activeDeckRec.item.pendingChecks.length) }"
              >
                <p v-if="activeDeckRec.item.conditions.length" class="res-rec-detail is-blue liquid-glass">
                  <span class="res-rec-k">条件</span>
                  <span><HighlightText :text="activeDeckRec.item.conditions.join(' · ')" /></span>
                </p>

                <p v-if="activeDeckRec.item.pendingChecks.length" class="res-rec-detail is-orange liquid-glass">
                  <span class="res-rec-k">待核</span>
                  <span>{{ activeDeckRec.item.pendingChecks.join('；') }}</span>
                </p>
              </div>

              <EvidenceLinks
                v-if="activeDeckRec.item.evidenceIds.length"
                :ids="activeDeckRec.item.evidenceIds"
                :evidence="evidencePool"
                :remote="mode === 'live'"
                compact
                @open="(ev, evt) => openEvidence(ev, evt, activeDeckRec?.contextNote)"
              />

              <div v-if="filteredRecommendations.length > 1" class="res-deck-footer">
                <div class="res-deck-arrows">
                  <button
                    type="button"
                    class="res-deck-arrow"
                    aria-label="上一位导师建议"
                    @click="prevDeck"
                  >
                    <AppIcon :icon="ArrowLeft" />
                  </button>
                  <button
                    type="button"
                    class="res-deck-arrow"
                    aria-label="下一位导师建议"
                    @click="nextDeck"
                  >
                    <AppIcon :icon="ArrowRight" />
                  </button>
                  <span class="res-deck-counter">{{ deckIndex + 1 }} / {{ filteredRecommendations.length }}</span>
                </div>

                <button
                  type="button"
                  class="res-deck-expand-link"
                  :disabled="isAnimatingExpand"
                  @click="toggleRecsExpanded"
                >
                  <span>竖列展开</span>
                  <AppIcon :icon="AngleDown" />
                </button>
              </div>
            </div>

            <!-- EXPANDED: Vertical Flat Card List (GSAP Spring Cascade) -->
            <div v-else ref="cardStackRef" class="res-card-stack">
              <article
                v-for="rec in filteredRecommendations"
                :key="rec.item.id"
                class="rec-editorial-card liquid-glass"
              >
                <header class="res-rec-head">
                  <div v-if="rec.teacher" class="res-rec-author">
                    <img
                      v-if="avatarImage(rec.teacher.role)"
                      :src="avatarImage(rec.teacher.role)"
                      :alt="rec.teacher.role.name"
                      class="avatar-img avatar-xs"
                    />
                    <span v-else class="avatar-circle avatar-xs" :class="rec.teacher.avatarClass" aria-hidden="true">
                      {{ rec.teacher.shortName.slice(0, 1) }}
                    </span>
                    <strong class="res-rec-name">{{ rec.teacher.shortName }}</strong>
                  </div>

                  <div class="res-rec-tools">
                    <button
                      v-if="ttsState.supported"
                      type="button"
                      class="res-icon-action"
                      :class="{ 'is-active': ttsState.speakingKey === `rec:${rec.item.id}` }"
                      :aria-label="ttsState.speakingKey === `rec:${rec.item.id}` ? '停止朗读' : '朗读建议'"
                      @click="speakRecommendation(rec)"
                    >
                      <AppIcon :icon="ttsState.speakingKey === `rec:${rec.item.id}` ? Stop : VolumeUp" />
                    </button>
                    <RouterLink
                      v-if="rec.roundNum !== undefined"
                      class="res-jump-link"
                      :to="{ name: 'interview', params: { mode, id }, hash: `#turn-${rec.item.turnId}` }"
                    >
                      <span>#{{ rec.roundNum }}</span>
                      <AppIcon :icon="ArrowUpRight" />
                    </RouterLink>
                  </div>
                </header>

                <template v-for="(part, index) in rec.parts" :key="index">
                  <h3 v-if="index === 0" class="res-rec-title">
                    <HighlightText
                      :text="part.text"
                      :highlights="rec.item.highlightSpans?.length ? rec.item.highlightSpans : rec.item.highlights"
                    />
                  </h3>
                  <p v-else class="res-rec-body">
                    <HighlightText
                      :text="part.text"
                      :highlights="rec.item.highlightSpans?.length ? rec.item.highlightSpans : rec.item.highlights"
                    />
                  </p>
                </template>

                <p v-if="rec.item.conditions.length" class="res-rec-detail is-blue liquid-glass">
                  <span class="res-rec-k">条件</span>
                  <span><HighlightText :text="rec.item.conditions.join(' · ')" /></span>
                </p>

                <p v-if="rec.item.pendingChecks.length" class="res-rec-detail is-orange liquid-glass">
                  <span class="res-rec-k">待核</span>
                  <span>{{ rec.item.pendingChecks.join('；') }}</span>
                </p>

                <EvidenceLinks
                  v-if="rec.item.evidenceIds.length"
                  :ids="rec.item.evidenceIds"
                  :evidence="evidencePool"
                  :remote="mode === 'live'"
                  compact
                  @open="(ev, evt) => openEvidence(ev, evt, rec.contextNote)"
                />
              </article>
            </div>
          </template>
          <p v-else class="res-empty-note">当前筛选暂无建议</p>
        </div>

        <!-- TAB 2: Flat Perspectives, Checklist & Evidence -->
        <div v-else-if="activeTab === 'evidence'" class="res-tab-pane">
          <section v-if="teachers.length > 1" class="res-group" aria-label="导师立场">
            <div class="res-group-head">
              <h2>导师立场</h2>
              <span v-if="orchestratorMetrics?.agreementPct !== null && orchestratorMetrics" class="res-group-num">
                共识 {{ orchestratorMetrics.agreementPct }}%
              </span>
            </div>
            <div class="res-group-card liquid-glass">
              <button
                v-for="t in teachers"
                :key="t.role.id"
                type="button"
                class="res-perspective-row"
                @click="jumpToTeacherRecs(t.role.id)"
              >
                <div class="res-perspective-top">
                  <div class="res-rec-author">
                    <img
                      v-if="avatarImage(t.role)"
                      :src="avatarImage(t.role)"
                      :alt="t.role.name"
                      class="avatar-img avatar-xs"
                    />
                    <strong>{{ t.shortName }}</strong>
                    <span class="res-perspective-stance">{{ t.stanceTag }}</span>
                  </div>
                  <span class="res-perspective-go">
                    <span>{{ t.turnsCount }} 轮</span>
                    <AppIcon :icon="ArrowUpRight" />
                  </span>
                </div>
                <p class="res-perspective-claim"><HighlightText :text="t.keyClaim" /></p>
              </button>
            </div>
          </section>

          <section v-if="result.openQuestions.length" class="res-group" aria-label="待核实清单">
            <div class="res-group-head">
              <h2>待核实</h2>
              <span class="res-group-num">{{ result.openQuestions.length }}</span>
            </div>
            <ul class="res-group-card liquid-glass res-check-list">
              <li v-for="question in result.openQuestions" :key="question">
                <button
                  type="button"
                  class="res-check-row"
                  :class="{ 'is-checked': checkedQuestions[question] }"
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
          </section>

          <section v-if="evidenceLibrary.length" class="res-group" aria-label="参考依据">
            <div class="res-group-head">
              <h2>参考依据</h2>
              <span class="res-group-num">{{ evidenceLibrary.length }}</span>
            </div>
            <div class="res-group-card liquid-glass res-ev-list">
              <button
                v-for="item in evidenceLibrary"
                :key="item.entry.id"
                type="button"
                class="res-ev-row"
                @click="openEvidence(item.entry, $event)"
              >
                <span class="res-ev-idx">[{{ item.index }}]</span>
                <span class="res-ev-title">{{ item.entry.label || '引用资料' }}</span>
                <span class="res-ev-dot" :class="`is-${item.entry.status}`" aria-hidden="true" />
                <span class="res-ev-status" :class="`is-${item.entry.status}`">
                  {{ item.entry.status === 'available' ? '可溯源' : item.entry.status === 'restricted' ? '复核中' : '待核验' }}
                </span>
                <AppIcon :icon="ArrowUpRight" />
              </button>
            </div>
          </section>
        </div>

        <!-- TAB 3: Flat Feedback Survey -->
        <div v-else class="res-tab-pane">
          <FeedbackSurveyCard
            :session-key="sessionKey"
            :mode="mode"
            :project-title="projectTitle"
            :turns="snapshot.turns"
            :roles="snapshot.roles"
          />
        </div>
      </div>

      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <p v-else-if="!message" class="res-empty-note" role="status">
      {{ mode === 'live' ? (!online ? '联网后读取结果' : loading ? '正在读取…' : '等待结果…') : '完成后可查看结果' }}
    </p>
  </section>
</template>
