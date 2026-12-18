<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import {
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Check,
  Clock,
  Cpu,
  DocumentDownload,
  Download,
  Layers,
  MessageText,
  Printer,
  Scale,
  ShieldCheck,
  ShieldLock,
  Sparkles,
  Stop,
  Users,
  VolumeUp,
} from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import FeedbackSurveyCard from '../../components/FeedbackSurveyCard.vue'
import HighlightText from '../../components/HighlightText.vue'
import StringTieEnvelope from '../../components/StringTieEnvelope.vue'
import type { Evidence, Recommendation, RoleSnapshot, SessionResult } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import {
  ExportFileError,
  exportInterviewMarkdown,
  shareInterview,
} from '../../services/exportInterview'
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
import { getRoleTheme, type RoleThemeProfile } from '../../services/roleTheme'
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
  if (replay.value) {
    return replay.value.snapshots[replay.value.snapshots.length - 1] ?? replayFrame(replay.value)
  }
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
  findProject(props.mode, props.id)?.title ?? replay.value?.title ?? localSim.value?.title ?? '智晤圆桌结案报告',
)

const modeBadgeLabel = computed(() => {
  if (props.mode === 'live') return '实时服务'
  if (props.mode === 'replay') return '精选演示'
  return '本地模拟'
})

// Merge base evidence pool with live prefetched cache so Live cards display full provenance immediately
const evidencePool = computed<Evidence[]>(() => {
  const base = replay.value?.evidence ?? localSim.value?.evidence ?? result.value?.evidenceIndex ?? []
  if (props.mode !== 'live') return base

  const byId = new Map<string, Evidence>()
  for (const item of base) byId.set(item.id, item)

  const prefix = `${props.id}::`
  for (const [cacheKey, cached] of Object.entries(liveEvidenceCache)) {
    if (!cacheKey.startsWith(prefix)) continue
    const existing = byId.get(cached.id)
    if (!existing || (!existing.excerpt && cached.excerpt) || (!existing.sourceUrl && cached.sourceUrl) || (!existing.label && cached.label)) {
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

const roleMap = computed(() =>
  new Map(snapshot.value?.roles.map((role) => [role.id, role]) ?? []),
)

const totalRoundsText = computed(() => {
  const snap = snapshot.value
  if (!snap) return '圆桌档案'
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

interface TeacherProfileView {
  role: RoleSnapshot
  shortName: string
  theme: RoleThemeProfile
  recommendations: Recommendation[]
  turnsCount: number
  citedCount: number
  keyClaim: string
}

const teachers = computed<TeacherProfileView[]>(() => {
  const snap = snapshot.value
  if (!snap) return []
  return snap.roles
    .filter((role) => role.type === 'teacher')
    .map((role) => {
      const theme = getRoleTheme(role.id, role.name, role.expertise)
      const recs = result.value?.recommendations.filter((item) => item.roleId === role.id) ?? []
      const roleTurns = snap.turns.filter((turn) => turn.roleId === role.id)
      const cited = new Set<string>()
      for (const t of roleTurns) t.decision.evidenceIds.forEach((id) => cited.add(id))
      for (const r of recs) r.evidenceIds.forEach((id) => cited.add(id))

      const fallbackTurnText = roleTurns.at(-1)?.text ?? ''
      const keyClaim = recs[0]?.text
        || (fallbackTurnText.length > 96 ? `${fallbackTurnText.slice(0, 96)}…` : fallbackTurnText)
        || theme.angle

      return {
        role,
        shortName: role.name.split('·')[0]?.trim() || role.name,
        theme,
        recommendations: recs,
        turnsCount: roleTurns.length,
        citedCount: cited.size,
        keyClaim,
      }
    })
})

const teacherById = computed(() => new Map(teachers.value.map((t) => [t.role.id, t])))

// Executive consensus summary for the envelope & consensus banner (NEVER openQuestions[0]!)
const executiveConsensus = computed(() => {
  const recs = result.value?.recommendations ?? []
  const synthesis = recs.find((r) => r.kind === 'model_inference')
  const factFirst = recs.find((r) => r.kind === 'fact')
  const top = synthesis ?? factFirst ?? recs[0]
  if (top) return top.text
  if (result.value?.reportSummary?.coreThesis) return result.value.reportSummary.coreThesis
  return '各位导师已完成多视角推演，请先锁定一个两周内可验证的最小行动闭环，再根据真实反馈迭代下一阶段投入。'
})

const stateChangeHighlights = computed(() => {
  const snap = snapshot.value
  if (!snap) return []
  const out: Array<{ round: number; field: string; after: string }> = []
  for (const turn of snap.turns) {
    for (const sc of turn.stateChanges) {
      out.push({
        round: turn.round ?? turn.seq,
        field: sc.field,
        after: typeof sc.after === 'string' ? sc.after : JSON.stringify(sc.after),
      })
    }
  }
  return out
})

const verifiedEvidenceCount = computed(() =>
  evidenceLibrary.value.filter((item) => item.entry.status === 'available').length,
)

const restrictedEvidenceCount = computed(() =>
  evidenceLibrary.value.filter((item) => item.entry.status === 'restricted').length,
)

const pendingEvidenceCount = computed(() =>
  evidenceLibrary.value.filter((item) => item.entry.status === 'pending').length,
)

const envelopeSummaryText = computed(() => {
  const full = executiveConsensus.value.trim()
  if (full.length <= 78) return full
  const cut = full.slice(0, 76).replace(/[，、；：,;:]+$/, '')
  return `${cut}…`
})

const envelopeNote = computed(() => ({
  kicker: '核心共识与首步行动',
  text: envelopeSummaryText.value,
  cta: '直达行动建议',
  badges: [
    `${teachers.value.length} 位导师交锋`,
    `${verifiedEvidenceCount.value} 份官方可溯源`,
    `${result.value?.recommendations.length ?? 0} 条行动建议`,
  ],
  hint: '点击蓝扣拆阅结案摘要 · 可拖拽蓝绳',
}))

interface EnrichedRecommendation {
  item: Recommendation
  teacher?: TeacherProfileView
  theme: RoleThemeProfile
  roundNum?: number
  kindLabel: string
  kindTone: 'is-fact' | 'is-opinion' | 'is-inference'
  contextNote: string
}

const KIND_FILTERS: ReadonlyArray<{ value: 'all' | Recommendation['kind']; label: string }> = [
  { value: 'all', label: '全部依据类型' },
  { value: 'fact', label: '客观事实依据' },
  { value: 'role_opinion', label: '导师专业观点' },
  { value: 'model_inference', label: '综合画像推演' },
]

function kindMeta(kind: Recommendation['kind']): { label: string; tone: 'is-fact' | 'is-opinion' | 'is-inference' } {
  if (kind === 'fact') return { label: '客观事实依据', tone: 'is-fact' }
  if (kind === 'model_inference') return { label: '综合画像推演', tone: 'is-inference' }
  return { label: '导师专业观点', tone: 'is-opinion' }
}

const allRecommendations = computed<EnrichedRecommendation[]>(() => {
  const recs = result.value?.recommendations ?? []
  return recs.map((item) => {
    const teacher = teacherById.value.get(item.roleId)
    const fallbackRole = roleMap.value.get(item.roleId)
    const theme = teacher?.theme ?? getRoleTheme(item.roleId, fallbackRole?.name, fallbackRole?.expertise)
    const roundNum = turnRoundNumbers.value.get(item.turnId)
    const meta = kindMeta(item.kind)
    const speakerName = teacher?.role.name ?? fallbackRole?.name ?? '圆桌导师'
    const contextNote = roundNum !== undefined
      ? `${speakerName} · 第 ${roundNum} 轮建议引证`
      : `${speakerName} · 结案建议引证`

    return {
      item,
      teacher,
      theme,
      roundNum,
      kindLabel: meta.label,
      kindTone: meta.tone,
      contextNote,
    }
  })
})

const filteredRecommendations = computed(() =>
  allRecommendations.value.filter(({ item }) => {
    if (activeTeacher.value !== 'all' && item.roleId !== activeTeacher.value) return false
    if (activeKind.value !== 'all' && item.kind !== activeKind.value) return false
    return true
  }),
)

interface EvidenceLibraryEntry {
  index: number
  entry: Evidence
  domain: string
  citations: Array<{ roleId: string; roleName: string; accent: string; rounds: number[] }>
  contextNote: string
}

function extractDomain(url?: string): string {
  if (!url) return ''
  try {
    return new URL(url).hostname.replace(/^www\./i, '')
  } catch {
    return ''
  }
}

const evidenceLibrary = computed<EvidenceLibraryEntry[]>(() => {
  const map = new Map<string, Evidence>()
  for (const item of result.value?.evidenceIndex ?? []) map.set(item.id, item)
  for (const item of evidencePool.value) {
    const existing = map.get(item.id)
    if (!existing || (!existing.excerpt && item.excerpt) || (!existing.sourceUrl && item.sourceUrl) || (!existing.label && item.label)) {
      map.set(item.id, item)
    }
  }
  for (const rec of result.value?.recommendations ?? []) {
    for (const id of rec.evidenceIds) {
      if (!map.has(id)) map.set(id, { id, status: 'pending' })
    }
  }
  for (const turn of snapshot.value?.turns ?? []) {
    for (const id of turn.decision.evidenceIds) {
      if (!map.has(id)) map.set(id, { id, status: 'pending' })
    }
  }

  // Build citation backlinks (which teachers & rounds referenced each evidence ID)
  const backlinks = new Map<string, Map<string, Set<number>>>()
  const addCite = (evId: string, roleId: string, round?: number) => {
    let byRole = backlinks.get(evId)
    if (!byRole) {
      byRole = new Map()
      backlinks.set(evId, byRole)
    }
    let rounds = byRole.get(roleId)
    if (!rounds) {
      rounds = new Set()
      byRole.set(roleId, rounds)
    }
    if (typeof round === 'number') rounds.add(round)
  }

  for (const turn of snapshot.value?.turns ?? []) {
    const r = turn.round ?? turn.seq
    for (const evId of turn.decision.evidenceIds) addCite(evId, turn.roleId, r)
  }
  for (const rec of result.value?.recommendations ?? []) {
    const r = turnRoundNumbers.value.get(rec.turnId)
    for (const evId of rec.evidenceIds) addCite(evId, rec.roleId, r)
  }

  return [...map.values()].map((entry, idx) => {
    const citeMap = backlinks.get(entry.id)
    const citations: EvidenceLibraryEntry['citations'] = []
    if (citeMap) {
      for (const [roleId, roundsSet] of citeMap.entries()) {
        const role = roleMap.value.get(roleId)
        const shortName = (role?.name || roleId).split('·')[0]?.trim() || roleId
        const theme = getRoleTheme(roleId, role?.name, role?.expertise)
        citations.push({
          roleId,
          roleName: shortName,
          accent: theme.accent,
          rounds: [...roundsSet].sort((a, b) => a - b),
        })
      }
    }
    const contextNote = citations.length
      ? `被 ${citations.map((c) => (c.rounds.length ? `${c.roleName}（第${c.rounds.join('/')}轮）` : c.roleName)).join('、')} 引用`
      : '本场 RAG 溯源资料库'

    return {
      index: idx + 1,
      entry,
      domain: extractDomain(entry.sourceUrl),
      citations,
      contextNote,
    }
  })
})

const orchestratorMetrics = computed(() => {
  const trace = orchestratorTrace.value
  if (!trace) return null
  const batches = trace.parallelBatches ?? []
  const agVals = batches.map((b) => b.agreement).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  const distVals = batches.map((b) => b.distinctness).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  const agreementPct = agVals.length ? Math.round((agVals.reduce((a, b) => a + b, 0) / agVals.length) * 100) : null
  const distinctnessPct = distVals.length ? Math.round((distVals.reduce((a, b) => a + b, 0) / distVals.length) * 100) : null

  const topologyMap: Record<string, string> = {
    supervisor: '主控协调（Supervisor）',
    selector: '智能点名（Selector）',
    parallel_fanout: '并行发散聚合（Parallel）',
    swarm: '多智能体协作（Swarm）',
    legacy: '标准顺位调度',
  }

  return {
    topologyLabel: topologyMap[trace.topology] ?? trace.topology,
    wavesCount: trace.speakerGateLog?.length ?? trace.steps,
    steps: trace.steps,
    converged: trace.converged,
    emotionEscalated: Boolean(trace.emotionEscalated || trace.speakerGateLog?.some((w) => w.emotionEscalated)),
    agreementPct,
    distinctnessPct,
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
    resetHeaderState(`${projectTitle.value} · 结案报告`)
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
    if (!activeLiveBaseUrl()) {
      await probeLiveBaseUrl().catch(() => '')
    }
    if (ticket !== readGeneration) return
    const current = snapshot.value ?? await getLiveSnapshot(id)
    if (ticket !== readGeneration) return
    rememberLiveSnapshot(current)
    if (current.status !== 'completed') {
      await router.replace({ name: 'interview', params: { mode: 'live', id } })
      return
    }
    const [next, trace] = await Promise.all([
      getLiveResult(current),
      getLiveOrchestrator(id),
    ])
    if (ticket !== readGeneration) return
    liveResult.value = next
    orchestratorTrace.value = trace

    const idsToPrefetch = Array.from(
      new Set([
        ...next.evidenceIndex.map((e) => e.id),
        ...next.recommendations.flatMap((r) => r.evidenceIds),
      ]),
    )
    if (idsToPrefetch.length) {
      void prefetchLiveEvidence(id, idsToPrefetch)
    }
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

function speakRecommendation(rec: EnrichedRecommendation) {
  const key = `rec:${rec.item.id}`
  const name = rec.teacher?.shortName ?? '导师'
  const text = `${name}建议：${rec.item.text}`
  toggleSpeak(key, text, rec.item.roleId, rec.teacher?.role.name)
}

function speakTeacherPerspective(teacher: TeacherProfileView) {
  const key = `perspective:${teacher.role.id}`
  const text = `${teacher.shortName}，${teacher.theme.stanceTag}。核心观点：${teacher.keyClaim}`
  toggleSpeak(key, text, teacher.role.id, teacher.role.name)
}

function scrollToSection(id: string) {
  document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}

function focusTeacherFilter(roleId: string) {
  activeTeacher.value = activeTeacher.value === roleId ? 'all' : roleId
  scrollToSection('recommendations-section')
}

function toggleCheckQuestion(question: string) {
  checkedQuestions.value = {
    ...checkedQuestions.value,
    [question]: !checkedQuestions.value[question],
  }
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
      downloaded: '已下载阅读版 Markdown 报告（.md）',
      shared: '已调起系统分享 Markdown 报告',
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
      downloaded: '已下载完整结构化数据档案（.json）',
      shared: '已调起系统分享数据档案',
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
  <section class="result-stage result-editorial-stage" aria-labelledby="result-title">
    <div class="result-topbar-row">
      <RouterLink v-slot="{ href, navigate }" custom :to="{ name: 'interview', params: { mode, id } }">
        <a class="back-link result-back-pill" :href="href" @click="closeDetail() ? $event.preventDefault() : navigate($event)">
          <AppIcon :icon="ArrowLeft" />
          <span>返回圆桌对话</span>
        </a>
      </RouterLink>

      <div class="result-top-badges">
        <span class="surface-pill">{{ modeBadgeLabel }}</span>
        <button
          v-if="completed && result"
          type="button"
          class="surface-pill result-jump-pill"
          @click="scrollToSection('evidence-library')"
        >
          <AppIcon :icon="BookOpen" />
          <span>RAG 依据 ({{ evidenceLibrary.length }})</span>
        </button>
        <button
          v-if="completed && result"
          type="button"
          class="surface-pill result-jump-pill"
          @click="scrollToSection('export-section')"
        >
          <AppIcon :icon="Download" />
          <span>导出报告</span>
        </button>
      </div>
    </div>

    <!-- Executive Closing Envelope Hero -->
    <StringTieEnvelope
      class="result-envelope-hero"
      title-id="result-title"
      :meta="['智晤圆桌', totalRoundsText, `${teachers.length || 0}位导师 · ${evidenceLibrary.length}份依据`]"
      title="结案"
      title-accent="报告"
      :topic="snapshot?.config.goal || ''"
      :note="envelopeNote"
      :paper="isDarkTheme ? '#162033' : '#ffffff'"
      :ink="isDarkTheme ? '#090e18' : '#0d1115'"
      :accent="isDarkTheme ? '#4da3ff' : '#0071e3'"
      :cord="isDarkTheme ? '#58a8ff' : '#1e6de8'"
      @action="scrollToSection('recommendations-section')"
    />

    <!-- Student Persona Snapshot Strip -->
    <div v-if="snapshot" class="result-persona-strip surface-card" aria-label="学生画像约束摘要">
      <div class="result-persona-main">
        <span class="result-persona-badge">
          {{ snapshot.config.major }} · {{ gradeText }} · 每周 {{ effectiveWeeklyHours }} 小时<template v-if="effectiveHoursOverridden">（已按追问更新）</template>
        </span>
        <p v-if="snapshot.config.background" class="result-persona-bg">
          {{ snapshot.config.background }}
        </p>
      </div>
      <div v-if="displayConstraints.length || snapshot.config.courses?.length" class="result-persona-tags">
        <span v-for="c in displayConstraints.slice(0, 4)" :key="c" class="result-constraint-chip">
          约束：{{ c }}
        </span>
        <span v-for="course in (snapshot.config.courses ?? []).slice(0, 4)" :key="course" class="result-course-chip">
          {{ course }}
        </span>
      </div>
    </div>

    <div v-if="message" class="notice-text">
      <p class="field-error" role="alert">{{ message }}</p>
      <div>
        <button type="button" class="btn btn-secondary" :disabled="!online" @click="() => loadResult()">重新读取</button>
      </div>
    </div>

    <template v-if="completed && result && snapshot">
      <!-- 1. Multi-Teacher Consensus & Divergence Comparison -->
      <section id="perspectives-section" class="report-section" aria-labelledby="perspectives-heading">
        <div class="report-section-head">
          <div>
            <span class="report-kicker">
              <AppIcon :icon="Scale" />
              <span>多视角交叉印证</span>
            </span>
            <h2 id="perspectives-heading" class="report-section-title">多导师观点共识与分歧对比</h2>
          </div>
          <span class="surface-pill">
            <AppIcon :icon="Users" />
            <span>{{ teachers.length }} 位差异化导师</span>
          </span>
        </div>

        <div class="consensus-divergence-banner surface-card">
          <div class="cd-block is-consensus">
            <span class="cd-label">核心共识与行动收敛</span>
            <p class="cd-text">
              <HighlightText
                :text="executiveConsensus"
                :highlights="result.highlightSpans?.length ? result.highlightSpans : result.highlights"
              />
            </p>
            <p v-if="snapshot.convergenceNote" class="meta-text" style="margin-top: 6px">
              {{ snapshot.convergenceNote }}
            </p>
          </div>
          <div class="cd-block is-divergence">
            <span class="cd-label">立场碰撞与关键认知转折</span>
            <div class="cd-stance-row">
              <span
                v-for="t in teachers"
                :key="`st-${t.role.id}`"
                class="cd-stance-pill"
                :style="{
                  '--role-accent': t.theme.accent,
                  '--role-soft': isDarkTheme ? t.theme.darkSoftBg : t.theme.softBg,
                  '--role-border': t.theme.border,
                }"
              >
                <i class="cd-stance-dot" aria-hidden="true" />
                <span>{{ t.shortName }} · {{ t.theme.stanceTag }}</span>
              </span>
            </div>
            <ul v-if="stateChangeHighlights.length" class="cd-pivot-list">
              <li v-for="(sc, idx) in stateChangeHighlights.slice(0, 3)" :key="idx">
                <span class="cd-pivot-round">第{{ sc.round }}轮</span>
                <span><strong>{{ sc.field }}</strong>：{{ sc.after }}</span>
              </li>
            </ul>
          </div>
        </div>

        <div class="perspective-grid">
          <article
            v-for="teacher in teachers"
            :key="teacher.role.id"
            class="perspective-card surface-card"
            :class="{ 'is-filtered': activeTeacher === teacher.role.id }"
            :style="{
              '--role-accent': teacher.theme.accent,
              '--role-soft': isDarkTheme ? teacher.theme.darkSoftBg : teacher.theme.softBg,
              '--role-border': teacher.theme.border,
            }"
          >
            <div class="perspective-card-top">
              <div class="perspective-identity">
                <img
                  v-if="avatarImage(teacher.role)"
                  :src="avatarImage(teacher.role)"
                  :alt="teacher.role.name"
                  class="perspective-avatar"
                />
                <span v-else class="perspective-avatar-fallback" aria-hidden="true">
                  {{ teacher.shortName.slice(0, 1) }}
                </span>
                <div class="perspective-meta">
                  <strong class="perspective-name">{{ teacher.role.name }}</strong>
                  <span class="role-stance-pill">{{ teacher.theme.stanceTag }}</span>
                </div>
              </div>

              <button
                v-if="ttsState.supported"
                type="button"
                class="tts-mini-btn"
                :class="{ 'is-speaking': ttsState.speakingKey === `perspective:${teacher.role.id}` }"
                :aria-label="ttsState.speakingKey === `perspective:${teacher.role.id}` ? '停止朗读' : `用${teacher.theme.voiceProfile.toneLabel}声线朗读${teacher.shortName}观点`"
                :title="`声线：${teacher.theme.voiceProfile.toneLabel}`"
                @click="speakTeacherPerspective(teacher)"
              >
                <AppIcon :icon="ttsState.speakingKey === `perspective:${teacher.role.id}` ? Stop : VolumeUp" />
              </button>
            </div>

            <p class="perspective-angle">
              <strong>切入点：</strong>{{ teacher.theme.angle }}
            </p>
            <p class="perspective-claim">
              <span class="perspective-claim-text">“<HighlightText :text="teacher.keyClaim" />”</span>
            </p>

            <div class="perspective-foot">
              <span class="perspective-stats">
                发言 {{ teacher.turnsCount }} 轮 · 建议 {{ teacher.recommendations.length }} 条 · 引证 {{ teacher.citedCount }} 份
              </span>
              <button
                type="button"
                class="perspective-filter-link"
                @click="focusTeacherFilter(teacher.role.id)"
              >
                <span>{{ activeTeacher === teacher.role.id ? '查看全部' : '只看建议' }}</span>
                <AppIcon :icon="ArrowRight" />
              </button>
            </div>
          </article>
        </div>

        <!-- Live Orchestrator Replay Summary (only when live trace is available) -->
        <div v-if="mode === 'live' && orchestratorMetrics" class="orchestrator-replay-card surface-card">
          <div class="orch-replay-head">
            <div class="orch-replay-title">
              <AppIcon :icon="Cpu" />
              <strong>圆桌控场与调度回放摘要</strong>
              <span class="orch-topo-badge">{{ orchestratorMetrics.topologyLabel }}</span>
            </div>
            <div class="orch-replay-pills">
              <span class="surface-pill">举手评估 {{ orchestratorMetrics.wavesCount }} 波次</span>
              <span class="surface-pill">{{ orchestratorMetrics.converged ? '自然收敛' : '按轮次结束' }}</span>
              <span v-if="orchestratorMetrics.emotionEscalated" class="orch-emotion-pill">
                已触发情绪护航
              </span>
            </div>
          </div>

          <div
            v-if="orchestratorMetrics.agreementPct !== null || orchestratorMetrics.distinctnessPct !== null"
            class="orch-metrics-grid"
          >
            <div v-if="orchestratorMetrics.agreementPct !== null" class="orch-metric-box">
              <div class="orch-metric-head">
                <span>多导师共识度（Agreement）</span>
                <strong>{{ orchestratorMetrics.agreementPct }}%</strong>
              </div>
              <div class="orch-metric-track">
                <div class="orch-metric-fill is-agreement" :style="{ width: `${orchestratorMetrics.agreementPct}%` }" />
              </div>
            </div>

            <div v-if="orchestratorMetrics.distinctnessPct !== null" class="orch-metric-box">
              <div class="orch-metric-head">
                <span>观点区分度（Distinctness）</span>
                <strong>{{ orchestratorMetrics.distinctnessPct }}%</strong>
              </div>
              <div class="orch-metric-track">
                <div class="orch-metric-fill is-distinct" :style="{ width: `${orchestratorMetrics.distinctnessPct}%` }" />
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- 2. Role-Themed & Kind-Badged Action Recommendations -->
      <section id="recommendations-section" class="report-section" aria-labelledby="recommendations-heading">
        <div class="report-section-head">
          <div>
            <span class="report-kicker">
              <AppIcon :icon="Layers" />
              <span>分角色与依据类型沉淀</span>
            </span>
            <h2 id="recommendations-heading" class="report-section-title">
              可执行行动建议（{{ filteredRecommendations.length }} / {{ allRecommendations.length }}）
            </h2>
          </div>
        </div>

        <div class="report-filters-stack">
          <div v-if="teachers.length > 1" class="report-filter-row" role="group" aria-label="按导师筛选建议">
            <button
              type="button"
              class="report-filter-pill"
              :class="{ 'is-active': activeTeacher === 'all' }"
              :aria-pressed="activeTeacher === 'all'"
              @click="activeTeacher = 'all'"
            >
              全部导师
            </button>
            <button
              v-for="teacher in teachers"
              :key="`tf-${teacher.role.id}`"
              type="button"
              class="report-filter-pill"
              :class="{ 'is-active': activeTeacher === teacher.role.id }"
              :aria-pressed="activeTeacher === teacher.role.id"
              :style="{ '--pill-dot': teacher.theme.accent }"
              @click="activeTeacher = teacher.role.id"
            >
              <i class="report-filter-dot" aria-hidden="true" />
              <span>{{ teacher.shortName }}</span>
            </button>
          </div>

          <div class="report-filter-row" role="group" aria-label="按依据类型筛选建议">
            <button
              v-for="kf in KIND_FILTERS"
              :key="kf.value"
              type="button"
              class="report-filter-pill is-subtle"
              :class="{ 'is-active': activeKind === kf.value }"
              :aria-pressed="activeKind === kf.value"
              @click="activeKind = kf.value"
            >
              {{ kf.label }}
            </button>
          </div>
        </div>

        <div v-if="filteredRecommendations.length" class="rec-editorial-grid">
          <article
            v-for="rec in filteredRecommendations"
            :key="rec.item.id"
            class="rec-editorial-card liquid-glass"
            :style="{
              '--role-accent': rec.theme.accent,
              '--role-soft': isDarkTheme ? rec.theme.darkSoftBg : rec.theme.softBg,
              '--role-border': rec.theme.border,
            }"
          >
            <div class="rec-card-topbar">
              <div class="rec-card-badges">
                <span class="rec-kind-badge" :class="rec.kindTone">
                  <AppIcon
                    :icon="rec.item.kind === 'fact' ? ShieldCheck : rec.item.kind === 'model_inference' ? Sparkles : MessageText"
                  />
                  <span>{{ rec.kindLabel }}</span>
                </span>
                <span v-if="rec.roundNum !== undefined" class="rec-round-badge">
                  第 {{ rec.roundNum }} 轮
                </span>
              </div>

              <button
                v-if="ttsState.supported"
                type="button"
                class="tts-pill-btn"
                :class="{ 'is-speaking': ttsState.speakingKey === `rec:${rec.item.id}` }"
                :aria-label="ttsState.speakingKey === `rec:${rec.item.id}` ? '停止语音播报' : '语音播报此建议'"
                :title="`声线：${rec.theme.voiceProfile.toneLabel}`"
                @click="speakRecommendation(rec)"
              >
                <AppIcon :icon="ttsState.speakingKey === `rec:${rec.item.id}` ? Stop : VolumeUp" />
                <span>{{ ttsState.speakingKey === `rec:${rec.item.id}` ? '停止播报' : '语音播报' }}</span>
              </button>
            </div>

            <h3 class="rec-card-headline">
              <HighlightText
                :text="rec.item.text"
                :highlights="rec.item.highlightSpans?.length ? rec.item.highlightSpans : rec.item.highlights"
              />
            </h3>

            <div v-if="rec.item.conditions.length" class="rec-conditions">
              <span class="rec-sub-label">适用条件</span>
              <div class="rec-condition-chips">
                <span v-for="cond in rec.item.conditions" :key="cond" class="rec-condition-chip">
                  <HighlightText :text="cond" />
                </span>
              </div>
            </div>

            <div v-if="rec.item.pendingChecks.length" class="rec-pending-box">
              <span class="rec-sub-label">执行前待核实</span>
              <ul class="rec-pending-list">
                <li v-for="check in rec.item.pendingChecks" :key="check">{{ check }}</li>
              </ul>
            </div>

            <div class="rec-evidence-wrap">
              <EvidenceLinks
                v-if="rec.item.evidenceIds.length"
                :ids="rec.item.evidenceIds"
                :evidence="evidencePool"
                :remote="mode === 'live'"
                :accent="rec.theme.accent"
                @open="(ev, evt) => openEvidence(ev, evt, rec.contextNote)"
              />
              <div v-else class="rec-experience-note">
                <AppIcon :icon="Sparkles" />
                <span>基于本场角色经验与画像特征综合判断</span>
              </div>
            </div>

            <footer class="rec-card-footer">
              <div class="rec-author">
                <img
                  v-if="rec.teacher && avatarImage(rec.teacher.role)"
                  :src="avatarImage(rec.teacher.role)"
                  :alt="rec.teacher.role.name"
                  class="rec-author-avatar"
                />
                <span v-else class="rec-author-fallback" aria-hidden="true">
                  {{ (rec.teacher?.shortName || '师').slice(0, 1) }}
                </span>
                <div class="rec-author-info">
                  <strong>{{ rec.teacher?.role.name ?? rec.item.roleId }}</strong>
                  <span class="role-stance-pill">{{ rec.theme.stanceTag }}</span>
                </div>
              </div>

              <RouterLink
                v-if="rec.roundNum !== undefined"
                class="rec-turn-link"
                :to="{ name: 'interview', params: { mode, id }, hash: `#turn-${rec.item.turnId}` }"
              >
                <span>回到第 {{ rec.roundNum }} 轮原话</span>
                <AppIcon :icon="ArrowRight" />
              </RouterLink>
            </footer>
          </article>
        </div>

        <p v-else class="report-empty-tip surface-card">
          当前筛选条件下暂无对应行动建议，可切换「全部导师」或「全部依据类型」查看完整结论。
        </p>
      </section>

      <!-- 3. Actionable Open Questions Checklist -->
      <section class="report-section" aria-labelledby="open-questions">
        <div class="report-section-head">
          <div>
            <span class="report-kicker">
              <AppIcon :icon="Clock" />
              <span>执行前核验清单</span>
            </span>
            <h2 id="open-questions" class="report-section-title">仍待核实的关键问题</h2>
          </div>
          <span class="surface-pill">{{ result.openQuestions.length }} 项</span>
        </div>

        <ul v-if="result.openQuestions.length" class="open-check-list">
          <li v-for="(question, idx) in result.openQuestions" :key="question">
            <button
              type="button"
              class="open-check-card surface-card"
              :class="{ 'is-checked': checkedQuestions[question] }"
              :aria-pressed="Boolean(checkedQuestions[question])"
              @click="toggleCheckQuestion(question)"
            >
              <span class="open-check-box" aria-hidden="true">
                <AppIcon v-if="checkedQuestions[question]" :icon="Check" />
                <span v-else>{{ idx + 1 }}</span>
              </span>
              <span class="open-check-text">{{ question }}</span>
            </button>
          </li>
        </ul>
        <p v-else class="report-empty-tip surface-card">本场关键假设已全部澄清，暂无遗留待核实问题。</p>
      </section>

      <!-- 4. Consolidated RAG Evidence Traceability Library -->
      <section id="evidence-library" class="report-section" aria-labelledby="rag-library-heading">
        <div class="report-section-head">
          <div>
            <span class="report-kicker">
              <AppIcon :icon="BookOpen" />
              <span>出处可查 · 合规留痕</span>
            </span>
            <h2 id="rag-library-heading" class="report-section-title">本场 RAG 证据溯源库</h2>
          </div>
          <div class="rag-summary-pills">
            <span class="rag-status-pill is-available">
              <AppIcon :icon="ShieldCheck" />
              <span>官方可溯源 {{ verifiedEvidenceCount }} 份</span>
            </span>
            <span v-if="restrictedEvidenceCount" class="rag-status-pill is-restricted">
              <AppIcon :icon="ShieldLock" />
              <span>授权复核 {{ restrictedEvidenceCount }} 份</span>
            </span>
            <span v-if="pendingEvidenceCount" class="rag-status-pill is-pending">
              <AppIcon :icon="Clock" />
              <span>检索中 {{ pendingEvidenceCount }} 份</span>
            </span>
          </div>
        </div>

        <div v-if="evidenceLibrary.length" class="rag-library-grid">
          <button
            v-for="item in evidenceLibrary"
            :key="item.entry.id"
            type="button"
            class="rag-library-card surface-card"
            :class="`is-${item.entry.status}`"
            @click="openEvidence(item.entry, $event, item.contextNote)"
          >
            <div class="rag-lib-top">
              <span class="rag-cite-index">[{{ item.index }}]</span>
              <span class="rag-status-pill" :class="`is-${item.entry.status}`">
                <AppIcon
                  :icon="item.entry.status === 'available' ? ShieldCheck : item.entry.status === 'restricted' ? ShieldLock : Clock"
                />
                <span>
                  {{
                    item.entry.status === 'available'
                      ? '官方可溯源'
                      : item.entry.status === 'restricted'
                        ? '授权复核中'
                        : '检索中'
                  }}
                </span>
              </span>
              <span v-if="item.domain" class="rag-domain-chip">{{ item.domain }}</span>
              <span class="rag-lib-arrow" aria-hidden="true">
                <AppIcon :icon="ArrowUpRight" />
              </span>
            </div>

            <strong class="rag-lib-title">{{ item.entry.label || '引用资料' }}</strong>
            <p v-if="item.entry.locator" class="rag-lib-locator">{{ item.entry.locator }}</p>
            <p v-if="item.entry.excerpt" class="rag-lib-excerpt">“{{ item.entry.excerpt }}”</p>
            <p v-else-if="item.entry.status === 'restricted'" class="rag-lib-excerpt is-compliance">
              内部教学/调研复盘语料 · 遵守版权与隐私合规边界，点击查看说明
            </p>

            <div v-if="item.citations.length" class="rag-lib-citations">
              <span class="rag-lib-cite-label">引用出处：</span>
              <span
                v-for="cite in item.citations"
                :key="`${item.entry.id}-${cite.roleId}`"
                class="rag-lib-cite-chip"
                :style="{ '--cite-accent': cite.accent }"
              >
                <i aria-hidden="true" />
                <span>
                  {{ cite.roleName }}<template v-if="cite.rounds.length"> · 第{{ cite.rounds.join('/') }}轮</template>
                </span>
              </span>
            </div>
          </button>
        </div>

        <p v-else class="report-empty-tip surface-card">
          本场对话以角色结构化经验推演为主，暂未挂载外部检索证据。
        </p>
      </section>

      <!-- 5. Interactive User Evaluation & Accuracy Survey -->
      <FeedbackSurveyCard
        :session-key="sessionKey"
        :mode="mode"
        :project-title="projectTitle"
        :turns="snapshot.turns"
        :roles="snapshot.roles"
      />

      <!-- 6. Polished Report Export & Archive Panel -->
      <section id="export-section" class="export-panel surface-card" aria-labelledby="export-heading">
        <div class="export-panel-copy">
          <span class="report-kicker">
            <AppIcon :icon="DocumentDownload" />
            <span>报告留档与分享</span>
          </span>
          <h2 id="export-heading" class="report-section-title">导出本场圆桌结案报告</h2>
          <p class="report-section-sub">
            阅读版 Markdown 含学生画像、多导师分歧、行动建议、完整 RAG 参考文献与已提交的评测回执；数据档案 JSON 严守授权脱敏契约。
          </p>
        </div>

        <div class="export-actions-grid">
          <button
            type="button"
            class="report-btn is-primary"
            :disabled="Boolean(exportingKind)"
            @click="exportMarkdownReport"
          >
            <AppIcon :icon="DocumentDownload" />
            <span>{{ exportingKind === 'md' ? '正在生成报告…' : '导出阅读版报告 (.md)' }}</span>
          </button>

          <button
            type="button"
            class="report-btn is-secondary"
            :disabled="Boolean(exportingKind) || (mode === 'live' && !online)"
            @click="exportJsonArchive"
          >
            <AppIcon :icon="Download" />
            <span>{{ exportingKind === 'json' ? '正在导出档案…' : '导出完整数据档案 (.json)' }}</span>
          </button>

          <button
            type="button"
            class="report-btn is-secondary"
            @click="printReport"
          >
            <AppIcon :icon="Printer" />
            <span>打印 / 另存 PDF</span>
          </button>
        </div>

        <p v-if="mode === 'live' && !online" class="report-export-status" role="status">
          当前离线：阅读版 Markdown 与打印均可用；联网后可导出完整服务器 JSON 档案。
        </p>
        <p v-if="exportMessage" class="report-export-status is-ok" role="status">
          {{ exportMessage }}
        </p>
      </section>

      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <div v-else-if="!message" class="report-empty-tip surface-card" role="status">
      {{ mode === 'live' ? (!online ? '联网后读取结案报告' : loading ? '正在读取结案报告…' : '等待读取结案报告…') : '完成全部轮次后即可生成完整结案报告。' }}
    </div>
  </section>
</template>
