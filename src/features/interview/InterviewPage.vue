<script setup lang="ts">
import { contextMotion, expandMotion, reducedMotion, sheetMotion, vPress, vReveal } from '../../services/motion'
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import {
  AngleUp,
  ArrowRight,
  FileText,
  Lightbulb,
  Pause,
  Play,
  Refresh,
  SearchPlus,
  Sidebar,
  SkipNext,
  Sliders,
  Sparkles,
  Stop,
  ThumbsUp,
  Users,
  VolumeHigh,
  VolumeMute,
  X,
} from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import HighlightText from '../../components/HighlightText.vue'
import LiquidComposer from '../../components/LiquidComposer.vue'
import MetaballLoader from '../../components/MetaballLoader.vue'
import ProgressDetails from '../../components/ProgressDetails.vue'
import SelectMenu from '../../components/SelectMenu.vue'
import SpeechBlocks from '../../components/SpeechBlocks.vue'
import type { Evidence, RoleSnapshot, Turn } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { rolesForStage } from '../../services/campusAppearance'
import { getTurnReaction, toggleTurnReaction } from '../../services/feedback'
import { headerState, setHeaderContextToggle } from '../../services/headerState'
import {
  getLiveEvidence,
  getThinkingSummaryPref,
  LiveError,
  liveMessage,
  setThinkingSummaryPref,
} from '../../services/live'
import { recordLastRoundtable } from '../../services/onboarding'
import { online } from '../../services/platform'
import {
  advanceLocalSimulation,
  appendLocalFollowUp,
  completeLocalProject,
  defaultLocalCatalog,
  findProject,
  getLocalSimulation,
  getLocalSnapshot,
  resetLocalSimulation,
  setActivePlayingProject,
} from '../../services/projects'
import {
  advanceReplay,
  findReplayCase,
  jumpReplayToFrame,
  replayCases,
  replayFrame,
  replayFrameIndex,
  resetReplay,
} from '../../services/replay'
import { getRoleTheme, parseSpeakerGateReason } from '../../services/roleTheme'
import {
  configureStage,
  type CharacterAction,
  type CharacterEmotion,
  type StageSpeechBubble,
} from '../../services/stageState'
import {
  previewRoleVoice,
  setAutoSpeak,
  setSpeechRate,
  speakRoleText,
  stopSpeech,
  toggleSpeak,
  ttsState,
} from '../../services/tts'
import '../../styles/interview-stage.css'
import { useLiveInterview } from './useLiveInterview'

const props = defineProps<{
  mode: 'live' | 'replay' | 'local'
  id: string
}>()

type OverlayView = 'stream' | 'compare' | 'swimlane'
type ControlDirective = 'risk_check' | 'weekly_plan' | 'compare'

const route = useRoute()
const router = useRouter()

const replay = computed(() => (props.mode === 'replay' ? findReplayCase(props.id) : undefined))
const localSim = computed(() => (props.mode === 'local' ? getLocalSimulation(props.id) : undefined))
const live = useLiveInterview(computed(() => (props.mode === 'live' ? props.id : undefined)))
const { warning, loading, resuming, pausing, followingUp, isPaused } = live

const snapshot = computed(() => {
  if (replay.value) return replayFrame(replay.value)
  if (localSim.value) return getLocalSnapshot(props.id)
  return live.snapshot.value
})

const sessionKey = computed(() => `${props.mode}:${props.id}`)

const evidencePool = computed<Evidence[]>(() => {
  if (replay.value) return replay.value.evidence
  if (localSim.value) return localSim.value.evidence
  return live.evidenceList.value
})

const completed = computed(() => snapshot.value?.status === 'completed')
const failed = computed(() => snapshot.value?.status === 'failed')

const configuredTopology = computed<string | undefined>(() => {
  try {
    const raw = window.localStorage.getItem('zhiwu:session-topology:v1')
    if (!raw) return undefined
    const parsed = JSON.parse(raw) as Record<string, unknown>
    const val = parsed?.[props.id]
    return typeof val === 'string' && val.trim() ? val.trim() : undefined
  } catch {
    return undefined
  }
})

const liveRoleOverrides = computed<Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>>(() => {
  if (props.mode !== 'live') return {}
  try {
    const raw = window.localStorage.getItem('zhiwu:live-role-overrides:v1')
    if (!raw) return {}
    const parsed = JSON.parse(raw) as Record<string, Record<string, Partial<Pick<RoleSnapshot, 'name' | 'expertise' | 'knowledgeBoundary'>>>>
    return parsed?.[props.id] ?? {}
  } catch {
    return {}
  }
})

const sceneRoles = computed<RoleSnapshot[]>(() => {
  const base = snapshot.value?.roles ?? []
  const overrides = liveRoleOverrides.value
  if (!Object.keys(overrides).length) return base
  return base.map((role) => {
    const patch = overrides[role.id]
    if (!patch) return role
    return {
      ...role,
      name: patch.name?.trim() || role.name,
      expertise: patch.expertise?.trim() || role.expertise,
      knowledgeBoundary: patch.knowledgeBoundary?.trim() || role.knowledgeBoundary,
    }
  })
})

const roles = computed(() => new Map(sceneRoles.value.map((role) => [role.id, role])))
const teacherRoles = computed(() => sceneRoles.value.filter((r) => r.type === 'teacher'))
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const latestTurn = computed(() => snapshot.value?.turns.at(-1))
const previousTurn = computed(() => {
  const turns = snapshot.value?.turns ?? []
  return turns.length >= 2 ? turns[turns.length - 2] : undefined
})

const isDesktop = ref(typeof window !== 'undefined' ? window.innerWidth >= 960 : false)
const showContext = ref(false)
const fullLogOpen = ref(false)
const overlayView = ref<OverlayView>('stream')
const followOpen = ref(false)
const selectedTurn = ref<string>()
const followUpInput = ref('')
const supplementInput = ref('')
const supplementSubmitting = ref(false)
const supplementNotice = ref('')
const supplementError = ref(false)
const playing = ref(false)
const playbackSpeed = ref<0.8 | 1 | 1.5>(1)
const inspectedRoleId = ref<string | null>(null)
const focusedRoleTurnId = ref<string | null>(null)
const transcriptFilterRoleId = ref<string | null>(null)
const targetMentionRoleId = ref<string>('')
const showThinkingSummary = ref<boolean>(getThinkingSummaryPref(props.id))

const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()

let timer: number | undefined
let supplementNoticeTimer: number | undefined
let swipeStartY = 0

const SPEED_OPTIONS: ReadonlyArray<0.8 | 1 | 1.5> = [0.8, 1, 1.5]
const TTS_RATE_OPTIONS: ReadonlyArray<number> = [0.85, 1, 1.25]

const QUICK_DIRECTIVES: ReadonlyArray<{
  key: ControlDirective
  label: string
  prompt: string
}> = [
  {
    key: 'risk_check',
    label: '拆解风险坑点',
    prompt: '请结合我的画像和每周时间限制，拆解当前方案最容易踩的 3 个风险坑点与止损底线。',
  },
  {
    key: 'weekly_plan',
    label: '本周落地清单',
    prompt: '请把建议收敛成未来 7 天内可直接执行、兼顾零散时段与周末整块时间的本周落地清单。',
  },
  {
    key: 'compare',
    label: '对比路线利弊',
    prompt: '请各位导师正面对比不同候选路线的确定性、4 周可验证产出与退路差异。',
  },
]

const followRoleOptions = computed(() => [
  { value: '', label: props.mode === 'live' ? '自动安排导师' : '全体导师评估', shortLabel: '自动安排' },
  ...teacherRoles.value.map((r) => ({
    value: r.id,
    label: shortRoleName(r.name),
    shortLabel: `@${shortRoleName(r.name)}`,
  })),
])

function turnRoundNum(turn: Pick<Turn, 'round' | 'seq'>) {
  return turn.round ?? turn.seq
}

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function avatarTone(role?: RoleSnapshot) {
  if (!role) return 'avatar-teacher-a'
  return role.type === 'student' ? 'avatar-student' : 'avatar-teacher-a'
}

function avatarChar(role?: RoleSnapshot) {
  return (role ? shortRoleName(role.name) : '角').slice(0, 1)
}

function toggleThinkingDisplay() {
  showThinkingSummary.value = !showThinkingSummary.value
  setThinkingSummaryPref(showThinkingSummary.value)
  setThinkingSummaryPref(showThinkingSummary.value, props.id)
}

function clearSupplementNoticeTimer() {
  if (supplementNoticeTimer !== undefined) {
    window.clearTimeout(supplementNoticeTimer)
    supplementNoticeTimer = undefined
  }
}

const canSubmitLiveSupplement = computed(() =>
  props.mode === 'live' && Boolean(snapshot.value) && snapshot.value?.status !== 'failed',
)

const waitingForLive = computed(() =>
  props.mode === 'live' && Boolean(snapshot.value)
  && ['queued', 'running'].includes(snapshot.value?.status ?? '') && !isPaused.value && online.value,
)

const liveStatus = computed(() => {
  const snap = snapshot.value
  if (followingUp.value) return '正在发送追问并生成回应…'
  if (pausing.value) return '正在暂停会议…'
  if (isPaused.value) return '已暂停 · 可指定导师追问或继续会议'
  if (snap?.status === 'queued') return '正在排队启动圆桌…'
  if (snap?.status === 'running') {
    if (snap.progress.completedRounds !== undefined) {
      const currentRound = Math.min(snap.config.maxTurns, Math.max(1, snap.progress.currentRound || 1))
      return `第 ${currentRound} / ${snap.config.maxTurns} 轮讨论中…`
    }
    return `第 ${snap.turns.length} / ${snap.config.maxTurns} 轮推演中…`
  }
  if (snap?.status === 'failed') return snap.failure?.message || '本次生成中途中断'
  if (snap?.status === 'completed') return '圆桌已完成 · 仍可追问或查看结果'
  return ''
})

const projectTitle = computed(() =>
  findProject(props.mode, props.id)?.title ?? replay.value?.title ?? localSim.value?.title ?? '圆桌对话',
)

const replayTotalFrames = computed(() => replay.value?.snapshots.length ?? 0)
const replayCurrentFrame = computed(() => (replay.value ? replayFrameIndex(replay.value) : 0))

const targetMentionRole = computed(() =>
  targetMentionRoleId.value ? roles.value.get(targetMentionRoleId.value) ?? null : null,
)

const selectedTurnObj = computed(() =>
  selectedTurn.value ? snapshot.value?.turns.find((t) => t.id === selectedTurn.value) : undefined,
)

const thinkingRoleId = computed<string | undefined>(() => {
  if (completed.value || failed.value) return undefined
  if (!waitingForLive.value && !playing.value) return undefined
  const teachers = teacherRoles.value
  if (!teachers.length) return undefined
  const lastId = latestTurn.value?.roleId
  const lastIdx = teachers.findIndex((t) => t.id === lastId)
  const nextTeacher = lastIdx >= 0 ? teachers[(lastIdx + 1) % teachers.length] : teachers[0]
  return nextTeacher?.id
})

const activeSpeechBubble = computed<StageSpeechBubble | null>(() => {
  if (fullLogOpen.value || inspectedRoleId.value || showContext.value || followOpen.value) return null
  const turn = latestTurn.value
  if (!turn) return null
  const speaker = roles.value.get(turn.roleId)
  const evIds = turn.decision.evidenceIds
  const firstEv = evIds.length ? evidencePool.value.find((e) => e.id === evIds[0]) : undefined
  return {
    roleId: turn.roleId,
    roleName: speaker?.name ?? '参与者',
    student: speaker?.type === 'student',
    expertise: speaker?.expertise,
    text: turn.text,
    seq: turn.seq,
    round: turn.round,
    isSupplement: turn.isSupplement,
    turnId: turn.id,
    action: turn.decision.action,
    topic: turn.topic,
    evidenceCount: evIds.length,
    evidenceIds: evIds,
    firstEvidenceLabel: firstEv?.label,
    highlights: turn.highlights,
    highlightSpans: turn.highlightSpans,
    thinkingSummary: turn.thinkingSummary,
  }
})

const inspectedRole = computed(() =>
  inspectedRoleId.value ? roles.value.get(inspectedRoleId.value) ?? null : null,
)

const inspectedRoleTheme = computed(() =>
  inspectedRole.value ? getRoleTheme(inspectedRole.value.id, inspectedRole.value.name, inspectedRole.value.expertise) : null,
)

const inspectedRoleTurns = computed(() => {
  if (!inspectedRoleId.value) return []
  return (snapshot.value?.turns ?? []).filter((t) => t.roleId === inspectedRoleId.value)
})

const inspectedRoleChanges = computed(() => {
  if (!inspectedRoleId.value) return []
  const changes: { seq: number; field: string; after: string }[] = []
  for (const turn of snapshot.value?.turns ?? []) {
    for (const sc of turn.stateChanges ?? []) {
      if (sc.roleId === inspectedRoleId.value) {
        changes.push({
          seq: turnRoundNum(turn),
          field: sc.field,
          after: typeof sc.after === 'string' ? sc.after : JSON.stringify(sc.after),
        })
      }
    }
  }
  return changes
})

const filteredTranscriptTurns = computed(() => {
  const all = snapshot.value?.turns ?? []
  if (!transcriptFilterRoleId.value) return all
  return all.filter((t) => t.roleId === transcriptFilterRoleId.value)
})

const viewpointComparisonGroups = computed(() => {
  const all = snapshot.value?.turns ?? []
  return teacherRoles.value.map((teacher) => {
    const theme = getRoleTheme(teacher.id, teacher.name, teacher.expertise)
    const turns = all.filter((t) => t.roleId === teacher.id)
    const evidenceIds = Array.from(new Set(turns.flatMap((t) => t.decision.evidenceIds)))
    return {
      role: teacher,
      shortName: shortRoleName(teacher.name),
      theme,
      turns,
      evidenceIds,
    }
  })
})

interface TurnClue {
  label: string
  roleId: string
  roleName: string
  turnId: string
  seq: number
}

function evidenceItemsForTurn(ids: string[]): Evidence[] {
  return ids.map((id) => (
    evidencePool.value.find((item) => item.id === id) ?? { id, status: 'pending' } satisfies Evidence
  ))
}

function relatedCluesForTurn(turnId: string): TurnClue[] {
  const all = snapshot.value?.turns ?? []
  const idx = all.findIndex((t) => t.id === turnId)
  if (idx < 0) return []
  const current = all[idx]
  const currentRole = roles.value.get(current.roleId)
  const clues: TurnClue[] = []

  if (currentRole?.type === 'student') {
    for (let i = idx + 1; i < all.length; i++) {
      const next = all[i]
      const r = roles.value.get(next.roleId)
      if (r?.type === 'student') break
      if (r) clues.push({ label: '回应', roleId: r.id, roleName: shortRoleName(r.name), turnId: next.id, seq: next.seq })
      if (clues.length >= 2) break
    }
  } else {
    const prev = idx > 0 ? all[idx - 1] : undefined
    if (prev && prev.roleId !== current.roleId) {
      const pr = roles.value.get(prev.roleId)
      if (pr) clues.push({ label: pr.type === 'teacher' ? '接续' : '回应提问', roleId: pr.id, roleName: shortRoleName(pr.name), turnId: prev.id, seq: prev.seq })
    }
    const next = all[idx + 1]
    if (next && next.roleId !== current.roleId) {
      const nr = roles.value.get(next.roleId)
      if (nr && nr.type === 'teacher') {
        clues.push({ label: '后续回应', roleId: nr.id, roleName: shortRoleName(nr.name), turnId: next.id, seq: next.seq })
      }
    }
  }
  return clues
}

function toggleContext() {
  showContext.value = !showContext.value
  if (showContext.value) {
    inspectedRoleId.value = null
    followOpen.value = false
  }
  setHeaderContextToggle(toggleContext, showContext.value)
}

function openFullLog(view: OverlayView = 'stream') {
  inspectedRoleId.value = null
  showContext.value = false
  followOpen.value = false
  overlayView.value = view
  fullLogOpen.value = true
  setHeaderContextToggle(toggleContext, false)
}

function closeFullLog() {
  fullLogOpen.value = false
}

async function jumpToTurn(turnId: string) {
  inspectedRoleId.value = null
  showContext.value = false
  transcriptFilterRoleId.value = null
  overlayView.value = 'stream'
  fullLogOpen.value = true
  selectedTurn.value = turnId
  await nextTick()
  focusTurn(turnId)
}

async function jumpToRoleClue(clue: TurnClue) {
  if (inspectedRoleId.value) {
    inspectedRoleId.value = clue.roleId
    focusedRoleTurnId.value = clue.turnId
    await nextTick()
    const el = document.getElementById(`role-turn-${clue.turnId}`)
    el?.scrollIntoView({ block: 'center', behavior: reducedMotion.matches ? 'auto' : 'smooth' })
  } else {
    await jumpToTurn(clue.turnId)
  }
}

function selectMentionTeacher(role: RoleSnapshot | null) {
  targetMentionRoleId.value = role && targetMentionRoleId.value !== role.id ? role.id : ''
  if (role) {
    inspectedRoleId.value = null
    fullLogOpen.value = false
    showContext.value = false
  }
}

function handleFilterRoleFromControl(roleId: string | null) {
  transcriptFilterRoleId.value = roleId
  if (roleId) openFullLog('stream')
}

function handleMentionFromControl(role: RoleSnapshot) {
  targetMentionRoleId.value = targetMentionRoleId.value === role.id ? '' : role.id
  showContext.value = false
  setHeaderContextToggle(toggleContext, false)
  followOpen.value = true
}

function openEvidence(item: Evidence, event: MouseEvent, turn?: Turn) {
  const sessionId = props.id
  const load = props.mode === 'live' ? () => getLiveEvidence(sessionId, item.id) : undefined
  const speaker = turn ? roles.value.get(turn.roleId) : undefined
  const contextNote = turn && speaker ? `${shortRoleName(speaker.name)} · 第 ${turnRoundNum(turn)} 轮引用` : undefined
  void evidenceDialog.value?.open(item, event, load, contextNote)
}

function openBubbleEvidence(bubble: StageSpeechBubble, event: MouseEvent) {
  const firstId = bubble.evidenceIds?.[0]
  if (!firstId) return
  const item = evidencePool.value.find((e) => e.id === firstId) ?? { id: firstId, status: 'pending' } satisfies Evidence
  const turn = snapshot.value?.turns.find((t) => t.id === bubble.turnId)
  openEvidence(item, event, turn)
}

function handleToggleTurnReaction(turnId: string, type: 'helpful' | 'dig_deeper') {
  toggleTurnReaction(sessionKey.value, turnId, type, {
    mode: props.mode,
    projectTitle: projectTitle.value,
  })
}

function turnReaction(turnId: string) {
  return getTurnReaction(sessionKey.value, turnId)
}

function toggleTurnTts(turn: Turn) {
  const speaker = roles.value.get(turn.roleId)
  toggleSpeak(`turn:${turn.id}`, turn.text, turn.roleId, speaker?.name)
}

function toggleRolePreviewTts(role: RoleSnapshot) {
  previewRoleVoice(role.id, role.name)
}

function cycleTtsRate() {
  const idx = TTS_RATE_OPTIONS.findIndex((r) => r > ttsState.rateMultiplier + 0.01)
  setSpeechRate(idx >= 0 ? TTS_RATE_OPTIONS[idx] : TTS_RATE_OPTIONS[0])
}

function cyclePlaybackSpeed() {
  const idx = SPEED_OPTIONS.findIndex((s) => s > playbackSpeed.value)
  playbackSpeed.value = idx >= 0 ? SPEED_OPTIONS[idx] : SPEED_OPTIONS[0]
  if (playing.value) {
    pause()
    void play()
  }
}

function pause() {
  if (timer !== undefined) window.clearInterval(timer)
  timer = undefined
  playing.value = false
}

function advance() {
  if (completed.value) return
  if (replay.value) advanceReplay(replay.value)
  else if (localSim.value) advanceLocalSimulation(props.id)
  if (completed.value) pause()
}

async function play() {
  if (playing.value || completed.value) return
  selectedTurn.value = undefined
  if (route.hash) await router.replace({ hash: '' })
  advance()
  if (completed.value) return
  playing.value = true
  timer = window.setInterval(advance, Math.round(2400 / playbackSpeed.value))
}

async function step() {
  pause()
  selectedTurn.value = undefined
  if (route.hash) await router.replace({ hash: '' })
  advance()
}

async function restart() {
  pause()
  stopSpeech()
  inspectedRoleId.value = null
  if (route.hash) await router.replace({ hash: '' })
  if (replay.value) resetReplay(replay.value, true)
  else if (localSim.value) resetLocalSimulation(props.id)
}

function jumpReplayFrame(index: number) {
  if (!replay.value) return
  pause()
  jumpReplayToFrame(replay.value, index)
}

function switchReplayCase(caseId: string) {
  if (props.mode === 'replay' && props.id === caseId) return
  pause()
  stopSpeech()
  inspectedRoleId.value = null
  transcriptFilterRoleId.value = null
  showContext.value = false
  recordLastRoundtable(`/interviews/replay/${caseId}`)
  void router.replace({ name: 'interview', params: { mode: 'replay', id: caseId } })
}

function sendFollowUp(explicitText?: string, directive?: ControlDirective) {
  if (props.mode !== 'local') return
  const raw = (explicitText ?? followUpInput.value).trim()
  if (!raw) return
  pause()
  const targetRole = targetMentionRole.value
  const prefixed = targetRole && !raw.includes('@')
    ? `@${shortRoleName(targetRole.name)} ${raw}`
    : raw
  appendLocalFollowUp(props.id, prefixed, {
    targetRoleId: targetRole?.id,
    directive,
  })
  if (!explicitText) followUpInput.value = ''
  targetMentionRoleId.value = ''
  followOpen.value = false
}

async function handleLivePause() {
  if (props.mode !== 'live' || !online.value || isPaused.value || pausing.value) return
  clearSupplementNoticeTimer()
  supplementError.value = false
  const ok = await live.pauseSession('用户暂停并准备追问')
  if (ok) {
    supplementNotice.value = '会议已暂停，可指定导师追问或随时继续。'
  }
}

async function handleLiveResume() {
  if (props.mode !== 'live' || !online.value || resuming.value) return
  clearSupplementNoticeTimer()
  supplementError.value = false
  supplementNotice.value = ''
  await live.resume()
}

async function sendLiveSupplement(explicitText?: string) {
  if (!canSubmitLiveSupplement.value || supplementSubmitting.value || followingUp.value) return
  const raw = (explicitText ?? supplementInput.value).trim()
  if (!raw) return
  if (!online.value) {
    supplementError.value = true
    supplementNotice.value = '当前处于离线状态，联网后可发起追问。'
    return
  }
  const targetRole = targetMentionRole.value
  supplementSubmitting.value = true
  supplementError.value = false
  clearSupplementNoticeTimer()
  try {
    await live.sendFollowup(raw, targetRole?.id)
    if (!explicitText) supplementInput.value = ''
    targetMentionRoleId.value = ''
    followOpen.value = false
    supplementNotice.value = targetRole
      ? `已定向 @${shortRoleName(targetRole.name)} 追问并收到最新回应。`
      : '已发送追问，系统已安排最匹配导师完成回应。'
    supplementNoticeTimer = window.setTimeout(() => {
      supplementNotice.value = ''
    }, 5000)
  } catch (error) {
    supplementError.value = true
    supplementNotice.value = liveMessage(error)
    if (error instanceof LiveError && error.status === 409) live.refresh()
  } finally {
    supplementSubmitting.value = false
  }
}

function triggerQuickDirective(item: { key: ControlDirective; prompt: string }) {
  if (props.mode === 'local') sendFollowUp(item.prompt, item.key)
  else if (props.mode === 'live' && canSubmitLiveSupplement.value) void sendLiveSupplement(item.prompt)
}

function finalizeLocalAndGoResult() {
  if (props.mode !== 'local') return
  pause()
  stopSpeech()
  completeLocalProject(props.id)
  void router.push({ name: 'result', params: { mode: 'local', id: props.id } })
}

function toggleDetails(turnId: string) {
  pause()
  selectedTurn.value = selectedTurn.value === turnId ? undefined : turnId
}

function focusTurn(turnId: string) {
  const el = document.getElementById(`turn-${turnId}`) ?? document.getElementById(`heading-${turnId}`)
  el?.scrollIntoView({ block: 'center', behavior: reducedMotion.matches ? 'auto' : 'smooth' })
}

function onDockTouchStart(e: TouchEvent) {
  swipeStartY = e.touches[0]?.clientY ?? 0
}

function onDockTouchEnd(e: TouchEvent) {
  const endY = e.changedTouches[0]?.clientY ?? swipeStartY
  if (swipeStartY - endY > 36) openFullLog('stream')
}

function handleWindowResize() {
  isDesktop.value = window.innerWidth >= 960
}

function pauseWhenHidden() {
  if (document.hidden) pause()
}

function syncHeaderAndStage() {
  headerState.title = projectTitle.value
  const snap = snapshot.value
  if (snap && snap.config.maxTurns > 0) {
    headerState.showProgress = true
    if (snap.progress.completedRounds !== undefined) {
      headerState.progressPercent = Math.min(100, Math.round((snap.progress.completedRounds / snap.config.maxTurns) * 100))
      const displayRound = snap.status === 'completed'
        ? snap.progress.completedRounds
        : Math.min(snap.config.maxTurns, Math.max(1, snap.progress.currentRound || 1))
      headerState.progressText = `${displayRound} / ${snap.config.maxTurns} 轮`
    } else {
      headerState.progressPercent = Math.min(100, Math.round((snap.turns.length / snap.config.maxTurns) * 100))
      headerState.progressText = `${snap.turns.length} / ${snap.config.maxTurns} 轮`
    }
    setHeaderContextToggle(toggleContext, showContext.value)
  } else {
    headerState.showProgress = false
    headerState.progressText = ''
    setHeaderContextToggle(undefined)
  }

  const roleActions: Record<string, CharacterAction> = {}
  const roleEmotions: Record<string, CharacterEmotion> = {}
  const activeRoles = sceneRoles.value.length ? sceneRoles.value : defaultLocalCatalog.roles.slice(0, 3)

  if (completed.value) {
    activeRoles.forEach((r) => {
      roleActions[r.id] = r.type === 'student' ? 'celebrating' : 'nodding'
      roleEmotions[r.id] = r.type === 'student' ? 'inspired' : 'warm'
    })
  } else if (latestTurn.value) {
    const speaker = roles.value.get(latestTurn.value.roleId)
    if (speaker) {
      roleActions[speaker.id] = latestTurn.value.decision.action === 'ask' ? 'raising_hand' : 'speaking'
      roleEmotions[speaker.id] = latestTurn.value.decision.evidenceIds.length
        ? 'inspired'
        : (speaker.type === 'student' ? 'curious' : 'warm')
    }
    activeRoles.forEach((r) => {
      if (r.id === thinkingRoleId.value) {
        roleActions[r.id] = 'thinking'
        roleEmotions[r.id] = 'curious'
      } else if (r.id !== latestTurn.value?.roleId) {
        roleActions[r.id] = r.type === 'student' && latestTurn.value?.decision.evidenceIds.length ? 'writing' : 'nodding'
      }
    })
  }

  const cameraMode = inspectedRoleId.value && !fullLogOpen.value
    ? 'role-inspect'
    : !fullLogOpen.value && !completed.value && (latestTurn.value || thinkingRoleId.value)
      ? 'meeting-focus'
      : 'overview'

  recordLastRoundtable(`/interviews/${props.mode}/${props.id}`)
  configureStage(
    {
      visible: true,
      sceneKey: `${props.mode}:${props.id}`,
      cameraMode,
      roles: rolesForStage(activeRoles, snapshot.value?.config.background),
      catalogRoles: defaultLocalCatalog.roles,
      activeRoleId: inspectedRoleId.value ?? latestTurn.value?.roleId,
      thinkingRoleId: thinkingRoleId.value,
      linkFromRoleId: previousTurn.value?.roleId,
      linkToRoleId: latestTurn.value?.roleId,
      roleActions,
      roleEmotions,
      speechBubble: activeSpeechBubble.value,
      editable: false,
      condensedProgress: fullLogOpen.value ? 0.72 : 0,
    },
    {
      onSelectRole: (role) => {
        showContext.value = false
        followOpen.value = false
        inspectedRoleId.value = inspectedRoleId.value === role.id ? null : role.id
        return true
      },
      onBubbleClick: (bubble) => {
        void jumpToTurn(bubble.turnId)
      },
      onBubbleEvidenceClick: (bubble, event) => {
        openBubbleEvidence(bubble, event)
      },
    },
  )
}

const composerPlaceholder = computed(() => {
  if (targetMentionRole.value) {
    return `追问 @${shortRoleName(targetMentionRole.value.name)}…`
  }
  return props.mode === 'live'
    ? '输入追问或补充新条件…'
    : '输入追问继续圆桌讨论…'
})

watch(
  () => latestTurn.value?.id,
  (nextId, prevId) => {
    if (!nextId || nextId === prevId) return
    const turn = latestTurn.value
    if (turn && ttsState.autoSpeak && prevId !== undefined) {
      const speaker = roles.value.get(turn.roleId)
      speakRoleText(`turn:${turn.id}`, turn.text, turn.roleId, speaker?.name)
    }
  },
)

watch(
  [
    snapshot,
    projectTitle,
    sceneRoles,
    latestTurn,
    previousTurn,
    showContext,
    fullLogOpen,
    followOpen,
    inspectedRoleId,
    thinkingRoleId,
    evidencePool,
    () => props.id,
    () => props.mode,
  ],
  syncHeaderAndStage,
  { immediate: true },
)

watch(
  () => [props.id, props.mode, route.hash, Boolean(snapshot.value)] as const,
  async ([, , hash]) => {
    if (hash && hash.startsWith('#turn-')) {
      pause()
      const turnId = hash.slice(6)
      if (turnNumbers.value.has(turnId)) await jumpToTurn(turnId)
    }
  },
  { immediate: true, flush: 'post' },
)

watch([() => props.id, () => props.mode], () => {
  stopSpeech()
  supplementInput.value = ''
  supplementNotice.value = ''
  supplementError.value = false
  targetMentionRoleId.value = ''
  transcriptFilterRoleId.value = null
  inspectedRoleId.value = null
  followOpen.value = false
  showThinkingSummary.value = getThinkingSummaryPref(props.id)
  clearSupplementNoticeTimer()
})

watch([playing, () => props.mode, () => props.id], ([isPlaying, mode, id]) => {
  setActivePlayingProject(isPlaying ? `${mode}:${id}` : null)
}, { immediate: true })

onMounted(() => {
  handleWindowResize()
  window.addEventListener('resize', handleWindowResize)
  document.addEventListener('visibilitychange', pauseWhenHidden)
})

onUnmounted(() => {
  pause()
  stopSpeech()
  clearSupplementNoticeTimer()
  setActivePlayingProject(null)
  setHeaderContextToggle(undefined)
  window.removeEventListener('resize', handleWindowResize)
  document.removeEventListener('visibilitychange', pauseWhenHidden)
})
</script>

<template>
  <section class="meeting-stage" aria-label="圆桌会议">
    <template v-if="snapshot">
      <!-- Context & Progress Popover (toggled from topbar Sliders button, matches 06-interview-progress.png) -->
      <Transition v-bind="contextMotion">
        <div v-if="showContext" class="meeting-context-popover liquid-glass-sheet">
          <div class="meeting-context-head">
            <span>访谈背景与进度</span>
            <div class="iv-ctx-head-tools">
              <button
                v-if="ttsState.supported"
                type="button"
                class="iv-mini-pill liquid-glass-pill"
                :class="{ 'is-active': ttsState.autoSpeak }"
                @click="setAutoSpeak(!ttsState.autoSpeak)"
              >
                <AppIcon :icon="ttsState.autoSpeak ? VolumeHigh : VolumeMute" />
                <span>{{ ttsState.autoSpeak ? '连播开' : '连播' }}</span>
              </button>
              <button
                v-if="ttsState.supported"
                type="button"
                class="iv-mini-pill liquid-glass-pill"
                @click="cycleTtsRate"
              >
                <span>{{ ttsState.rateMultiplier }}x</span>
              </button>
              <button type="button" class="icon-btn" aria-label="关闭背景" @click="toggleContext">
                <AppIcon :icon="X" />
              </button>
            </div>
          </div>

          <div v-if="mode === 'replay' && replayCases.length > 1" class="iv-case-row" role="tablist" aria-label="切换精选案例">
            <button
              v-for="(item, idx) in replayCases"
              :key="item.snapshots[0].id"
              type="button"
              role="tab"
              class="iv-mini-pill liquid-glass-pill"
              :class="{ 'is-active': item.snapshots[0].id === id }"
              :aria-selected="item.snapshots[0].id === id"
              @click="switchReplayCase(item.snapshots[0].id)"
            >
              <span>0{{ idx + 1 }} · {{ item.tags?.[0] || item.title.slice(0, 6) }}</span>
            </button>
          </div>

          <ProgressDetails
            :snapshot="snapshot"
            :roles="sceneRoles"
            :mode="mode"
            :orchestrator-trace="live.orchestratorTrace.value"
            :configured-topology="configuredTopology"
            :active-turn="selectedTurnObj ?? latestTurn"
            :selected-filter-role-id="transcriptFilterRoleId"
            :target-mention-role-id="targetMentionRoleId || null"
            @filter-role="handleFilterRoleFromControl"
            @mention-role="handleMentionFromControl"
            @select-turn="jumpToTurn"
          />
        </div>
      </Transition>

      <!-- Network / Poll Warning Toast -->
      <div v-if="warning && !failed" class="meeting-warning liquid-glass-bar" role="status">
        <span>{{ warning }}</span>
        <button type="button" class="ppc-glass-chip" @click="live.refresh()">刷新</button>
      </div>

      <!-- Focused Follow-up & Quick Directive Panel (uses liquid-glass-sheet + SelectMenu) -->
      <Transition v-bind="contextMotion">
        <div v-if="followOpen && (mode === 'local' || canSubmitLiveSupplement)" class="follow-panel liquid-glass-sheet">
          <div class="meeting-context-head" style="margin-bottom: 10px;">
            <span>指定导师追问与引导</span>
            <button type="button" class="icon-btn" aria-label="关闭追问面板" @click="followOpen = false">
              <AppIcon :icon="X" />
            </button>
          </div>

          <div class="iv-follow-row">
            <SelectMenu id="follow-role" v-model="targetMentionRoleId" label="回应导师" :options="followRoleOptions" />
          </div>

          <div class="iv-directive-pills">
            <button
              v-for="item in QUICK_DIRECTIVES"
              :key="item.key"
              type="button"
              class="iv-mini-pill liquid-glass-pill"
              :disabled="mode === 'live' && (supplementSubmitting || !online)"
              @click="triggerQuickDirective(item)"
            >
              <AppIcon :icon="Sparkles" />
              <span>{{ item.label }}</span>
            </button>
          </div>
        </div>
      </Transition>

      <!-- Half-Height Role Inspector Drawer (opened by tapping any 3D character) -->
      <Teleport to="body">
        <Transition v-bind="sheetMotion">
          <aside
            v-if="inspectedRole && !fullLogOpen"
            class="role-inspector-drawer liquid-glass-sheet"
            aria-label="角色详情与发言"
          >
            <div class="role-drawer-head">
              <div class="role-drawer-identity">
                <img
                  v-if="avatarImage(inspectedRole)"
                  :src="avatarImage(inspectedRole)"
                  :alt="inspectedRole.name"
                  class="avatar-img avatar-md"
                />
                <span v-else class="avatar-circle avatar-md" :class="avatarTone(inspectedRole)">
                  {{ avatarChar(inspectedRole) }}
                </span>
                <div class="role-drawer-meta">
                  <strong class="role-drawer-name">{{ inspectedRole.name }}</strong>
                  <span class="role-drawer-exp">{{ inspectedRole.expertise }}</span>
                </div>
              </div>
              <div class="iv-ctx-head-tools">
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="icon-btn"
                  :aria-label="ttsState.speakingKey === `preview:${inspectedRole.id}` ? '停止试听' : '试听声线'"
                  @click="toggleRolePreviewTts(inspectedRole)"
                >
                  <AppIcon :icon="ttsState.speakingKey === `preview:${inspectedRole.id}` ? Stop : VolumeHigh" />
                </button>
                <button
                  type="button"
                  class="icon-btn"
                  data-role-drawer-close
                  aria-label="关闭角色详情"
                  @click="inspectedRoleId = null"
                >
                  <AppIcon :icon="X" />
                </button>
              </div>
            </div>

            <div class="role-drawer-scroll">
              <div class="role-state-box liquid-glass">
                <span class="role-section-kicker">角色画像与关注边界</span>
                <p v-if="inspectedRoleTheme?.selfIntro" class="role-boundary-text">「{{ inspectedRoleTheme.selfIntro }}」</p>
                <p class="role-boundary-text">{{ inspectedRole.knowledgeBoundary }}</p>
                <button
                  v-if="inspectedRole.type === 'teacher' && mode !== 'replay'"
                  type="button"
                  class="iv-mini-pill liquid-glass-pill"
                  style="margin-top: 8px;"
                  @click="selectMentionTeacher(inspectedRole)"
                >
                  <span>@点名 {{ shortRoleName(inspectedRole.name) }} 回应</span>
                  <AppIcon :icon="ArrowRight" />
                </button>
                <ul v-if="inspectedRoleChanges.length" class="role-change-list">
                  <li v-for="(sc, idx) in inspectedRoleChanges" :key="idx" class="role-change-item liquid-glass">
                    <span class="role-change-seq">第 {{ sc.seq }} 轮</span>
                    <span>{{ sc.field }}：{{ sc.after }}</span>
                  </li>
                </ul>
              </div>

              <div class="role-turns-box">
                <span class="role-section-kicker">TA 的全部发言 ({{ inspectedRoleTurns.length }})</span>
                <ul v-if="inspectedRoleTurns.length" class="role-turn-list">
                  <li
                    v-for="turn in inspectedRoleTurns"
                    :id="`role-turn-${turn.id}`"
                    :key="turn.id"
                    class="role-turn-card liquid-glass"
                    :class="{ 'is-focused': focusedRoleTurnId === turn.id }"
                  >
                    <div class="role-turn-head">
                      <span class="role-turn-topic">{{ turn.topic }}</span>
                      <div class="iv-ctx-head-tools">
                        <span class="role-turn-seq" :class="{ 'is-supplement': turn.isSupplement }">
                          第 {{ turnRoundNum(turn) }} 轮
                        </span>
                        <button
                          v-if="ttsState.supported"
                          type="button"
                          class="transcript-detail-btn"
                          aria-label="朗读发言"
                          @click="toggleTurnTts(turn)"
                        >
                          <AppIcon :icon="ttsState.speakingKey === `turn:${turn.id}` ? Stop : VolumeHigh" />
                        </button>
                      </div>
                    </div>
                    <div class="iv-turn-blocks">
                      <SpeechBlocks
                        class="role-turn-text"
                        :student="inspectedRole.type === 'student'"
                        :highlight-spans="turn.highlightSpans"
                        :highlights="turn.highlights"
                        :text="turn.text"
                      />
                    </div>
                    <EvidenceLinks
                      v-if="turn.decision.evidenceIds.length"
                      :ids="turn.decision.evidenceIds"
                      :evidence="evidencePool"
                      :remote="mode === 'live'"
                      compact
                      @open="(ev, evt) => openEvidence(ev, evt, turn)"
                    />
                    <div v-if="relatedCluesForTurn(turn.id).length" class="role-clue-row">
                      <button
                        v-for="clue in relatedCluesForTurn(turn.id)"
                        :key="`${turn.id}-${clue.turnId}`"
                        type="button"
                        class="role-clue-chip"
                        @click="jumpToRoleClue(clue)"
                      >
                        <img
                          v-if="avatarImage(roles.get(clue.roleId))"
                          :src="avatarImage(roles.get(clue.roleId))"
                          :alt="clue.roleName"
                          class="avatar-img avatar-xxs"
                        />
                        <span>{{ clue.label }} · {{ clue.roleName }} #{{ clue.seq }}</span>
                        <AppIcon :icon="ArrowRight" />
                      </button>
                    </div>
                  </li>
                </ul>
                <p v-else class="meta-text">该角色尚未发言。</p>
              </div>
            </div>
          </aside>
        </Transition>
      </Teleport>

      <!-- Floating Bottom Dock (matches 05-interview-dialogue.png) -->
      <div
        v-if="!fullLogOpen && !inspectedRole"
        class="meeting-bottom-dock liquid-glass-sheet"
        @touchstart.passive="onDockTouchStart"
        @touchend="onDockTouchEnd"
      >
        <button
          type="button"
          class="transcript-pull-handle"
          aria-label="展开全部对话记录"
          @click="openFullLog('stream')"
        >
          <span class="pull-pill-bar" aria-hidden="true" />
          <span class="pull-handle-label">
            <AppIcon :icon="AngleUp" />
            <span>全部记录 ({{ snapshot.turns.length }})</span>
          </span>
        </button>

        <!-- Failed Live Session Recovery -->
        <div v-if="mode === 'live' && failed" class="meeting-dock-actions" role="alert">
          <button
            v-if="live.canResume.value"
            type="button"
            class="btn btn-primary meeting-primary-btn"
            :disabled="resuming || !online"
            @click="live.resume()"
          >
            <AppIcon :icon="Play" />
            <span>{{ resuming ? '继续生成中…' : '继续生成' }}</span>
          </button>
          <button type="button" class="ppc-glass-chip meeting-step-chip" :disabled="loading || !online" @click="live.refresh()">
            <AppIcon :icon="Refresh" />
            <span>重试</span>
          </button>
        </div>

        <!-- Local Mode Dock -->
        <LiquidComposer
          v-else-if="mode === 'local'"
          v-model="followUpInput"
          :placeholder="composerPlaceholder"
          submit-aria-label="发送追问"
          :rows="1"
          @submit="() => sendFollowUp()"
        >
          <template #left>
            <template v-if="!completed">
              <button type="button" class="ppc-glass-chip" @click="playing ? pause() : play()">
                <AppIcon :icon="playing ? Pause : Play" />
                <span>{{ playing ? '暂停' : '播放' }}</span>
              </button>
              <button type="button" class="ppc-glass-chip" @click="step">
                <AppIcon :icon="SkipNext" />
                <span>下一轮</span>
              </button>
              <button type="button" class="ppc-glass-chip" @click="finalizeLocalAndGoResult">
                <span>结案</span>
              </button>
            </template>
            <RouterLink v-else class="ppc-glass-chip" :to="{ name: 'result', params: { mode, id } }">
              <span>查看结果</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
            <button
              type="button"
              class="ppc-glass-chip"
              :aria-expanded="followOpen"
              aria-label="指定导师与快捷引导"
              @click="followOpen = !followOpen"
            >
              <AppIcon :icon="Sliders" />
              <span v-if="targetMentionRole">@{{ shortRoleName(targetMentionRole.name) }}</span>
            </button>
          </template>
        </LiquidComposer>

        <!-- Replay Mode Dock (exact 05-interview-dialogue.png layout) -->
        <div v-else-if="mode === 'replay'" class="meeting-dock-actions">
          <template v-if="completed">
            <RouterLink class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
              <span>查看结果</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
            <button type="button" v-press class="ppc-glass-chip meeting-step-chip" @click="restart">
              <AppIcon :icon="Refresh" />
              <span>重播</span>
            </button>
          </template>
          <template v-else>
            <button type="button" v-press class="btn btn-primary meeting-primary-btn" @click="playing ? pause() : play()">
              <AppIcon :icon="playing ? Pause : Play" />
              <span>{{ playing ? '暂停播放' : '继续播放' }}</span>
            </button>
            <button type="button" v-press class="ppc-glass-chip meeting-step-chip" @click="step">
              <AppIcon :icon="SkipNext" />
              <span>下一轮</span>
            </button>
            <button type="button" class="ppc-glass-chip meeting-icon-chip" title="切换倍速" @click="cyclePlaybackSpeed">
              <span>{{ playbackSpeed }}x</span>
            </button>
          </template>
        </div>

        <!-- Live Mode Dock (Pause / Resume / Follow-up) -->
        <div v-else-if="canSubmitLiveSupplement" class="meeting-live-dock">
          <div class="iv-live-mini-row">
            <span class="ppc-glass-chip meeting-live-chip" role="status">
              <MetaballLoader v-if="waitingForLive || followingUp" :size="14" :speed="1.2" />
              <span>{{ (waitingForLive || isPaused || completed || followingUp || pausing) ? liveStatus : '联网后继续同步' }}</span>
            </span>

            <div class="iv-live-mini-btns">
              <button
                v-if="snapshot.status === 'running' && !isPaused"
                type="button"
                class="ppc-glass-chip"
                :disabled="pausing || followingUp || !online"
                @click="handleLivePause"
              >
                <AppIcon :icon="Pause" />
                <span>{{ pausing ? '暂停中' : '暂停' }}</span>
              </button>
              <button
                v-if="isPaused"
                type="button"
                class="btn btn-primary iv-compact-btn"
                :disabled="resuming || followingUp || !online"
                @click="handleLiveResume"
              >
                <AppIcon :icon="Play" />
                <span>{{ resuming ? '继续中' : '继续' }}</span>
              </button>
              <RouterLink
                v-if="completed"
                class="btn btn-primary iv-compact-btn"
                :to="{ name: 'result', params: { mode, id } }"
              >
                <span>查看结果</span>
                <AppIcon :icon="ArrowRight" />
              </RouterLink>
            </div>
          </div>

          <LiquidComposer
            v-model="supplementInput"
            :placeholder="composerPlaceholder"
            submit-aria-label="发送追问"
            :disabled="supplementSubmitting || followingUp || !online"
            :rows="1"
            @submit="() => sendLiveSupplement()"
          >
            <template #left>
              <button
                type="button"
                class="ppc-glass-chip"
                :aria-expanded="followOpen"
                aria-label="指定导师与快捷引导"
                @click="followOpen = !followOpen"
              >
                <AppIcon :icon="Sliders" />
                <span>{{ targetMentionRole ? `@${shortRoleName(targetMentionRole.name)}` : '指定导师' }}</span>
              </button>
            </template>
          </LiquidComposer>

          <p v-if="supplementNotice" class="meeting-supplement-notice" :class="{ 'is-error': supplementError }" role="status">
            {{ supplementNotice }}
          </p>
        </div>

        <div v-else class="meeting-dock-actions">
          <RouterLink v-if="completed" class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
            <span>查看结果</span>
            <AppIcon :icon="ArrowRight" />
          </RouterLink>
          <span v-else class="accent-value" role="status">{{ liveStatus }}</span>
        </div>
      </div>

      <!-- Fullscreen Liquid-Glass Transcript / Viewpoint Compare / Swimlane Overlay -->
      <Teleport to="body" :disabled="isDesktop">
        <Transition v-bind="sheetMotion">
          <div
            v-if="fullLogOpen"
            class="meeting-transcript-overlay iv-workbench"
            :class="{ 'is-mobile-sheet': !isDesktop }"
            role="dialog"
            aria-modal="true"
            aria-label="全部对话记录"
          >
            <div class="transcript-top-bar">
              <div class="transcript-filter-avatars" role="tablist" aria-label="按角色筛选">
                <button
                  type="button"
                  role="tab"
                  class="transcript-filter-all"
                  :class="{ 'is-active': transcriptFilterRoleId === null }"
                  :aria-selected="transcriptFilterRoleId === null"
                  @click="transcriptFilterRoleId = null"
                >
                  全部
                </button>
                <button
                  v-for="role in sceneRoles"
                  :key="role.id"
                  type="button"
                  role="tab"
                  class="transcript-avatar-btn"
                  :class="{ 'is-active': transcriptFilterRoleId === role.id }"
                  :aria-selected="transcriptFilterRoleId === role.id"
                  :aria-label="`筛选${role.name}`"
                  @click="transcriptFilterRoleId = transcriptFilterRoleId === role.id ? null : role.id"
                >
                  <img
                    v-if="avatarImage(role)"
                    :src="avatarImage(role)"
                    :alt="role.name"
                    class="avatar-img avatar-xs"
                  />
                  <span v-else class="avatar-circle avatar-xs" :class="avatarTone(role)">
                    {{ avatarChar(role) }}
                  </span>
                </button>
              </div>

              <div class="transcript-top-actions">
                <button
                  type="button"
                  class="transcript-mode-btn liquid-glass-pill"
                  :class="{ 'is-active': overlayView === 'compare' }"
                  aria-label="多导师观点对比"
                  title="多导师观点对比"
                  @click="overlayView = overlayView === 'compare' ? 'stream' : 'compare'"
                >
                  <AppIcon :icon="Users" />
                </button>
                <button
                  type="button"
                  class="transcript-mode-btn liquid-glass-pill"
                  :class="{ 'is-active': overlayView === 'swimlane' }"
                  aria-label="泳道视图"
                  title="泳道视图"
                  @click="overlayView = overlayView === 'swimlane' ? 'stream' : 'swimlane'"
                >
                  <AppIcon :icon="Sidebar" />
                </button>
                <button
                  type="button"
                  class="transcript-mode-btn liquid-glass-pill"
                  :class="{ 'is-active': showThinkingSummary }"
                  aria-label="切换思考摘要"
                  title="切换思考摘要"
                  @click="toggleThinkingDisplay"
                >
                  <AppIcon :icon="Lightbulb" />
                </button>
                <button
                  type="button"
                  class="transcript-close-btn liquid-glass-pill"
                  data-transcript-close
                  aria-label="关闭记录"
                  @click="closeFullLog"
                >
                  <AppIcon :icon="X" />
                </button>
              </div>
            </div>

            <!-- Replay Scrubber inside Overlay -->
            <div v-if="mode === 'replay' && replayTotalFrames > 2" class="iv-scrubber-bar">
              <button
                v-for="idx in replayTotalFrames - 1"
                :key="idx"
                type="button"
                class="iv-frame-dot"
                :class="{ 'is-passed': idx <= replayCurrentFrame, 'is-current': idx === replayCurrentFrame }"
                :aria-label="`跳到第 ${idx} 条发言`"
                @click="jumpReplayFrame(idx)"
              />
            </div>

            <!-- VIEW 1: Swimlane -->
            <div v-if="overlayView === 'swimlane'" class="swimlane-scroll-wrap" aria-label="竖向发言泳道视图">
              <div class="swimlane-vgrid" :style="{ '--lane-roles': Math.max(1, sceneRoles.length) }">
                <div class="swimlane-vheader">
                  <div class="swimlane-vcorner">轮次</div>
                  <div
                    v-for="role in sceneRoles"
                    :key="`vh-${role.id}`"
                    class="swimlane-vrole-head"
                    :class="{ 'is-dimmed': transcriptFilterRoleId !== null && transcriptFilterRoleId !== role.id }"
                  >
                    <img v-if="avatarImage(role)" :src="avatarImage(role)" :alt="role.name" class="avatar-img avatar-xs" />
                    <span v-else class="avatar-circle avatar-xs" :class="avatarTone(role)">{{ avatarChar(role) }}</span>
                    <span class="swimlane-role-name">{{ shortRoleName(role.name) }}</span>
                  </div>
                </div>

                <div v-for="turn in snapshot.turns" :key="`vrow-${turn.id}`" class="swimlane-vrow">
                  <div class="swimlane-vseq" :class="{ 'is-supplement': turn.isSupplement }">#{{ turnRoundNum(turn) }}</div>
                  <div
                    v-for="role in sceneRoles"
                    :key="`vcell-${turn.id}-${role.id}`"
                    class="swimlane-vcell"
                    :class="{ 'is-dimmed': transcriptFilterRoleId !== null && transcriptFilterRoleId !== role.id }"
                  >
                    <div v-if="turn.roleId === role.id" class="swimlane-card liquid-glass">
                      <button type="button" class="swimlane-card-main" @click="jumpToTurn(turn.id)">
                        <span class="swimlane-card-topic">{{ turn.topic }}</span>
                        <SpeechBlocks
                          class="swimlane-card-text"
                          preview="lane"
                          :student="role.type === 'student'"
                          :highlight-spans="turn.highlightSpans"
                          :highlights="turn.highlights"
                          :text="turn.text"
                        />
                      </button>
                      <div v-if="turn.decision.evidenceIds.length" class="swimlane-ev-list">
                        <button
                          v-for="ev in evidenceItemsForTurn(turn.decision.evidenceIds)"
                          :key="ev.id"
                          type="button"
                          class="swimlane-ev-chip"
                          @click.stop="openEvidence(ev, $event, turn)"
                        >
                          <AppIcon :icon="FileText" />
                          <span>{{ ev.label || '引用清单' }}</span>
                        </button>
                      </div>
                    </div>
                    <span v-else class="swimlane-vline" aria-hidden="true" />
                  </div>
                </div>
              </div>
            </div>

            <!-- VIEW 2: Multi-Teacher Viewpoint Compare -->
            <div v-else-if="overlayView === 'compare'" class="transcript-scroll-body">
              <div class="iv-compare-list">
                <article
                  v-for="group in viewpointComparisonGroups"
                  :key="group.role.id"
                  class="iv-compare-card liquid-glass"
                >
                  <div class="transcript-bubble-head">
                    <span class="transcript-speaker">{{ group.role.name }}</span>
                    <div class="transcript-head-right">
                      <span class="transcript-seq">{{ group.theme.stanceTag }}</span>
                      <button
                        v-if="ttsState.supported"
                        type="button"
                        class="transcript-detail-btn"
                        aria-label="试听声线"
                        @click="toggleRolePreviewTts(group.role)"
                      >
                        <AppIcon :icon="ttsState.speakingKey === `preview:${group.role.id}` ? Stop : VolumeHigh" />
                      </button>
                    </div>
                  </div>
                  <p class="meta-text" style="margin: 4px 0 8px;">{{ group.theme.angle }}</p>
                  <div v-if="group.turns.length" class="iv-compare-turns">
                    <div v-for="t in group.turns" :key="t.id" class="iv-compare-turn">
                      <div class="iv-compare-turn-head">
                        <span>第 {{ turnRoundNum(t) }} 轮 · {{ t.topic }}</span>
                        <button type="button" class="text-action-btn" @click="jumpToTurn(t.id)">定位原话</button>
                      </div>
                      <p class="iv-compare-turn-text">
                        <HighlightText :text="t.text" :highlights="t.highlightSpans?.length ? t.highlightSpans : t.highlights" />
                      </p>
                    </div>
                  </div>
                  <p v-else class="meta-text">本轮暂处于旁听状态。</p>
                </article>
              </div>
            </div>

            <!-- VIEW 3: Dialogue Stream (exact 48b7404 glass bubbles) -->
            <div v-else v-reveal="transcriptFilterRoleId" class="transcript-scroll-body">
              <article
                v-for="turn in filteredTranscriptTurns"
                :id="`turn-${turn.id}`"
                :key="turn.id"
                class="transcript-msg-row"
                :class="{ 'is-student': roles.get(turn.roleId)?.type === 'student' }"
              >
                <img
                  v-if="avatarImage(roles.get(turn.roleId))"
                  :src="avatarImage(roles.get(turn.roleId))"
                  :alt="roles.get(turn.roleId)?.name ?? '参与者'"
                  class="avatar-img avatar-sm transcript-avatar"
                />
                <span v-else class="avatar-circle avatar-sm" :class="avatarTone(roles.get(turn.roleId))">
                  {{ avatarChar(roles.get(turn.roleId)) }}
                </span>

                <div class="transcript-bubble liquid-glass">
                  <div :id="`heading-${turn.id}`" class="transcript-bubble-head" tabindex="-1">
                    <span class="transcript-speaker">{{ roles.get(turn.roleId)?.name ?? '参与者' }}</span>
                    <div class="transcript-head-right">
                      <span class="transcript-seq" :class="{ 'is-supplement': turn.isSupplement }">
                        第 {{ turnRoundNum(turn) }} 轮
                      </span>
                      <button
                        v-if="ttsState.supported"
                        type="button"
                        class="transcript-detail-btn"
                        aria-label="朗读此条发言"
                        @click="toggleTurnTts(turn)"
                      >
                        <AppIcon :icon="ttsState.speakingKey === `turn:${turn.id}` ? Stop : VolumeHigh" />
                      </button>
                      <button
                        type="button"
                        class="transcript-detail-btn"
                        data-turn-detail
                        :aria-expanded="showThinkingSummary || selectedTurn === turn.id"
                        aria-label="查看调度依据"
                        @click="toggleDetails(turn.id)"
                      >
                        <AppIcon :icon="Lightbulb" />
                      </button>
                    </div>
                  </div>

                  <div class="iv-turn-blocks">
                    <SpeechBlocks
                      class="transcript-text"
                      :student="roles.get(turn.roleId)?.type === 'student'"
                      :highlight-spans="turn.highlightSpans"
                      :highlights="turn.highlights"
                      :text="turn.text"
                    />
                  </div>

                  <EvidenceLinks
                    v-if="turn.decision.evidenceIds.length"
                    :ids="turn.decision.evidenceIds"
                    :evidence="evidencePool"
                    :remote="mode === 'live'"
                    compact
                    @open="(ev, evt) => openEvidence(ev, evt, turn)"
                  />

                  <div v-if="roles.get(turn.roleId)?.type === 'teacher'" class="iv-turn-foot-bar">
                    <button
                      type="button"
                      class="iv-foot-chip"
                      :class="{ 'is-active': turnReaction(turn.id).helpful }"
                      @click="handleToggleTurnReaction(turn.id, 'helpful')"
                    >
                      <AppIcon :icon="ThumbsUp" />
                      <span>有启发</span>
                    </button>
                    <button
                      type="button"
                      class="iv-foot-chip"
                      :class="{ 'is-active': turnReaction(turn.id).digDeeper }"
                      @click="handleToggleTurnReaction(turn.id, 'dig_deeper')"
                    >
                      <AppIcon :icon="SearchPlus" />
                      <span>想深挖</span>
                    </button>
                    <button
                      v-if="mode !== 'replay'"
                      type="button"
                      class="iv-foot-chip"
                      @click="selectMentionTeacher(roles.get(turn.roleId) ?? null)"
                    >
                      <span>@追问</span>
                    </button>
                  </div>

                  <Transition v-bind="expandMotion">
                    <div v-if="showThinkingSummary || selectedTurn === turn.id" class="transcript-decision">
                      <p v-if="turn.thinkingSummary" class="transcript-reason">
                        <strong>思考摘要：</strong>{{ turn.thinkingSummary }}
                      </p>
                      <p v-if="turn.decision.reason" class="transcript-reason">{{ turn.decision.reason }}</p>
                      <p
                        v-if="parseSpeakerGateReason(turn.decision.reason).skippedRoles.length"
                        class="transcript-reason"
                      >
                        本轮旁听：{{ parseSpeakerGateReason(turn.decision.reason).skippedRoles.map((s) => `${s.name}（${s.reason}）`).join('；') }}
                      </p>
                    </div>
                  </Transition>
                </div>
              </article>

              <p v-if="snapshot.convergenceNote" class="meta-text" style="text-align: center; padding: 8px 0;">
                {{ snapshot.convergenceNote }}
              </p>
              <p v-if="!filteredTranscriptTurns.length" class="transcript-empty">暂无相关发言记录</p>
            </div>
          </div>
        </Transition>
      </Teleport>

      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <div v-else class="meeting-empty-state liquid-glass-sheet">
      <p class="meta-text" role="status">
        {{ mode === 'live' ? (loading ? '正在查询场次…' : '等待查询场次…') : '找不到此圆桌项目，请从底部项目列表打开。' }}
      </p>
      <RouterLink v-if="mode === 'live' && !online" class="btn btn-secondary" :to="{ name: 'setup' }">
        返回新建页
      </RouterLink>
    </div>
  </section>
</template>
