<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import {
  AlertTriangle,
  AngleUp,
  ArrowLeft,
  ArrowRight,
  Cpu,
  FileText,
  Lightbulb,
  List,
  Pause,
  Play,
  Refresh,
  SearchPlus,
  Sidebar,
  SkipNext,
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
import SpeechBlocks from '../../components/SpeechBlocks.vue'
import { rolesForStage } from '../../services/campusAppearance'
import type { Evidence, RoleSnapshot, Turn } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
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
import {
  getActionBadge,
  getRoleTheme,
  parseSpeakerGateReason,
  type RoleThemeProfile,
} from '../../services/roleTheme'
import {
  configureStage,
  type CharacterAction,
  type CharacterEmotion,
  type StageSpeechBubble,
} from '../../services/stageState'
import { isDarkTheme } from '../../services/theme'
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

type WorkbenchTab = 'stream' | 'control' | 'compare'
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
const roles = computed(
  () => new Map(sceneRoles.value.map((role) => [role.id, role])),
)
const teacherRoles = computed(() => sceneRoles.value.filter((r) => r.type === 'teacher'))
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const latestTurn = computed(() => snapshot.value?.turns.at(-1))
const previousTurn = computed(() => {
  const turns = snapshot.value?.turns ?? []
  return turns.length >= 2 ? turns[turns.length - 2] : undefined
})

const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
const isDesktop = ref(typeof window !== 'undefined' ? window.innerWidth >= 960 : false)

const activeTab = ref<WorkbenchTab>('stream')
const mobileSheetOpen = ref(false)
const swimlaneOpen = ref(false)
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
const targetMentionRoleId = ref<string | null>(null)
const showThinkingSummary = ref<boolean>(getThinkingSummaryPref(props.id))

function toggleThinkingDisplay() {
  showThinkingSummary.value = !showThinkingSummary.value
  setThinkingSummaryPref(showThinkingSummary.value)
  setThinkingSummaryPref(showThinkingSummary.value, props.id)
}

const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()
const streamScrollEl = ref<HTMLElement>()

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
    label: '给本周落地清单',
    prompt: '请把建议收敛成未来 7 天内可直接执行、兼顾零散时段与周末整块时间的本周落地清单。',
  },
  {
    key: 'compare',
    label: '对比路线利弊',
    prompt: '请各位导师正面对比不同候选路线的确定性、4 周可验证产出与退路差异。',
  },
]

function turnRoundNum(turn: Pick<Turn, 'round' | 'seq'>) {
  return turn.round ?? turn.seq
}

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function roleTheme(role?: RoleSnapshot): RoleThemeProfile {
  if (!role) return getRoleTheme('stu')
  return getRoleTheme(role.id, role.name, role.expertise)
}

function roleThemeById(roleId: string): RoleThemeProfile {
  return roleTheme(roles.value.get(roleId))
}

function roleCardStyle(role?: RoleSnapshot) {
  const theme = roleTheme(role)
  return {
    '--role-accent': theme.accent,
    '--role-soft': isDarkTheme.value ? theme.darkSoftBg : theme.softBg,
    '--role-border': theme.border,
  }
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
  if (followingUp.value) return '正在发送追问并生成导师回应…'
  if (pausing.value) return '正在暂停会议…'
  if (isPaused.value) return '会议已暂停 · 可指定导师追问或继续会议'
  if (snap?.status === 'queued') return '正在排队启动圆桌…'
  if (snap?.status === 'running') {
    if (snap.progress.completedRounds !== undefined) {
      const currentRound = Math.min(snap.config.maxTurns, Math.max(1, snap.progress.currentRound || 1))
      return `第 ${currentRound} / ${snap.config.maxTurns} 轮讨论中…`
    }
    return `第 ${snap.turns.length} / ${snap.config.maxTurns} 轮推演中…`
  }
  if (snap?.status === 'failed') return snap.failure?.message || '本次生成中途中断'
  if (snap?.status === 'completed') return '圆桌已完成 · 仍可继续追问或查看结案报告'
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

// Pick which teacher shows floating thought bubbles above their head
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
  if (swimlaneOpen.value) return null
  if (!isDesktop.value && (mobileSheetOpen.value || inspectedRoleId.value)) return null
  const turn = latestTurn.value
  if (!turn) return null
  const speaker = roles.value.get(turn.roleId)
  const evIds = turn.decision.evidenceIds
  const firstEv = evIds.length ? evidencePool.value.find((e) => e.id === evIds[0]) : undefined
  return {
    roleId: turn.roleId,
    roleName: speaker?.name ?? '参与者',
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
  inspectedRole.value ? roleTheme(inspectedRole.value) : null,
)

const inspectedRoleTurns = computed(() => {
  if (!inspectedRoleId.value) return []
  return (snapshot.value?.turns ?? []).filter((t) => t.roleId === inspectedRoleId.value)
})

const inspectedRoleChanges = computed(() => {
  if (!inspectedRoleId.value) return []
  const changes: { round: number; isSupplement: boolean; field: string; after: string; confidencePct: number | null }[] = []
  for (const turn of snapshot.value?.turns ?? []) {
    for (const sc of turn.stateChanges ?? []) {
      if (sc.roleId === inspectedRoleId.value) {
        const afterText = typeof sc.after === 'string' ? sc.after : JSON.stringify(sc.after)
        changes.push({
          round: turnRoundNum(turn),
          isSupplement: Boolean(turn.isSupplement),
          field: sc.field,
          after: afterText,
          confidencePct: typeof sc.confidence === 'number' ? Math.round(sc.confidence * 100) : null,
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

// Multi-teacher viewpoint comparison data
const viewpointComparisonGroups = computed(() => {
  const all = snapshot.value?.turns ?? []
  return teacherRoles.value.map((teacher) => {
    const theme = roleTheme(teacher)
    const turns = all.filter((t) => t.roleId === teacher.id)
    const evidenceIds = Array.from(new Set(turns.flatMap((t) => t.decision.evidenceIds)))
    const hasSwitchOrGuard = turns.some(
      (t) => t.decision.action === 'switch_topic' || parseSpeakerGateReason(t.decision.reason).emotionEscalated,
    )
    return {
      role: teacher,
      shortName: shortRoleName(teacher.name),
      theme,
      turns,
      evidenceIds,
      hasSwitchOrGuard,
    }
  })
})

const activeSpeakingRoleName = computed(() => {
  if (!ttsState.speakingRoleId) return ''
  const role = roles.value.get(ttsState.speakingRoleId)
  return role ? shortRoleName(role.name) : ''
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
      if (r) {
        clues.push({
          label: '回应',
          roleId: r.id,
          roleName: shortRoleName(r.name),
          turnId: next.id,
          seq: next.seq,
        })
      }
      if (clues.length >= 2) break
    }
  } else {
    const prev = idx > 0 ? all[idx - 1] : undefined
    if (prev && prev.roleId !== current.roleId) {
      const pr = roles.value.get(prev.roleId)
      if (pr) {
        clues.push({
          label: pr.type === 'teacher' ? '交锋/接续' : '回应提问',
          roleId: pr.id,
          roleName: shortRoleName(pr.name),
          turnId: prev.id,
          seq: prev.seq,
        })
      }
    }
    const next = all[idx + 1]
    if (next && next.roleId !== current.roleId) {
      const nr = roles.value.get(next.roleId)
      if (nr && nr.type === 'teacher') {
        clues.push({
          label: '后续回应',
          roleId: nr.id,
          roleName: shortRoleName(nr.name),
          turnId: next.id,
          seq: next.seq,
        })
      }
    }
  }
  return clues
}

function openWorkbenchTab(tab: WorkbenchTab) {
  inspectedRoleId.value = null
  activeTab.value = tab
  if (!isDesktop.value) {
    mobileSheetOpen.value = true
  }
  setHeaderContextToggle(toggleControlPanel, isDesktop.value ? activeTab.value === 'control' : (mobileSheetOpen.value && activeTab.value === 'control'))
}

function closeMobileSheet() {
  mobileSheetOpen.value = false
  setHeaderContextToggle(toggleControlPanel, false)
}

function toggleControlPanel() {
  inspectedRoleId.value = null
  if (isDesktop.value) {
    activeTab.value = activeTab.value === 'control' ? 'stream' : 'control'
    setHeaderContextToggle(toggleControlPanel, activeTab.value === 'control')
  } else if (mobileSheetOpen.value && activeTab.value === 'control') {
    mobileSheetOpen.value = false
    setHeaderContextToggle(toggleControlPanel, false)
  } else {
    activeTab.value = 'control'
    mobileSheetOpen.value = true
    setHeaderContextToggle(toggleControlPanel, true)
  }
}

async function jumpToTurn(turnId: string) {
  inspectedRoleId.value = null
  swimlaneOpen.value = false
  transcriptFilterRoleId.value = null
  activeTab.value = 'stream'
  if (!isDesktop.value) mobileSheetOpen.value = true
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
  if (!role || targetMentionRoleId.value === role.id) {
    targetMentionRoleId.value = null
  } else {
    targetMentionRoleId.value = role.id
  }
  if (role && inspectedRoleId.value) {
    inspectedRoleId.value = null
    activeTab.value = 'stream'
    if (!isDesktop.value) mobileSheetOpen.value = false
  }
}

function handleFilterRoleFromControl(roleId: string | null) {
  transcriptFilterRoleId.value = roleId
  if (roleId) {
    activeTab.value = 'stream'
  }
}

function handleMentionFromControl(role: RoleSnapshot) {
  targetMentionRoleId.value = targetMentionRoleId.value === role.id ? null : role.id
  activeTab.value = 'stream'
}

function openEvidence(item: Evidence, event: MouseEvent, turn?: Turn) {
  const sessionId = props.id
  const load = props.mode === 'live' ? () => getLiveEvidence(sessionId, item.id) : undefined
  const speaker = turn ? roles.value.get(turn.roleId) : undefined
  const contextNote = turn && speaker
    ? `${shortRoleName(speaker.name)} · 第 ${turnRoundNum(turn)} 轮引用`
    : undefined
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

function playbackIntervalMs() {
  return Math.round(2400 / playbackSpeed.value)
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
  timer = window.setInterval(advance, playbackIntervalMs())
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
  const target = `/interviews/replay/${caseId}`
  recordLastRoundtable(target)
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
  targetMentionRoleId.value = null
  activeTab.value = 'stream'
}

async function handleLivePause() {
  if (props.mode !== 'live' || !online.value || isPaused.value || pausing.value) return
  clearSupplementNoticeTimer()
  supplementError.value = false
  const ok = await live.pauseSession('用户暂停并准备追问')
  if (ok) {
    supplementNotice.value = '会议已暂停：可选择「自动安排」或指定任意导师发起追问，也可以随时点击「继续会议」。'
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
    targetMentionRoleId.value = null
    activeTab.value = 'stream'
    supplementNotice.value = targetRole
      ? `已定向 @${shortRoleName(targetRole.name)} 追问并收到最新回应。`
      : '已发送追问，系统已自动安排最匹配导师完成回应。'
    supplementNoticeTimer = window.setTimeout(() => {
      supplementNotice.value = ''
    }, 6000)
  } catch (error) {
    supplementError.value = true
    supplementNotice.value = liveMessage(error)
    if (error instanceof LiveError && error.status === 409) {
      live.refresh()
    }
  } finally {
    supplementSubmitting.value = false
  }
}

function triggerQuickDirective(item: { key: ControlDirective; prompt: string }) {
  if (props.mode === 'local') {
    sendFollowUp(item.prompt, item.key)
  } else if (props.mode === 'live' && canSubmitLiveSupplement.value) {
    void sendLiveSupplement(item.prompt)
  }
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
  if (swipeStartY - endY > 36) {
    openWorkbenchTab('stream')
  }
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
      headerState.progressPercent = Math.min(
        100,
        Math.round((snap.progress.completedRounds / snap.config.maxTurns) * 100),
      )
      if (snap.status === 'completed') {
        headerState.progressText = `${snap.progress.completedRounds} / ${snap.config.maxTurns} 轮`
      } else {
        const currentRound = Math.min(snap.config.maxTurns, Math.max(1, snap.progress.currentRound || 1))
        headerState.progressText = `第 ${currentRound} / ${snap.config.maxTurns} 轮`
      }
    } else {
      headerState.progressPercent = Math.min(100, Math.round((snap.turns.length / snap.config.maxTurns) * 100))
      headerState.progressText = `${snap.turns.length} / ${snap.config.maxTurns} 轮`
    }
    const controlActive = isDesktop.value
      ? activeTab.value === 'control'
      : mobileSheetOpen.value && activeTab.value === 'control'
    setHeaderContextToggle(toggleControlPanel, controlActive)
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

  const shouldCondenseStage = swimlaneOpen.value || (!isDesktop.value && mobileSheetOpen.value)
  const cameraMode = inspectedRoleId.value && !shouldCondenseStage
    ? 'role-inspect'
    : !shouldCondenseStage && !completed.value && (latestTurn.value || thinkingRoleId.value)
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
      condensedProgress: shouldCondenseStage ? 0.72 : 0,
    },
    {
      onSelectRole: (role) => {
        swimlaneOpen.value = false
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
    const name = shortRoleName(targetMentionRole.value.name)
    return props.mode === 'live'
      ? `定向追问 @${name}（回车发送，后端将由该导师优先回应）…`
      : `定向追问 @${name}（回车发送，支持多轮持续探讨）…`
  }
  return props.mode === 'live'
    ? (isPaused.value
        ? '会议已暂停，输入追问并点选「自动安排」或指定导师回应…'
        : '输入追问或补充新约束（如每周时长/资源限制），支持指定导师回应…')
    : '输入追问继续圆桌讨论，或点上方控场胶囊…'
})

// Auto-scroll stream to latest turn + optional auto-speak TTS on new turn
watch(
  () => latestTurn.value?.id,
  (nextId, prevId) => {
    if (!nextId || nextId === prevId) return
    const turn = latestTurn.value
    if (turn && ttsState.autoSpeak && prevId !== undefined) {
      const speaker = roles.value.get(turn.roleId)
      speakRoleText(`turn:${turn.id}`, turn.text, turn.roleId, speaker?.name)
    }
    if (activeTab.value === 'stream' && !transcriptFilterRoleId.value) {
      void nextTick(() => {
        if (streamScrollEl.value) {
          streamScrollEl.value.scrollTo({
            top: streamScrollEl.value.scrollHeight,
            behavior: reducedMotion.matches ? 'auto' : 'smooth',
          })
        }
      })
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
    mobileSheetOpen,
    swimlaneOpen,
    activeTab,
    isDesktop,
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
      if (turnNumbers.value.has(turnId)) {
        await jumpToTurn(turnId)
      }
    }
  },
  { immediate: true, flush: 'post' },
)

watch([() => props.id, () => props.mode], () => {
  stopSpeech()
  supplementInput.value = ''
  supplementNotice.value = ''
  supplementError.value = false
  targetMentionRoleId.value = null
  transcriptFilterRoleId.value = null
  inspectedRoleId.value = null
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
  <section class="meeting-stage iv-stage" aria-label="圆桌会议">
    <!-- Top Stage HUD over Left 3D Roundtable (Replay Case Switcher + TTS Global Bar) -->
    <Teleport to="#stage-top-slot">
      <div v-if="snapshot" class="iv-stage-hud liquid-glass-bar" aria-label="圆桌快捷控制栏">
        <div v-if="mode === 'replay' && replayCases.length > 1" class="iv-case-switcher" role="tablist" aria-label="精选演示案例切换">
          <button
            v-for="(item, idx) in replayCases"
            :key="item.snapshots[0].id"
            type="button"
            role="tab"
            class="iv-case-pill"
            :class="{ 'is-active': item.snapshots[0].id === id }"
            :aria-selected="item.snapshots[0].id === id"
            :title="item.subtitle || item.title"
            @click="switchReplayCase(item.snapshots[0].id)"
          >
            <span class="iv-case-idx">0{{ idx + 1 }}</span>
            <span class="iv-case-title">{{ item.tags?.[0] || item.title.slice(0, 8) }}</span>
          </button>
        </div>

        <div v-else class="iv-stage-topic-pill">
          <span class="iv-live-dot" :class="{ 'is-active': waitingForLive || playing, 'is-failed': failed }" aria-hidden="true" />
          <span class="iv-stage-topic-text">
            {{ snapshot.progress.currentTopic || projectTitle }}
          </span>
        </div>

        <div v-if="ttsState.supported" class="iv-tts-controls">
          <button
            type="button"
            class="iv-hud-btn"
            :class="{ 'is-active': ttsState.autoSpeak }"
            :aria-pressed="ttsState.autoSpeak"
            title="开启后，新话轮到达时自动使用对应导师差异化声线朗读"
            @click="setAutoSpeak(!ttsState.autoSpeak)"
          >
            <AppIcon :icon="ttsState.autoSpeak ? VolumeHigh : VolumeMute" />
            <span>{{ ttsState.autoSpeak ? '声线连播开' : '声线播报' }}</span>
          </button>

          <button
            type="button"
            class="iv-hud-btn is-compact"
            title="切换语音播报倍速"
            @click="cycleTtsRate"
          >
            <span>{{ ttsState.rateMultiplier }}x</span>
          </button>

          <button
            v-if="ttsState.speakingKey"
            type="button"
            class="iv-hud-btn is-speaking-now"
            aria-label="停止当前语音播报"
            @click="stopSpeech"
          >
            <AppIcon :icon="Stop" />
            <span>{{ activeSpeakingRoleName || '停止' }}</span>
          </button>
        </div>
      </div>
    </Teleport>

    <template v-if="snapshot">
      <!-- Warning Toast (network/poll warnings that are distinct from failed status) -->
      <div v-if="warning && !failed" class="meeting-warning liquid-glass-bar" role="status">
        <span>{{ warning }}</span>
        <button type="button" class="ppc-glass-chip" @click="live.refresh()">刷新</button>
      </div>

      <!-- Mobile Half-Height Role Inspector Drawer (when tapping 3D character on mobile) -->
      <Teleport to="body">
        <Transition name="sheet-up">
          <aside
            v-if="!isDesktop && inspectedRole && !mobileSheetOpen"
            class="role-inspector-drawer iv-role-drawer liquid-glass-sheet"
            :style="roleCardStyle(inspectedRole)"
            aria-label="角色画像与发言详情"
          >
          <div class="role-drawer-head">
            <div class="role-drawer-identity">
              <span class="iv-avatar-ring">
                <img
                  v-if="avatarImage(inspectedRole)"
                  :src="avatarImage(inspectedRole)"
                  :alt="inspectedRole.name"
                  class="avatar-img avatar-md"
                />
                <span v-else class="avatar-circle avatar-md iv-avatar-fallback">
                  {{ shortRoleName(inspectedRole.name).slice(0, 1) }}
                </span>
              </span>
              <div class="role-drawer-meta">
                <div class="iv-role-title-row">
                  <strong class="role-drawer-name">{{ inspectedRole.name }}</strong>
                  <span v-if="inspectedRoleTheme" class="iv-stance-badge">{{ inspectedRoleTheme.stanceTag }}</span>
                </div>
                <span class="role-drawer-exp">{{ inspectedRole.expertise }}</span>
              </div>
            </div>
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

          <div class="role-drawer-scroll">
            <div v-if="inspectedRoleTheme" class="iv-role-persona-box">
              <div class="iv-role-intro-head">
                <span class="role-section-kicker">角色自述与思考立场</span>
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="iv-mini-action"
                  :class="{ 'is-playing': ttsState.speakingKey === `preview:${inspectedRole.id}` }"
                  @click="toggleRolePreviewTts(inspectedRole)"
                >
                  <AppIcon :icon="ttsState.speakingKey === `preview:${inspectedRole.id}` ? Stop : VolumeHigh" />
                  <span>{{ ttsState.speakingKey === `preview:${inspectedRole.id}` ? '停止试听' : `听声线 · ${inspectedRoleTheme.voiceProfile.toneLabel}` }}</span>
                </button>
              </div>
              <p class="iv-role-self-intro">“{{ inspectedRoleTheme.selfIntro }}”</p>
              <div class="iv-role-bounds">
                <p><strong>切入视角：</strong>{{ inspectedRoleTheme.angle }}</p>
                <p><strong>专业边界：</strong>{{ inspectedRole.knowledgeBoundary || inspectedRoleTheme.avoid }}</p>
              </div>
              <button
                v-if="inspectedRole.type === 'teacher' && mode !== 'replay'"
                type="button"
                class="iv-mention-cta"
                @click="selectMentionTeacher(inspectedRole)"
              >
                <span>@点名 {{ shortRoleName(inspectedRole.name) }} 回应当前问题</span>
                <AppIcon :icon="ArrowRight" />
              </button>
            </div>

            <div v-if="inspectedRoleChanges.length" class="role-state-box">
              <span class="role-section-kicker">本场认知演变 ({{ inspectedRoleChanges.length }})</span>
              <ul class="role-change-list">
                <li v-for="(sc, idx) in inspectedRoleChanges" :key="idx" class="role-change-item">
                  <span class="role-change-seq">
                    第 {{ sc.round }} 轮<template v-if="sc.isSupplement"> · 补充</template>
                  </span>
                  <span>{{ sc.field }}：{{ sc.after }}</span>
                  <span v-if="sc.confidencePct !== null" class="iv-conf-tag">{{ sc.confidencePct }}%</span>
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
                  class="role-turn-card"
                  :class="{ 'is-focused': focusedRoleTurnId === turn.id }"
                >
                  <div class="role-turn-head">
                    <span class="role-turn-topic">{{ turn.topic }}</span>
                    <div class="iv-turn-head-actions">
                      <span class="role-turn-seq" :class="{ 'is-supplement': turn.isSupplement }">
                        第 {{ turnRoundNum(turn) }} 轮
                      </span>
                      <button
                        v-if="ttsState.supported"
                        type="button"
                        class="iv-icon-chip"
                        :class="{ 'is-playing': ttsState.speakingKey === `turn:${turn.id}` }"
                        aria-label="朗读此条发言"
                        @click="toggleTurnTts(turn)"
                      >
                        <AppIcon :icon="ttsState.speakingKey === `turn:${turn.id}` ? Stop : VolumeHigh" />
                      </button>
                    </div>
                  </div>
                  <p class="role-turn-text"><HighlightText :text="turn.text" :highlights="turn.highlightSpans?.length ? turn.highlightSpans : turn.highlights" /></p>
                  <EvidenceLinks
                    v-if="turn.decision.evidenceIds.length"
                    :ids="turn.decision.evidenceIds"
                    :evidence="evidencePool"
                    :remote="mode === 'live'"
                    :accent="inspectedRoleTheme?.accent"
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

      <!-- Desktop Permanent Right Workbench / Mobile Fullscreen Interactive Sheet -->
      <Teleport to="body" :disabled="isDesktop">
        <aside
          v-if="isDesktop || mobileSheetOpen"
          class="desktop-right-panel iv-workbench liquid-glass-sheet"
          :class="{ 'is-mobile-sheet': !isDesktop }"
          aria-label="圆桌实时工作区"
        >
        <!-- Workbench Top Tab Header -->
        <header class="iv-wb-header">
          <div class="iv-wb-tabs" role="tablist" aria-label="圆桌视角切换">
            <button
              type="button"
              role="tab"
              class="iv-wb-tab"
              :class="{ 'is-active': !inspectedRole && activeTab === 'stream' }"
              :aria-selected="!inspectedRole && activeTab === 'stream'"
              @click="openWorkbenchTab('stream')"
            >
              <AppIcon :icon="List" />
              <span>实时对话流</span>
              <span class="iv-tab-badge">{{ snapshot.turns.length }}</span>
            </button>
            <button
              type="button"
              role="tab"
              class="iv-wb-tab"
              :class="{ 'is-active': !inspectedRole && activeTab === 'control' }"
              :aria-selected="!inspectedRole && activeTab === 'control'"
              @click="openWorkbenchTab('control')"
            >
              <AppIcon :icon="Cpu" />
              <span>画像控场台</span>
            </button>
            <button
              type="button"
              role="tab"
              class="iv-wb-tab"
              :class="{ 'is-active': !inspectedRole && activeTab === 'compare' }"
              :aria-selected="!inspectedRole && activeTab === 'compare'"
              @click="openWorkbenchTab('compare')"
            >
              <AppIcon :icon="Users" />
              <span>观点对比</span>
            </button>
          </div>

          <div class="iv-wb-header-actions">
            <button
              type="button"
              class="iv-thinking-toggle-pill"
              :class="{ 'is-active': showThinkingSummary }"
              :aria-pressed="showThinkingSummary"
              title="切换是否展开导师思考摘要与调度依据"
              @click="toggleThinkingDisplay"
            >
              <AppIcon :icon="Lightbulb" />
              <span>思考摘要</span>
            </button>
            <button
              type="button"
              class="iv-wb-icon-btn"
              title="打开宽屏多角色发言泳道视图"
              aria-label="打开多角色发言泳道视图"
              @click="swimlaneOpen = true"
            >
              <AppIcon :icon="Sidebar" />
            </button>
            <button
              v-if="!isDesktop"
              type="button"
              class="iv-wb-icon-btn"
              data-transcript-close
              aria-label="收起对话工作区"
              @click="closeMobileSheet"
            >
              <AppIcon :icon="X" />
            </button>
          </div>
        </header>

        <!-- Desktop Inline Role Inspector View (when a 3D character is clicked on desktop) -->
        <div v-if="isDesktop && inspectedRole && inspectedRoleTheme" class="iv-wb-body iv-inline-inspector" :style="roleCardStyle(inspectedRole)">
          <div class="iv-inline-inspector-bar">
            <button type="button" class="iv-back-chip" @click="inspectedRoleId = null">
              <AppIcon :icon="ArrowLeft" />
              <span>返回圆桌流</span>
            </button>
            <span class="iv-stance-badge">{{ inspectedRoleTheme.stanceTag }}</span>
          </div>

          <div class="iv-inspector-hero">
            <span class="iv-avatar-ring">
              <img
                v-if="avatarImage(inspectedRole)"
                :src="avatarImage(inspectedRole)"
                :alt="inspectedRole.name"
                class="avatar-img avatar-md"
              />
              <span v-else class="avatar-circle avatar-md iv-avatar-fallback">
                {{ shortRoleName(inspectedRole.name).slice(0, 1) }}
              </span>
            </span>
            <div class="iv-inspector-hero-meta">
              <h3>{{ inspectedRole.name }}</h3>
              <p>{{ inspectedRole.expertise }}</p>
            </div>
            <button
              v-if="ttsState.supported"
              type="button"
              class="iv-mini-action"
              :class="{ 'is-playing': ttsState.speakingKey === `preview:${inspectedRole.id}` }"
              @click="toggleRolePreviewTts(inspectedRole)"
            >
              <AppIcon :icon="ttsState.speakingKey === `preview:${inspectedRole.id}` ? Stop : VolumeHigh" />
              <span>{{ ttsState.speakingKey === `preview:${inspectedRole.id}` ? '停止' : inspectedRoleTheme.voiceProfile.toneLabel }}</span>
            </button>
          </div>

          <div class="iv-role-persona-box">
            <p class="iv-role-self-intro">“{{ inspectedRoleTheme.selfIntro }}”</p>
            <div class="iv-role-bounds">
              <p><strong>切入视角：</strong>{{ inspectedRoleTheme.angle }}</p>
              <p><strong>专业边界：</strong>{{ inspectedRole.knowledgeBoundary || inspectedRoleTheme.avoid }}</p>
            </div>
            <button
              v-if="inspectedRole.type === 'teacher' && mode !== 'replay'"
              type="button"
              class="iv-mention-cta"
              @click="selectMentionTeacher(inspectedRole)"
            >
              <span>@点名 {{ shortRoleName(inspectedRole.name) }} 回应问题</span>
              <AppIcon :icon="ArrowRight" />
            </button>
          </div>

          <div v-if="inspectedRoleChanges.length" class="role-state-box">
            <span class="role-section-kicker">本场认知演变 ({{ inspectedRoleChanges.length }})</span>
            <ul class="role-change-list">
              <li v-for="(sc, idx) in inspectedRoleChanges" :key="idx" class="role-change-item">
                <span class="role-change-seq">第 {{ sc.round }} 轮</span>
                <span>{{ sc.field }}：{{ sc.after }}</span>
                <span v-if="sc.confidencePct !== null" class="iv-conf-tag">{{ sc.confidencePct }}%</span>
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
                class="role-turn-card"
                :class="{ 'is-focused': focusedRoleTurnId === turn.id }"
              >
                <div class="role-turn-head">
                  <span class="role-turn-topic">{{ turn.topic }}</span>
                  <div class="iv-turn-head-actions">
                    <span class="role-turn-seq">第 {{ turnRoundNum(turn) }} 轮</span>
                    <button
                      v-if="ttsState.supported"
                      type="button"
                      class="iv-icon-chip"
                      :class="{ 'is-playing': ttsState.speakingKey === `turn:${turn.id}` }"
                      aria-label="朗读此条发言"
                      @click="toggleTurnTts(turn)"
                    >
                      <AppIcon :icon="ttsState.speakingKey === `turn:${turn.id}` ? Stop : VolumeHigh" />
                    </button>
                  </div>
                </div>
                <p class="role-turn-text"><HighlightText :text="turn.text" :highlights="turn.highlightSpans?.length ? turn.highlightSpans : turn.highlights" /></p>
                <EvidenceLinks
                  v-if="turn.decision.evidenceIds.length"
                  :ids="turn.decision.evidenceIds"
                  :evidence="evidencePool"
                  :remote="mode === 'live'"
                  :accent="inspectedRoleTheme.accent"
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
                    <span>{{ clue.label }} · {{ clue.roleName }} #{{ clue.seq }}</span>
                    <AppIcon :icon="ArrowRight" />
                  </button>
                </div>
              </li>
            </ul>
            <p v-else class="meta-text">该角色尚未发言。</p>
          </div>
        </div>

        <!-- TAB 1: Real-Time Differentiated Multi-Persona Stream -->
        <template v-else-if="activeTab === 'stream'">
          <div class="iv-filter-bar" role="tablist" aria-label="按角色筛选发言">
            <button
              type="button"
              role="tab"
              class="iv-filter-all"
              :class="{ 'is-active': transcriptFilterRoleId === null }"
              :aria-selected="transcriptFilterRoleId === null"
              @click="transcriptFilterRoleId = null"
            >
              全部 ({{ snapshot.turns.length }})
            </button>
            <button
              v-for="role in sceneRoles"
              :key="role.id"
              type="button"
              role="tab"
              class="iv-filter-role"
              :class="{ 'is-active': transcriptFilterRoleId === role.id }"
              :style="roleCardStyle(role)"
              :aria-selected="transcriptFilterRoleId === role.id"
              @click="transcriptFilterRoleId = transcriptFilterRoleId === role.id ? null : role.id"
            >
              <span class="iv-filter-dot" aria-hidden="true" />
              <span>{{ shortRoleName(role.name) }}</span>
            </button>
          </div>

          <div ref="streamScrollEl" class="iv-wb-body iv-stream-list">
            <article
              v-for="turn in filteredTranscriptTurns"
              :id="`turn-${turn.id}`"
              :key="turn.id"
              class="iv-turn-card"
              :class="{
                'is-student': roles.get(turn.roleId)?.type === 'student',
                'is-latest': latestTurn?.id === turn.id,
                'is-speaking-tts': ttsState.speakingKey === `turn:${turn.id}`,
              }"
              :style="roleCardStyle(roles.get(turn.roleId))"
            >
              <div :id="`heading-${turn.id}`" class="iv-turn-head" tabindex="-1">
                <button
                  type="button"
                  class="iv-turn-author"
                  @click="inspectedRoleId = turn.roleId"
                >
                  <span class="iv-avatar-ring">
                    <img
                      v-if="avatarImage(roles.get(turn.roleId))"
                      :src="avatarImage(roles.get(turn.roleId))"
                      :alt="roles.get(turn.roleId)?.name ?? '参与者'"
                      class="avatar-img avatar-xs"
                    />
                    <span v-else class="avatar-circle avatar-xs iv-avatar-fallback">
                      {{ shortRoleName(roles.get(turn.roleId)?.name ?? '角').slice(0, 1) }}
                    </span>
                  </span>
                  <span class="iv-author-meta">
                    <strong class="iv-author-name">{{ shortRoleName(roles.get(turn.roleId)?.name ?? '参与者') }}</strong>
                    <span class="iv-stance-mini">{{ roleThemeById(turn.roleId).stanceTag }}</span>
                  </span>
                </button>

                <div class="iv-turn-badges">
                  <span
                    class="iv-action-badge"
                    :style="{
                      color: getActionBadge(turn.decision.action, Boolean(turn.isSupplement)).accent,
                      background: isDarkTheme
                        ? getActionBadge(turn.decision.action, Boolean(turn.isSupplement)).darkSoftBg
                        : getActionBadge(turn.decision.action, Boolean(turn.isSupplement)).softBg,
                    }"
                  >
                    {{ getActionBadge(turn.decision.action, Boolean(turn.isSupplement)).label }}
                  </span>
                  <span class="iv-round-tag" :class="{ 'is-supplement': turn.isSupplement }">
                    第 {{ turnRoundNum(turn) }} 轮
                  </span>
                </div>
              </div>

              <!-- Cross-Role Interaction Clues & Topic -->
              <div class="iv-turn-submeta">
                <span class="iv-topic-pill">{{ turn.topic }}</span>
                <button
                  v-for="clue in relatedCluesForTurn(turn.id).slice(0, 1)"
                  :key="`${turn.id}-${clue.turnId}`"
                  type="button"
                  class="iv-clue-inline"
                  @click="jumpToTurn(clue.turnId)"
                >
                  <span>{{ clue.label }} · @{{ clue.roleName }}</span>
                </button>
              </div>

              <!-- Full Readable Statement with Semantic Layering (问题 / 讨论 / 结论) -->
              <div class="iv-turn-text iv-turn-blocks">
                <SpeechBlocks
                  :text="turn.text"
                  :student="roles.get(turn.roleId)?.type === 'student'"
                  :highlight-spans="turn.highlightSpans"
                  :highlights="turn.highlights"
                />
              </div>

              <!-- Inline Persona State Evolution Capsules -->
              <div v-if="turn.stateChanges?.length" class="iv-state-changes">
                <div v-for="(sc, scIdx) in turn.stateChanges" :key="scIdx" class="iv-state-pill">
                  <AppIcon :icon="Sparkles" />
                  <span>
                    <strong>画像更新 · {{ sc.field }}：</strong>{{ typeof sc.after === 'string' ? sc.after : JSON.stringify(sc.after) }}
                  </span>
                  <span v-if="typeof sc.confidence === 'number'" class="iv-conf-tag">
                    {{ Math.round(sc.confidence * 100) }}%
                  </span>
                </div>
              </div>

              <!-- RAG Evidence Links (upgraded component with role accent & live remote flag) -->
              <EvidenceLinks
                v-if="turn.decision.evidenceIds.length"
                :ids="turn.decision.evidenceIds"
                :evidence="evidencePool"
                :remote="mode === 'live'"
                :accent="roleThemeById(turn.roleId).accent"
                @open="(ev, evt) => openEvidence(ev, evt, turn)"
              />

              <!-- Compact Persona-Gate Scheduling & Thinking Summary Trace Bar -->
              <div
                v-if="turn.thinkingSummary || turn.decision.reason"
                class="iv-gate-mini"
                :class="{
                  'is-emotion': parseSpeakerGateReason(turn.decision.reason).emotionEscalated,
                  'is-thinking-open': showThinkingSummary,
                }"
              >
                <button
                  type="button"
                  class="iv-gate-mini-toggle"
                  data-turn-detail
                  :aria-expanded="showThinkingSummary || selectedTurn === turn.id"
                  @click="toggleDetails(turn.id)"
                >
                  <AppIcon :icon="Lightbulb" />
                  <span class="iv-gate-mini-summary">
                    {{ turn.thinkingSummary || parseSpeakerGateReason(turn.decision.reason).triggerSummary }}
                  </span>
                  <span class="iv-gate-more">{{ (showThinkingSummary || selectedTurn === turn.id) ? '收起' : '调度详情' }}</span>
                </button>

                <Transition name="fade-slide">
                  <div v-if="showThinkingSummary || selectedTurn === turn.id" class="iv-gate-expanded">
                    <p v-if="turn.thinkingSummary" class="iv-thinking-summary-line">
                      <strong>思考摘要：</strong>{{ turn.thinkingSummary }}
                    </p>
                    <p v-if="turn.decision.reason" class="iv-gate-raw">{{ turn.decision.reason }}</p>
                    <div
                      v-if="parseSpeakerGateReason(turn.decision.reason).skippedRoles.length"
                      class="iv-gate-skip-row"
                    >
                      <span class="iv-gate-skip-kicker">本轮旁听：</span>
                      <span
                        v-for="sk in parseSpeakerGateReason(turn.decision.reason).skippedRoles"
                        :key="sk.name"
                        class="iv-gate-skip-chip"
                      >
                        {{ sk.name }}（{{ sk.reason }}）
                      </span>
                    </div>
                  </div>
                </Transition>
              </div>

              <!-- Turn Footer Actions: TTS Voice + Micro-Feedback + Quick @Mention -->
              <div class="iv-turn-actions">
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="iv-turn-act-btn"
                  :class="{ 'is-playing': ttsState.speakingKey === `turn:${turn.id}` }"
                  @click="toggleTurnTts(turn)"
                >
                  <AppIcon :icon="ttsState.speakingKey === `turn:${turn.id}` ? Stop : VolumeHigh" />
                  <span>
                    {{ ttsState.speakingKey === `turn:${turn.id}` ? '停止朗读' : roleThemeById(turn.roleId).voiceProfile.toneLabel }}
                  </span>
                </button>

                <template v-if="roles.get(turn.roleId)?.type === 'teacher'">
                  <button
                    type="button"
                    class="iv-turn-act-btn"
                    :class="{ 'is-active': turnReaction(turn.id).helpful }"
                    :aria-pressed="turnReaction(turn.id).helpful"
                    @click="handleToggleTurnReaction(turn.id, 'helpful')"
                  >
                    <AppIcon :icon="ThumbsUp" />
                    <span>有启发</span>
                  </button>

                  <button
                    type="button"
                    class="iv-turn-act-btn"
                    :class="{ 'is-active-dig': turnReaction(turn.id).digDeeper }"
                    :aria-pressed="turnReaction(turn.id).digDeeper"
                    @click="handleToggleTurnReaction(turn.id, 'dig_deeper')"
                  >
                    <AppIcon :icon="SearchPlus" />
                    <span>想深挖</span>
                  </button>

                  <button
                    v-if="mode !== 'replay'"
                    type="button"
                    class="iv-turn-act-btn is-mention-btn"
                    :class="{ 'is-active': targetMentionRoleId === turn.roleId }"
                    @click="selectMentionTeacher(roles.get(turn.roleId) ?? null)"
                  >
                    <span>@追问 TA</span>
                  </button>
                </template>
              </div>
            </article>

            <div v-if="snapshot.convergenceNote" class="iv-convergence-banner" role="status">
              <AppIcon :icon="Sparkles" />
              <span>{{ snapshot.convergenceNote }}</span>
            </div>

            <div v-if="!filteredTranscriptTurns.length" class="iv-empty-list">
              <p>当前筛选角色尚未发言，可点击「全部」或推进下一轮。</p>
            </div>
          </div>
        </template>

        <!-- TAB 2: Persona-Driven Roundtable Control Console -->
        <div v-else-if="activeTab === 'control'" class="iv-wb-body">
          <ProgressDetails
            :progress="snapshot.progress"
            :config="snapshot.config"
            :snapshot="snapshot"
            :roles="sceneRoles"
            :mode="mode"
            :orchestrator-trace="live.orchestratorTrace.value"
            :configured-topology="configuredTopology"
            :active-turn="selectedTurnObj ?? latestTurn"
            :selected-filter-role-id="transcriptFilterRoleId"
            :target-mention-role-id="targetMentionRoleId"
            @filter-role="handleFilterRoleFromControl"
            @mention-role="handleMentionFromControl"
            @select-turn="jumpToTurn"
          />
        </div>

        <!-- TAB 3: Multi-Mentor Viewpoint Comparison -->
        <div v-else class="iv-wb-body iv-compare-view">
          <div class="iv-compare-intro">
            <strong>多导师立场与观点交锋对比</strong>
            <p>同一份学生画像下，每位导师基于不同评价标准与专业边界给出差异化判断。</p>
          </div>

          <div class="iv-compare-grid">
            <article
              v-for="group in viewpointComparisonGroups"
              :key="group.role.id"
              class="iv-compare-card"
              :style="roleCardStyle(group.role)"
            >
              <div class="iv-compare-card-head">
                <div class="iv-compare-author">
                  <span class="iv-avatar-ring">
                    <img
                      v-if="avatarImage(group.role)"
                      :src="avatarImage(group.role)"
                      :alt="group.role.name"
                      class="avatar-img avatar-xs"
                    />
                    <span v-else class="avatar-circle avatar-xs iv-avatar-fallback">
                      {{ group.shortName.slice(0, 1) }}
                    </span>
                  </span>
                  <div>
                    <strong>{{ group.role.name }}</strong>
                    <div class="iv-compare-tags">
                      <span class="iv-stance-mini">{{ group.theme.stanceTag }}</span>
                      <span v-if="group.hasSwitchOrGuard" class="iv-guard-mini">切题 / 护航</span>
                    </div>
                  </div>
                </div>

                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="iv-icon-chip"
                  :class="{ 'is-playing': ttsState.speakingKey === `preview:${group.role.id}` }"
                  :title="`试听${group.shortName}的${group.theme.voiceProfile.toneLabel}声线`"
                  @click="toggleRolePreviewTts(group.role)"
                >
                  <AppIcon :icon="ttsState.speakingKey === `preview:${group.role.id}` ? Stop : VolumeHigh" />
                </button>
              </div>

              <div class="iv-compare-angle">
                <p><strong>核心视角：</strong>{{ group.theme.angle }}</p>
                <p><strong>严守边界：</strong>{{ group.theme.avoid }}</p>
              </div>

              <div v-if="group.turns.length" class="iv-compare-turns">
                <div
                  v-for="t in group.turns"
                  :key="t.id"
                  class="iv-compare-point"
                >
                  <div class="iv-compare-point-head">
                    <span>第 {{ turnRoundNum(t) }} 轮 · {{ t.topic }}</span>
                    <button type="button" class="iv-link-mini" @click="jumpToTurn(t.id)">定位原话</button>
                  </div>
                  <p class="iv-compare-point-text">
                    <HighlightText
                      :text="t.text"
                      :highlights="t.highlightSpans?.length ? t.highlightSpans : t.highlights"
                    />
                  </p>
                </div>
              </div>
              <p v-else class="iv-compare-empty">本轮暂处于旁听状态，待触发相关画像议题或由你 @点名 切入。</p>

              <div class="iv-compare-foot">
                <span class="iv-compare-stat">发言 {{ group.turns.length }} 次 · 引用依据 {{ group.evidenceIds.length }} 份</span>
                <button
                  v-if="mode !== 'replay'"
                  type="button"
                  class="iv-mini-action"
                  @click="selectMentionTeacher(group.role)"
                >
                  <span>@点名追问</span>
                </button>
              </div>
            </article>
          </div>
        </div>

        <!-- Sticky Workbench Control & Composer Footer (Desktop Permanent + Mobile Sheet Footer) -->
        <footer class="iv-wb-footer">
          <!-- Failed Live Session Recovery (ALWAYS rendered when status === 'failed') -->
          <div v-if="mode === 'live' && failed" class="iv-failed-box" role="alert">
            <div class="iv-failed-head">
              <AppIcon :icon="AlertTriangle" />
              <div>
                <strong>实时生成中断</strong>
                <p>{{ snapshot.failure?.message || warning || '服务连接或推理中途中断，已完成的轮次已保留。' }}</p>
              </div>
            </div>
            <div class="iv-failed-actions">
              <button
                v-if="live.canResume.value"
                type="button"
                class="btn btn-primary iv-btn-sm"
                :disabled="resuming || !online"
                @click="live.resume()"
              >
                <AppIcon :icon="Play" />
                <span>{{ resuming ? '正在继续生成…' : '继续生成' }}</span>
              </button>
              <button
                type="button"
                class="btn btn-secondary iv-btn-sm"
                :disabled="loading || !online"
                @click="live.refresh()"
              >
                <AppIcon :icon="Refresh" />
                <span>重新拉取状态</span>
              </button>
              <RouterLink class="btn btn-secondary iv-btn-sm" :to="{ name: 'setup' }">
                <span>重开一场圆桌</span>
              </RouterLink>
            </div>
          </div>

          <!-- Persona-Driven Moderation Bar (@Mention + 3 High-Value Quick Directives) -->
          <div
            v-if="mode === 'local' || canSubmitLiveSupplement"
            class="iv-control-strip"
          >
            <div class="iv-mention-row" role="group" aria-label="点名定向导师回应">
              <span class="iv-strip-label">@点名</span>
              <button
                type="button"
                class="iv-mention-chip"
                :class="{ 'is-active': targetMentionRoleId === null }"
                @click="targetMentionRoleId = null"
              >
                {{ mode === 'live' ? '自动安排' : '全体评估' }}
              </button>
              <button
                v-for="teacher in teacherRoles"
                :key="teacher.id"
                type="button"
                class="iv-mention-chip"
                :class="{ 'is-active': targetMentionRoleId === teacher.id }"
                :style="roleCardStyle(teacher)"
                @click="selectMentionTeacher(teacher)"
              >
                <i class="iv-chip-dot" aria-hidden="true" />
                <span>@{{ shortRoleName(teacher.name) }}</span>
              </button>
            </div>

            <div class="iv-directive-row" aria-label="快捷深度引导">
              <button
                v-for="item in QUICK_DIRECTIVES"
                :key="item.key"
                type="button"
                class="iv-directive-chip"
                :disabled="mode === 'live' && (supplementSubmitting || !online)"
                @click="triggerQuickDirective(item)"
              >
                <AppIcon :icon="Sparkles" />
                <span>{{ item.label }}</span>
              </button>
            </div>
          </div>

          <!-- Local Mode Composer & Controls (Never locks after follow-up + explicit Finalize button) -->
          <template v-if="mode === 'local'">
            <LiquidComposer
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
                  <button type="button" class="ppc-glass-chip iv-finalize-chip" @click="finalizeLocalAndGoResult">
                    <span>生成结案报告</span>
                    <AppIcon :icon="ArrowRight" />
                  </button>
                </template>
                <RouterLink v-else class="ppc-glass-chip iv-finalize-chip" :to="{ name: 'result', params: { mode, id } }">
                  <span>查看结案报告</span>
                  <AppIcon :icon="ArrowRight" />
                </RouterLink>
                <button type="button" class="ppc-glass-chip" aria-label="重新开始" title="重新开始" @click="restart">
                  <AppIcon :icon="Refresh" />
                </button>
              </template>
            </LiquidComposer>
          </template>

          <!-- Replay Mode Full Showcase Controls (Play/Pause, Speed, Restart, Frame Jump, Report) -->
          <div v-else-if="mode === 'replay'" class="iv-replay-footer">
            <div v-if="replayTotalFrames > 2" class="iv-frame-scrubber" aria-label="按话轮进度跳转">
              <button
                v-for="idx in replayTotalFrames - 1"
                :key="idx"
                type="button"
                class="iv-frame-dot"
                :class="{
                  'is-passed': idx <= replayCurrentFrame,
                  'is-current': idx === replayCurrentFrame,
                }"
                :aria-label="`跳到第 ${idx} 条发言`"
                :title="`跳到第 ${idx} 条发言`"
                @click="jumpReplayFrame(idx)"
              />
            </div>

            <div class="meeting-dock-actions">
              <template v-if="completed">
                <RouterLink class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
                  <span>查看结案报告</span>
                  <AppIcon :icon="ArrowRight" />
                </RouterLink>
                <button type="button" class="ppc-glass-chip meeting-step-chip" @click="restart">
                  <AppIcon :icon="Refresh" />
                  <span>重播</span>
                </button>
              </template>
              <template v-else>
                <button type="button" class="btn btn-primary meeting-primary-btn" @click="playing ? pause() : play()">
                  <AppIcon :icon="playing ? Pause : Play" />
                  <span>{{ playing ? '暂停演示' : '自动演示' }}</span>
                </button>
                <button type="button" class="ppc-glass-chip meeting-step-chip" @click="step">
                  <AppIcon :icon="SkipNext" />
                  <span>下一条</span>
                </button>
                <button
                  type="button"
                  class="ppc-glass-chip meeting-icon-chip"
                  title="切换演示倍速"
                  @click="cyclePlaybackSpeed"
                >
                  <span>{{ playbackSpeed }}x</span>
                </button>
                <button
                  type="button"
                  class="ppc-glass-chip meeting-icon-chip"
                  aria-label="重新开始"
                  title="重新开始"
                  @click="restart"
                >
                  <AppIcon :icon="Refresh" />
                </button>
              </template>
            </div>
          </div>

          <!-- Live Mode Pause / Follow-up / Resume & Completed Composer -->
          <div v-else-if="canSubmitLiveSupplement" class="meeting-live-dock">
            <div class="iv-live-control-row">
              <span
                class="ppc-glass-chip meeting-live-chip"
                :class="{ 'is-paused': isPaused }"
                role="status"
              >
                <MetaballLoader v-if="waitingForLive || followingUp" :size="16" :speed="1.2" />
                <span>{{ (waitingForLive || isPaused || completed || followingUp || pausing) ? liveStatus : '联网后继续同步' }}</span>
              </span>

              <div class="iv-live-control-btns">
                <button
                  v-if="snapshot.status === 'running' && !isPaused"
                  type="button"
                  class="ppc-glass-chip iv-pause-btn"
                  :disabled="pausing || followingUp || !online"
                  @click="handleLivePause"
                >
                  <AppIcon :icon="Pause" />
                  <span>{{ pausing ? '暂停中…' : '暂停并追问' }}</span>
                </button>

                <button
                  v-if="isPaused"
                  type="button"
                  class="btn btn-primary iv-btn-sm"
                  :disabled="resuming || followingUp || !online"
                  @click="handleLiveResume"
                >
                  <AppIcon :icon="Play" />
                  <span>{{ resuming ? '继续中…' : '继续会议' }}</span>
                </button>

                <RouterLink
                  v-if="completed"
                  class="btn btn-primary iv-btn-sm"
                  :to="{ name: 'result', params: { mode, id } }"
                >
                  <span>查看结案报告</span>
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
            />
            <p
              v-if="supplementNotice"
              class="meeting-supplement-notice"
              :class="{ 'is-error': supplementError }"
              role="status"
            >
              {{ supplementNotice }}
            </p>
          </div>

          <!-- Live Mode Fallback Completed -->
          <div v-else-if="completed" class="meeting-dock-actions">
            <RouterLink class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
              <span>查看结案报告</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
          </div>
        </footer>
      </aside>
      </Teleport>

      <!-- Mobile Compact Floating Bottom Dock (when mobileSheetOpen is false) -->
      <div
        v-if="!isDesktop && !mobileSheetOpen && !inspectedRole"
        class="meeting-bottom-dock iv-mobile-dock liquid-glass-sheet"
        @touchstart.passive="onDockTouchStart"
        @touchend="onDockTouchEnd"
      >
        <div class="iv-mobile-quick-tabs">
          <button type="button" class="iv-mobile-qtab" @click="openWorkbenchTab('stream')">
            <AppIcon :icon="AngleUp" />
            <span>对话流 ({{ snapshot.turns.length }})</span>
          </button>
          <button type="button" class="iv-mobile-qtab" @click="openWorkbenchTab('control')">
            <AppIcon :icon="Cpu" />
            <span>画像控场</span>
          </button>
          <button type="button" class="iv-mobile-qtab" @click="openWorkbenchTab('compare')">
            <AppIcon :icon="Users" />
            <span>观点对比</span>
          </button>
        </div>

        <!-- Mobile Failed Recovery -->
        <div v-if="mode === 'live' && failed" class="iv-failed-box is-compact" role="alert">
          <p class="iv-failed-compact-msg">{{ snapshot.failure?.message || warning || '本次生成中断' }}</p>
          <div class="iv-failed-actions">
            <button
              v-if="live.canResume.value"
              type="button"
              class="btn btn-primary iv-btn-sm"
              :disabled="resuming || !online"
              @click="live.resume()"
            >
              <span>{{ resuming ? '重试中…' : '继续生成' }}</span>
            </button>
            <button type="button" class="btn btn-secondary iv-btn-sm" :disabled="loading || !online" @click="live.refresh()">
              <span>重新拉取</span>
            </button>
            <RouterLink class="btn btn-secondary iv-btn-sm" :to="{ name: 'setup' }">
              <span>重开圆桌</span>
            </RouterLink>
          </div>
        </div>

        <!-- Mobile Local Composer -->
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
              <button type="button" class="ppc-glass-chip iv-finalize-chip" @click="finalizeLocalAndGoResult">
                <span>结案报告</span>
              </button>
            </template>
            <RouterLink v-else class="ppc-glass-chip iv-finalize-chip" :to="{ name: 'result', params: { mode, id } }">
              <span>查看报告</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
            <button type="button" class="ppc-glass-chip" aria-label="重新开始" @click="restart">
              <AppIcon :icon="Refresh" />
            </button>
          </template>
        </LiquidComposer>

        <!-- Mobile Replay Actions -->
        <div v-else-if="mode === 'replay'" class="meeting-dock-actions">
          <template v-if="completed">
            <RouterLink class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
              <span>查看结案报告</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
            <button type="button" class="ppc-glass-chip meeting-icon-chip" aria-label="重新播放" @click="restart">
              <AppIcon :icon="Refresh" />
            </button>
          </template>
          <template v-else>
            <button type="button" class="btn btn-primary meeting-primary-btn" @click="playing ? pause() : play()">
              <AppIcon :icon="playing ? Pause : Play" />
              <span>{{ playing ? '暂停' : '自动演示' }}</span>
            </button>
            <button type="button" class="ppc-glass-chip meeting-step-chip" @click="step">
              <AppIcon :icon="SkipNext" />
              <span>下一条</span>
            </button>
            <button type="button" class="ppc-glass-chip meeting-icon-chip" @click="cyclePlaybackSpeed">
              <span>{{ playbackSpeed }}x</span>
            </button>
            <button type="button" class="ppc-glass-chip meeting-icon-chip" aria-label="重新开始" @click="restart">
              <AppIcon :icon="Refresh" />
            </button>
          </template>
        </div>

        <!-- Mobile Live Pause / Follow-up / Resume -->
        <div v-else-if="canSubmitLiveSupplement" class="meeting-live-dock">
          <div class="iv-live-control-row">
            <span class="ppc-glass-chip meeting-live-chip" :class="{ 'is-paused': isPaused }" role="status">
              <MetaballLoader v-if="waitingForLive || followingUp" :size="16" :speed="1.2" />
              <span>{{ (waitingForLive || isPaused || completed || followingUp || pausing) ? liveStatus : '联网后继续同步' }}</span>
            </span>

            <div class="iv-live-control-btns">
              <button
                v-if="snapshot.status === 'running' && !isPaused"
                type="button"
                class="ppc-glass-chip iv-pause-btn"
                :disabled="pausing || followingUp || !online"
                @click="handleLivePause"
              >
                <AppIcon :icon="Pause" />
                <span>{{ pausing ? '暂停中…' : '暂停并追问' }}</span>
              </button>

              <button
                v-if="isPaused"
                type="button"
                class="btn btn-primary iv-btn-sm"
                :disabled="resuming || followingUp || !online"
                @click="handleLiveResume"
              >
                <AppIcon :icon="Play" />
                <span>{{ resuming ? '继续中…' : '继续会议' }}</span>
              </button>

              <RouterLink
                v-if="completed"
                class="btn btn-primary iv-btn-sm"
                :to="{ name: 'result', params: { mode, id } }"
              >
                <span>结案报告</span>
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
          />
          <p v-if="supplementNotice" class="meeting-supplement-notice" :class="{ 'is-error': supplementError }" role="status">
            {{ supplementNotice }}
          </p>
        </div>

        <!-- Mobile Live Completed -->
        <div v-else class="meeting-dock-actions">
          <RouterLink v-if="completed" class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
            <span>查看结案报告</span>
            <AppIcon :icon="ArrowRight" />
          </RouterLink>
          <span v-else class="accent-value" role="status">{{ liveStatus }}</span>
        </div>
      </div>

      <!-- Wide Fullscreen Swimlane Timeline Overlay -->
      <Teleport to="body">
        <Transition name="sheet-up">
          <div
            v-if="swimlaneOpen"
            class="meeting-transcript-overlay iv-swimlane-modal"
            role="dialog"
            aria-modal="true"
            aria-label="多角色发言泳道视图"
          >
            <div class="transcript-top-bar">
              <div class="transcript-filter-avatars" role="tablist" aria-label="按角色高亮泳道">
                <button
                  type="button"
                  role="tab"
                  class="transcript-filter-all"
                  :class="{ 'is-active': transcriptFilterRoleId === null }"
                  :aria-selected="transcriptFilterRoleId === null"
                  @click="transcriptFilterRoleId = null"
                >
                  全部角色
                </button>
                <button
                  v-for="role in sceneRoles"
                  :key="role.id"
                  type="button"
                  role="tab"
                  class="transcript-avatar-btn"
                  :class="{ 'is-active': transcriptFilterRoleId === role.id }"
                  :style="{ borderColor: transcriptFilterRoleId === role.id ? roleTheme(role).accent : undefined }"
                  :aria-selected="transcriptFilterRoleId === role.id"
                  :aria-label="`高亮${role.name}`"
                  @click="transcriptFilterRoleId = transcriptFilterRoleId === role.id ? null : role.id"
                >
                  <img
                    v-if="avatarImage(role)"
                    :src="avatarImage(role)"
                    :alt="role.name"
                    class="avatar-img avatar-xs"
                  />
                  <span v-else class="avatar-circle avatar-xs iv-avatar-fallback" :style="{ background: roleTheme(role).accent }">
                    {{ shortRoleName(role.name).slice(0, 1) }}
                  </span>
                </button>
              </div>

              <div class="transcript-top-actions">
                <button
                  type="button"
                  class="transcript-close-btn liquid-glass-pill"
                  data-transcript-close
                  aria-label="关闭泳道视图"
                  @click="swimlaneOpen = false"
                >
                  <AppIcon :icon="X" />
                </button>
              </div>
            </div>

            <div class="swimlane-scroll-wrap" aria-label="竖向发言泳道视图">
              <div
                class="swimlane-vgrid"
                :style="{ '--lane-roles': Math.max(1, sceneRoles.length) }"
              >
                <div class="swimlane-vheader">
                  <div class="swimlane-vcorner">轮次</div>
                  <div
                    v-for="role in sceneRoles"
                    :key="`vh-${role.id}`"
                    class="swimlane-vrole-head iv-swim-head"
                    :style="roleCardStyle(role)"
                    :class="{ 'is-dimmed': transcriptFilterRoleId !== null && transcriptFilterRoleId !== role.id }"
                  >
                    <img
                      v-if="avatarImage(role)"
                      :src="avatarImage(role)"
                      :alt="role.name"
                      class="avatar-img avatar-xs"
                    />
                    <span v-else class="avatar-circle avatar-xs iv-avatar-fallback">
                      {{ shortRoleName(role.name).slice(0, 1) }}
                    </span>
                    <span class="swimlane-role-name">{{ shortRoleName(role.name) }}</span>
                    <span class="iv-swim-stance">{{ roleTheme(role).stanceTag }}</span>
                  </div>
                </div>

                <div
                  v-for="turn in snapshot.turns"
                  :key="`vrow-${turn.id}`"
                  class="swimlane-vrow"
                >
                  <div class="swimlane-vseq" :class="{ 'is-supplement': turn.isSupplement }">
                    <span>第{{ turnRoundNum(turn) }}轮</span>
                    <span v-if="turn.isSupplement" class="swimlane-vsupp">补充</span>
                  </div>
                  <div
                    v-for="role in sceneRoles"
                    :key="`vcell-${turn.id}-${role.id}`"
                    class="swimlane-vcell"
                    :class="{ 'is-dimmed': transcriptFilterRoleId !== null && transcriptFilterRoleId !== role.id }"
                  >
                    <div
                      v-if="turn.roleId === role.id"
                      class="swimlane-card iv-swim-card liquid-glass"
                      :style="roleCardStyle(role)"
                    >
                      <button
                        type="button"
                        class="swimlane-card-main"
                        @click="jumpToTurn(turn.id)"
                      >
                        <span class="swimlane-card-topic">{{ turn.topic }}</span>
                        <span class="swimlane-card-text">
                          <HighlightText
                            :text="turn.text"
                            :highlights="turn.highlightSpans?.length ? turn.highlightSpans : turn.highlights"
                          />
                        </span>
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
                          <span>{{ ev.label || '引用依据' }}</span>
                        </button>
                      </div>
                    </div>
                    <span v-else class="swimlane-vline" aria-hidden="true" />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </Transition>
      </Teleport>

      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <!-- Empty / Loading / Error State when Snapshot Unavailable -->
    <div v-else class="meeting-empty-state liquid-glass-sheet">
      <p class="meta-text" role="status">
        {{
          mode === 'live'
            ? (warning || (loading ? '正在连接圆桌场次…' : '等待同步圆桌场次…'))
            : '找不到此圆桌项目，请新建圆桌或从「我的记录」打开。'
        }}
      </p>
      <div class="iv-empty-actions">
        <button
          v-if="mode === 'live' && online"
          type="button"
          class="btn btn-primary iv-btn-sm"
          :disabled="loading"
          @click="live.refresh()"
        >
          <AppIcon :icon="Refresh" />
          <span>重新拉取状态</span>
        </button>
        <RouterLink class="btn btn-secondary iv-btn-sm" :to="{ name: 'setup' }">
          <span>重开一场圆桌</span>
        </RouterLink>
      </div>
    </div>
  </section>
</template>
