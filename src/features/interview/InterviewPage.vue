<script setup lang="ts">
import { contextMotion, expandMotion, reducedMotion, sheetMotion, vReveal } from '../../services/motion'
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { AngleUp, ArrowRight, FileText, Lightbulb, List, Pause, Play, Refresh, Sidebar, SkipNext, X } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import SpeechBlocks from '../../components/SpeechBlocks.vue'
import LiquidComposer from '../../components/LiquidComposer.vue'
import MetaballLoader from '../../components/MetaballLoader.vue'
import ProgressDetails from '../../components/ProgressDetails.vue'
import type { Evidence, RoleSnapshot } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { rolesForStage } from '../../services/campusAppearance'
import { headerState, setHeaderContextToggle } from '../../services/headerState'
import { getLiveEvidence } from '../../services/live'
import { recordLastRoundtable } from '../../services/onboarding'
import { online } from '../../services/platform'
import {
  advanceLocalSimulation,
  appendLocalFollowUp,
  defaultLocalCatalog,
  findProject,
  getLocalSimulation,
  getLocalSnapshot,
  resetLocalSimulation,
  setActivePlayingProject,
  updateLocalRoles,
} from '../../services/projects'
import { advanceReplay, findReplayCase, replayFrame, resetReplay } from '../../services/replay'
import {
  configureStage,
  type CharacterAction,
  type CharacterEmotion,
  type StageSpeechBubble,
} from '../../services/stageState'
import { useLiveInterview } from './useLiveInterview'

const props = defineProps<{
  mode: 'live' | 'replay' | 'local'
  id: string
}>()

const route = useRoute()
const router = useRouter()

const replay = computed(() => (props.mode === 'replay' ? findReplayCase(props.id) : undefined))
const localSim = computed(() => (props.mode === 'local' ? getLocalSimulation(props.id) : undefined))
const live = useLiveInterview(computed(() => (props.mode === 'live' ? props.id : undefined)))
const { warning, loading, resuming } = live

const snapshot = computed(() => {
  if (replay.value) return replayFrame(replay.value)
  if (localSim.value) return getLocalSnapshot(props.id)
  return live.snapshot.value
})
const evidencePool = computed(() => replay.value?.evidence ?? localSim.value?.evidence ?? [])
const completed = computed(() => snapshot.value?.status === 'completed')
const participantOverrides = ref<Record<string, Pick<RoleSnapshot, 'name' | 'expertise'>>>({})
const roles = computed(
  () =>
    new Map(
      snapshot.value?.roles.map((role) => [
        role.id,
        { ...role, ...participantOverrides.value[role.id] },
      ]) ?? [],
    ),
)
const sceneRoles = computed(
  () =>
    snapshot.value?.roles
      .map((role) => roles.value.get(role.id))
      .filter((role): role is RoleSnapshot => Boolean(role)) ?? [],
)
const stageRoles = computed(() => rolesForStage(sceneRoles.value, snapshot.value?.config.background))
const teacherRoles = computed(() => sceneRoles.value.filter((r) => r.type === 'teacher'))
const teacherOrder = computed(() => teacherRoles.value.map((r) => r.id))
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const latestTurn = computed(() => snapshot.value?.turns.at(-1))
// A final snapshot can contain both the last reply and the completed status.
const closingReply = ref(false)
let closeTimer: number | undefined
watch([completed, () => latestTurn.value?.id, () => props.id], ([done, id, project], [, previous, lastProject]) => {
  window.clearTimeout(closeTimer)
  closingReply.value = done && !!id && !!previous && previous !== id && project === lastProject
  if (closingReply.value) closeTimer = window.setTimeout(() => { closingReply.value = false }, 2000)
})
const previousTurn = computed(() => {
  const turns = snapshot.value?.turns ?? []
  return turns.length >= 2 ? turns[turns.length - 2] : undefined
})

const selectedTurn = ref<string>()
const showContext = ref(false)
const followUpInput = ref('')
const playing = ref(false)
const fullLogOpen = ref(false)
const transcriptView = ref<'chat' | 'lanes'>('chat')
const inspectedRoleId = ref<string | null>(null)
const focusedRoleTurnId = ref<string | null>(null)
const transcriptFilterRoleId = ref<string | null>(null)
const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()

let timer: number | undefined
let swipeStartY = 0

const roleEditing = computed(() => props.mode === 'local' && localSim.value?.frame === 0 && !playing.value)
const selectedRoleIds = computed(() => sceneRoles.value.map((role) => role.id))

const waitingForLive = computed(() =>
  props.mode === 'live' && Boolean(snapshot.value) &&
  ['queued', 'running'].includes(snapshot.value?.status ?? '') && online.value,
)

const liveStatus = computed(() => {
  if (snapshot.value?.status === 'queued') return '正在排队'
  if (snapshot.value?.status === 'running') return '正在推演下一轮…'
  if (snapshot.value?.status === 'failed') return '本次生成中断，可点击重试继续'
  if (snapshot.value?.status === 'completed') return '已完成'
  return ''
})

const projectTitle = computed(() => {
  return findProject(props.mode, props.id)?.title ?? replay.value?.title ?? localSim.value?.title ?? '圆桌对话'
})

// Only a recorded next turn can identify a listener who is preparing to speak.
const thinkingRoleId = computed(() => {
  if (!playing.value || completed.value) return undefined
  const frames = replay.value?.snapshots ?? localSim.value?.snapshots
  const next = frames?.find(frame => frame.turns.length > (snapshot.value?.turns.length ?? 0))
  const id = next?.turns[snapshot.value?.turns.length ?? 0]?.roleId
  return id !== latestTurn.value?.roleId ? id : undefined
})

const activeSpeechBubble = computed<StageSpeechBubble | null>(() => {
  if (fullLogOpen.value || inspectedRoleId.value) return null
  const turn = latestTurn.value
  if (!turn) return null
  const speaker = roles.value.get(turn.roleId)
  return {
    roleId: turn.roleId,
    roleName: speaker?.name ?? '参与者',
    student: speaker?.type === 'student',
    highlights: turn.highlights,
    text: turn.text,
    seq: turn.seq,
    turnId: turn.id,
  }
})

const inspectedRole = computed(() =>
  inspectedRoleId.value ? roles.value.get(inspectedRoleId.value) ?? null : null,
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
        const afterText = typeof sc.after === 'string' ? sc.after : JSON.stringify(sc.after)
        changes.push({ seq: turn.seq, field: sc.field, after: afterText })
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

interface TurnClue {
  label: string
  roleId: string
  roleName: string
  turnId: string
  seq: number
}

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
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
    for (let i = idx - 1; i >= 0; i--) {
      const prev = all[i]
      const r = roles.value.get(prev.roleId)
      if (r?.type === 'student') {
        clues.push({
          label: '回应提问',
          roleId: r.id,
          roleName: shortRoleName(r.name),
          turnId: prev.id,
          seq: prev.seq,
        })
        break
      }
    }
    const next = all[idx + 1]
    if (next && next.roleId !== current.roleId) {
      const nr = roles.value.get(next.roleId)
      if (nr && nr.type === 'teacher') {
        clues.push({
          label: '接续补充',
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

async function jumpToRoleClue(clue: TurnClue) {
  inspectedRoleId.value = clue.roleId
  focusedRoleTurnId.value = clue.turnId
  await nextTick()
  const el = document.getElementById(`role-turn-${clue.turnId}`)
  el?.scrollIntoView({ block: 'center', behavior: reducedMotion.matches ? 'auto' : 'smooth' })
}

async function jumpFromSwimlane(turnId: string) {
  transcriptView.value = 'chat'
  transcriptFilterRoleId.value = null
  selectedTurn.value = turnId
  await nextTick()
  focusTurn(turnId)
}

function toggleContext() {
  showContext.value = !showContext.value
  setHeaderContextToggle(toggleContext, showContext.value)
}

function syncHeaderAndStage() {
  headerState.title = projectTitle.value
  const snap = snapshot.value
  if (snap && snap.config.maxTurns > 0) {
    headerState.showProgress = true
    headerState.progressPercent = Math.min(100, Math.round((snap.turns.length / snap.config.maxTurns) * 100))
    headerState.progressText = `${snap.turns.length} / ${snap.config.maxTurns} 轮`
    setHeaderContextToggle(toggleContext, showContext.value)
  } else {
    headerState.showProgress = false
    headerState.progressText = ''
    setHeaderContextToggle(undefined)
  }

  const roleActions: Record<string, CharacterAction> = {}
  const roleEmotions: Record<string, CharacterEmotion> = {}
  const activeRoles = stageRoles.value.length ? stageRoles.value : defaultLocalCatalog.roles.slice(0, 3)

  const finished = completed.value && !closingReply.value
  if (finished) {
    activeRoles.forEach((r) => {
      roleActions[r.id] = 'celebrating'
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
        const takingNotes = r.type === 'student' && latestTurn.value?.decision.evidenceIds.length
        roleActions[r.id] = takingNotes ? 'writing' : r.id === previousTurn.value?.roleId ? 'nodding' : 'listening'
      }
    })
  }

  const cameraMode = inspectedRoleId.value && !fullLogOpen.value
    ? 'role-inspect'
    : !fullLogOpen.value && !finished && (latestTurn.value || thinkingRoleId.value)
      ? 'meeting-focus'
      : 'overview'

  recordLastRoundtable(`/interviews/${props.mode}/${props.id}`)
  configureStage(
    {
      visible: true,
      sceneKey: `${props.mode}:${props.id}`,
      cameraMode,
      studentCallout: false,
      roles: activeRoles,
      catalogRoles: defaultLocalCatalog.roles,
      activeRoleId: finished ? undefined : latestTurn.value?.roleId,
      inspectedRoleId: inspectedRoleId.value ?? undefined,
      turnId: latestTurn.value?.id,
      paired: latestTurn.value?.decision.action === 'ask' || previousTurn.value?.decision.action === 'ask',
      waiting: waitingForLive.value,
      thinkingRoleId: thinkingRoleId.value,
      linkFromRoleId: previousTurn.value?.roleId,
      linkToRoleId: latestTurn.value?.roleId,
      roleActions,
      roleEmotions,
      speechBubble: activeSpeechBubble.value,
      editable: roleEditing.value,
      condensedProgress: fullLogOpen.value ? 0.72 : 0,
    },
    {
      onAddRole: addSceneRole,
      onRemoveRole: removeSceneRole,
      onSaveRole: saveParticipant,
      onSelectRole: (role) => {
        fullLogOpen.value = false
        inspectedRoleId.value = inspectedRoleId.value === role.id ? null : role.id
        return true
      },
      onBubbleClick: (bubble) => {
        inspectedRoleId.value = null
        fullLogOpen.value = true
        selectedTurn.value = bubble.turnId
        void nextTick(() => focusTurn(bubble.turnId))
      },
    },
  )
}

function avatarTone(role?: RoleSnapshot) {
  if (!role || role.type === 'student') return 'avatar-student'
  return teacherOrder.value[1] === role.id ? 'avatar-teacher-b' : 'avatar-teacher-a'
}

function avatarChar(role?: RoleSnapshot) {
  if (!role) return '角'
  if (role.type === 'student') return '学'
  return role.name.slice(0, 1) || '师'
}

function saveParticipant(role: RoleSnapshot) {
  participantOverrides.value = {
    ...participantOverrides.value,
    [role.id]: { name: role.name, expertise: role.expertise },
  }
}

function addSceneRole(role: RoleSnapshot) {
  if (!roleEditing.value || selectedRoleIds.value.includes(role.id) || selectedRoleIds.value.length >= 6) return
  updateLocalRoles(props.id, [...selectedRoleIds.value, role.id])
}

function removeSceneRole(role: RoleSnapshot) {
  if (!roleEditing.value) return
  const nextIds = selectedRoleIds.value.filter((id) => id !== role.id)
  const nextRoles = nextIds.map((id) => defaultLocalCatalog.roles.find((item) => item.id === id))
  if (
    nextIds.length < 2 ||
    !nextRoles.some((item) => item?.type === 'student') ||
    !nextRoles.some((item) => item?.type === 'teacher')
  ) {
    return
  }
  updateLocalRoles(props.id, nextIds)
}

function openEvidence(item: Evidence, event: MouseEvent) {
  const sessionId = props.id
  const load = props.mode === 'live' ? () => getLiveEvidence(sessionId, item.id) : undefined
  void evidenceDialog.value?.open(item, event, load)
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
  timer = window.setInterval(advance, 2200)
}

async function step() {
  pause()
  selectedTurn.value = undefined
  if (route.hash) await router.replace({ hash: '' })
  advance()
}

async function restart() {
  pause()
  inspectedRoleId.value = null
  if (route.hash) await router.replace({ hash: '' })
  if (replay.value) resetReplay(replay.value, true)
  else if (localSim.value) resetLocalSimulation(props.id)
}

function sendFollowUp() {
  if (props.mode !== 'local' || !followUpInput.value.trim()) return
  pause()
  appendLocalFollowUp(props.id, followUpInput.value)
  followUpInput.value = ''
}

function toggleDetails(turnId: string) {
  pause()
  selectedTurn.value = selectedTurn.value === turnId ? undefined : turnId
}

function focusTurn(turnId: string) {
  const el = document.getElementById(`turn-${turnId}`) ?? document.getElementById(`heading-${turnId}`)
  el?.scrollIntoView({ block: 'center', behavior: reducedMotion.matches ? 'auto' : 'smooth' })
}

function openFullTranscript() {
  inspectedRoleId.value = null
  fullLogOpen.value = true
}

function closeFullTranscript() {
  fullLogOpen.value = false
  transcriptFilterRoleId.value = null
}

function onDockTouchStart(e: TouchEvent) {
  swipeStartY = e.touches[0]?.clientY ?? 0
}

function onDockTouchEnd(e: TouchEvent) {
  const endY = e.changedTouches[0]?.clientY ?? swipeStartY
  if (swipeStartY - endY > 36) {
    openFullTranscript()
  }
}

function pauseWhenHidden() {
  if (document.hidden) pause()
}

watch(
  [
    snapshot,
    projectTitle,
    sceneRoles,
    latestTurn,
    previousTurn,
    roleEditing,
    fullLogOpen,
    inspectedRoleId,
    closingReply,
    waitingForLive,
    thinkingRoleId,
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
        fullLogOpen.value = true
        selectedTurn.value = turnId
        await nextTick()
        focusTurn(turnId)
      }
    }
  },
  { immediate: true, flush: 'post' },
)

watch([playing, () => props.mode, () => props.id], ([isPlaying, mode, id]) => {
  setActivePlayingProject(isPlaying ? `${mode}:${id}` : null)
}, { immediate: true })

onMounted(() => {
  document.addEventListener('visibilitychange', pauseWhenHidden)
})

onUnmounted(() => {
  window.clearTimeout(closeTimer)
  pause()
  setActivePlayingProject(null)
  setHeaderContextToggle(undefined)
  document.removeEventListener('visibilitychange', pauseWhenHidden)
})
</script>

<template>
  <section class="meeting-stage" aria-label="圆桌会议">
    <template v-if="snapshot">
      <!-- Context Drawer (toggled from topbar Sliders button) -->
      <Transition v-bind="contextMotion">
        <div v-if="showContext" class="meeting-context-popover liquid-glass-sheet">
          <div class="meeting-context-head">
            <span>访谈背景与进度</span>
            <button type="button" class="icon-btn" aria-label="关闭背景" @click="toggleContext">
              <AppIcon :icon="X" />
            </button>
          </div>
          <ProgressDetails :snapshot="snapshot" :roles="sceneRoles" />
        </div>
      </Transition>

      <div v-if="warning" class="meeting-warning liquid-glass-bar" role="status">
        <span>{{ warning }}</span>
        <button
          v-if="mode === 'live' && snapshot.status === 'failed'"
          type="button"
          class="ppc-glass-chip"
          :disabled="resuming"
          @click="live.resume()"
        >
          {{ resuming ? '正在重试…' : '继续生成' }}
        </button>
      </div>

      <!-- Half-Height Role Inspector Drawer (opened by clicking any 3D character) -->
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
            <div class="role-state-box liquid-glass">
              <span class="role-section-kicker">当前状态与关注</span>
              <p class="role-boundary-text">{{ inspectedRole.knowledgeBoundary }}</p>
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
                    <span class="role-turn-seq">第 {{ turn.seq }} 轮</span>
                  </div>
                  <SpeechBlocks class="role-turn-text" :student="inspectedRole.type === 'student'" :highlights="turn.highlights" :text="turn.text" />
                  <EvidenceLinks
                    v-if="turn.decision.evidenceIds.length"
                    :ids="turn.decision.evidenceIds"
                    :evidence="evidencePool"
                    @open="openEvidence"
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

      <!-- Default Compact Bottom Meeting Dock (Swipe Up or Tap Handle for Full Transcript) -->
      <div
        v-if="!fullLogOpen && !inspectedRole"
        class="meeting-bottom-dock liquid-glass-sheet"
        @touchstart.passive="onDockTouchStart"
        @touchend="onDockTouchEnd"
      >
        <button
          type="button"
          class="transcript-pull-handle"
          aria-label="上滑查看全部聊天记录"
          @click="openFullTranscript"
        >
          <span class="pull-pill-bar" aria-hidden="true" />
          <span class="pull-label">
            <AppIcon :icon="AngleUp" />
            <span>全部记录 ({{ snapshot.turns.length }})</span>
          </span>
        </button>

        <LiquidComposer
          v-if="mode === 'local'"
          v-model="followUpInput"
          placeholder="输入追问继续讨论…"
          submit-aria-label="发送追问"
          :rows="1"
          @submit="sendFollowUp"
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
            </template>
            <RouterLink v-else class="ppc-glass-chip" :to="{ name: 'result', params: { mode, id } }">
              <span>查看结果</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
            <button type="button" class="ppc-glass-chip" aria-label="重新开始" @click="restart">
              <AppIcon :icon="Refresh" />
            </button>
          </template>
        </LiquidComposer>

        <div v-else-if="mode === 'replay'" class="meeting-dock-actions">
          <template v-if="completed">
            <RouterLink class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
              <span>查看访谈结果</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
            <button type="button" class="ppc-glass-chip meeting-icon-chip" aria-label="重新播放" @click="restart">
              <AppIcon :icon="Refresh" />
            </button>
          </template>
          <template v-else>
            <button type="button" class="btn btn-primary meeting-primary-btn" @click="playing ? pause() : play()">
              <AppIcon :icon="playing ? Pause : Play" />
              <span>{{ playing ? '暂停' : '继续播放' }}</span>
            </button>
            <button type="button" class="ppc-glass-chip meeting-step-chip" @click="step">
              <AppIcon :icon="SkipNext" />
              <span>下一轮</span>
            </button>
          </template>
        </div>

        <div v-else class="meeting-dock-actions">
          <RouterLink v-if="completed" class="btn btn-primary meeting-primary-btn" :to="{ name: 'result', params: { mode, id } }">
            <span>查看访谈结果</span>
            <AppIcon :icon="ArrowRight" />
          </RouterLink>
          <div v-else-if="waitingForLive" class="meeting-live-status">
            <MetaballLoader :size="28" :speed="1.2" />
            <span>{{ liveStatus }}</span>
          </div>
          <span v-else class="accent-value" role="status">{{ liveStatus }}</span>
        </div>
      </div>

      <!-- Fullscreen Transparent Transcript Overlay (3D Roundtable stays stationary behind) -->
      <Teleport to="body">
        <Transition v-bind="sheetMotion">
          <div
            v-if="fullLogOpen"
            class="meeting-transcript-overlay"
            role="dialog"
            aria-modal="true"
            aria-label="全部聊天记录"
          >
          <div class="transcript-top-bar">
            <div class="transcript-filter-avatars" role="tablist" aria-label="按角色筛选记录">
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
                :aria-label="`只看${role.name}`"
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
                class="transcript-close-btn liquid-glass-pill"
                :aria-label="transcriptView === 'chat' ? '切换到发言泳道视图' : '切换到对话流视图'"
                :title="transcriptView === 'chat' ? '发言泳道视图' : '对话流视图'"
                @click="transcriptView = transcriptView === 'chat' ? 'lanes' : 'chat'"
              >
                <AppIcon :icon="transcriptView === 'chat' ? Sidebar : List" />
              </button>

              <button
                type="button"
                class="transcript-close-btn liquid-glass-pill"
                data-transcript-close
                aria-label="关闭全部聊天记录"
                @click="closeFullTranscript"
              >
                <AppIcon :icon="X" />
              </button>
            </div>
          </div>

          <div v-if="transcriptView === 'lanes'" class="swimlane-scroll-wrap" aria-label="竖向发言泳道视图">
            <div
              class="swimlane-vgrid"
              :style="{ '--lane-roles': Math.max(1, sceneRoles.length) }"
            >
              <div class="swimlane-vheader">
                <div class="swimlane-vcorner">轮次</div>
                <div
                  v-for="role in sceneRoles"
                  :key="`vh-${role.id}`"
                  class="swimlane-vrole-head"
                  :class="{ 'is-dimmed': transcriptFilterRoleId !== null && transcriptFilterRoleId !== role.id }"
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
                  <span class="swimlane-role-name">{{ shortRoleName(role.name) }}</span>
                </div>
              </div>

              <div
                v-for="turn in snapshot.turns"
                :key="`vrow-${turn.id}`"
                class="swimlane-vrow"
              >
                <div class="swimlane-vseq">#{{ turn.seq }}</div>
                <div
                  v-for="role in sceneRoles"
                  :key="`vcell-${turn.id}-${role.id}`"
                  class="swimlane-vcell"
                  :class="{ 'is-dimmed': transcriptFilterRoleId !== null && transcriptFilterRoleId !== role.id }"
                >
                  <div
                    v-if="turn.roleId === role.id"
                    class="swimlane-card liquid-glass"
                  >
                    <button
                      type="button"
                      class="swimlane-card-main"
                      @click="jumpFromSwimlane(turn.id)"
                    >
                      <span class="swimlane-card-topic">{{ turn.topic }}</span>
                      <SpeechBlocks class="swimlane-card-text" preview="lane" :student="role.type === 'student'" :highlights="turn.highlights" :text="turn.text" />
                    </button>
                    <div v-if="turn.decision.evidenceIds.length" class="swimlane-ev-list">
                      <button
                        v-for="ev in evidenceItemsForTurn(turn.decision.evidenceIds)"
                        :key="ev.id"
                        type="button"
                        class="swimlane-ev-chip"
                        @click.stop="openEvidence(ev, $event)"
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
                    <span class="transcript-seq">第 {{ turn.seq }} 轮</span>
                    <button
                      type="button"
                      class="transcript-detail-btn"
                      data-turn-detail
                      :aria-expanded="selectedTurn === turn.id"
                      aria-label="查看调度依据"
                      @click="toggleDetails(turn.id)"
                    >
                      <AppIcon :icon="Lightbulb" />
                    </button>
                  </div>
                </div>

                <SpeechBlocks class="transcript-text" :student="roles.get(turn.roleId)?.type === 'student'" :highlights="turn.highlights" :text="turn.text" />

                <EvidenceLinks
                  v-if="turn.decision.evidenceIds.length"
                  :ids="turn.decision.evidenceIds"
                  :evidence="evidencePool"
                  :remote="mode === 'live'"
                  @open="openEvidence"
                />

                <Transition v-bind="expandMotion">
                  <div v-if="selectedTurn === turn.id" class="transcript-decision">
                    <p class="transcript-reason">{{ turn.decision.reason }}</p>
                  </div>
                </Transition>
              </div>
            </article>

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
