<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { AngleDown, AngleUp, ArrowRight, ArrowUp, Pause, Play, Refresh, SkipNext, Sliders } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import ProgressDetails from '../../components/ProgressDetails.vue'
import type { Evidence, RoleSnapshot, Turn } from '../../domain/interview'
import { headerState } from '../../services/headerState'
import { getLiveEvidence } from '../../services/live'
import { online } from '../../services/platform'
import {
  advanceLocalSimulation,
  appendLocalFollowUp,
  findProject,
  getLocalSimulation,
  getLocalSnapshot,
  resetLocalSimulation,
} from '../../services/projects'
import { advanceReplay, findReplayCase, replayFrame, resetReplay } from '../../services/replay'
import { useLiveInterview } from './useLiveInterview'

const props = defineProps<{
  mode: 'live' | 'replay' | 'local'
  id: string
}>()

const route = useRoute()
const router = useRouter()

const replay = computed(() => props.mode === 'replay' ? findReplayCase(props.id) : undefined)
const localSim = computed(() => props.mode === 'local' ? getLocalSimulation(props.id) : undefined)
const live = useLiveInterview(computed(() => props.mode === 'live' ? props.id : undefined))
const { warning, loading, resuming } = live

const snapshot = computed(() => {
  if (replay.value) return replayFrame(replay.value)
  if (localSim.value) return getLocalSnapshot(props.id)
  return live.snapshot.value
})
const evidencePool = computed(() => replay.value?.evidence ?? localSim.value?.evidence ?? [])
const completed = computed(() => snapshot.value?.status === 'completed')
const roles = computed(() => new Map(snapshot.value?.roles.map((role) => [role.id, role])))
const teacherOrder = computed(() => snapshot.value?.roles.filter((r) => r.type === 'teacher').map((r) => r.id) ?? [])
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const latestTurn = computed(() => snapshot.value?.turns.at(-1))

const selectedTurn = ref<string>()
const intentTurnId = ref<string>()
const nearTurnIds = ref(new Set<string>())
const showContext = ref(false)
const turnMenuOpen = ref(false)
const followUpInput = ref('')
const playing = ref(false)
const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()
let timer: number | undefined
let turnObserver: IntersectionObserver | undefined

const actions: Record<Turn['decision']['action'], string> = {
  open: '开启访谈',
  ask: '学生追问',
  supplement: '教师补充',
  switch_topic: '切换议题',
}

const liveStatus = computed(() => {
  if (snapshot.value?.status === 'queued') return '正在排队'
  if (snapshot.value?.stage === 'finalize') return '正在整理结果'
  if (snapshot.value?.status === 'completed') return '访谈已完成'
  return '正在生成发言'
})

const modeText = computed(() => {
  if (props.mode === 'replay') return '演示回放'
  if (props.mode === 'local') return '本地模拟'
  return '实时生成'
})

const projectTitle = computed(() => {
  return findProject(props.mode, props.id)?.title ?? replay.value?.title ?? localSim.value?.title ?? '圆桌对话'
})

function syncHeader() {
  headerState.title = projectTitle.value
  headerState.modeLabel = modeText.value
  const snap = snapshot.value
  if (snap && snap.config.maxTurns > 0) {
    headerState.showProgress = true
    headerState.progressPercent = Math.min(100, Math.round((snap.turns.length / snap.config.maxTurns) * 100))
    headerState.progressText = `${snap.turns.length} / ${snap.config.maxTurns} 轮`
  } else {
    headerState.showProgress = false
    headerState.progressText = ''
  }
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

function play() {
  if (playing.value || completed.value) return
  selectedTurn.value = undefined
  advance()
  if (completed.value) return
  playing.value = true
  timer = window.setInterval(advance, 1800)
}

function step() {
  pause()
  selectedTurn.value = undefined
  advance()
}

async function restart() {
  pause()
  if (route.hash) await router.replace({ hash: '' })
  if (replay.value) resetReplay(replay.value, true)
  else if (localSim.value) resetLocalSimulation(props.id)
}

function sendFollowUp() {
  if (props.mode !== 'local' || !followUpInput.value.trim()) return
  pause()
  appendLocalFollowUp(props.id, followUpInput.value)
  followUpInput.value = ''
  void nextTick().then(locateLatest)
}

function toggleDetails(turnId: string) {
  pause()
  selectedTurn.value = selectedTurn.value === turnId ? undefined : turnId
}

function focusTurn(turnId: string) {
  const heading = document.getElementById(`heading-${turnId}`)
  heading?.focus({ preventScroll: true })
  heading?.scrollIntoView({ block: 'start' })
}

function locateLatest() {
  if (latestTurn.value) focusTurn(latestTurn.value.id)
}

function showBasis(turnId: string) {
  selectedTurn.value = turnId
  focusTurn(turnId)
}

function pauseWhenHidden() {
  if (document.hidden) pause()
}

function observeTurns() {
  turnObserver?.disconnect()
  if (typeof IntersectionObserver === 'undefined') return
  turnObserver = new IntersectionObserver(
    (entries) => {
      const next = new Set(nearTurnIds.value)
      for (const entry of entries) {
        const id = entry.target.getAttribute('data-turn-id')
        if (!id) continue
        if (entry.isIntersecting) next.add(id)
        else next.delete(id)
      }
      nearTurnIds.value = next
    },
    { rootMargin: '-20% 0px -20% 0px', threshold: 0.05 },
  )
  document.querySelectorAll('[data-turn-id]').forEach((el) => turnObserver?.observe(el))
}

watch([snapshot, projectTitle, modeText], syncHeader, { immediate: true })

watch(
  () => [props.id, props.mode, route.hash, Boolean(snapshot.value)] as const,
  async ([, , hash]) => {
    if (hash) pause()
    const turnId = hash.startsWith('#turn-') ? hash.slice(6) : undefined
    selectedTurn.value = turnId && turnNumbers.value.has(turnId) ? turnId : undefined
    if (turnId && selectedTurn.value === turnId) {
      await nextTick()
      if (selectedTurn.value === turnId) focusTurn(turnId)
    }
  },
  { immediate: true, flush: 'post' },
)

watch(() => snapshot.value?.turns.length, async () => {
  await nextTick()
  observeTurns()
})

onMounted(() => {
  document.addEventListener('visibilitychange', pauseWhenHidden)
  observeTurns()
})

onUnmounted(() => {
  pause()
  turnObserver?.disconnect()
  document.removeEventListener('visibilitychange', pauseWhenHidden)
  headerState.showProgress = false
  headerState.progressText = ''
})
</script>

<template>
  <section class="chat-workspace" aria-labelledby="chat-heading">
    <h1 id="chat-heading" class="sr-only">{{ projectTitle }}</h1>

    <div v-if="mode === 'live' && (!online || warning)" class="chat-inner">
      <div class="notice-text" role="status">
        <p class="body-text">{{ online ? warning : '网络已断开，联网后继续查询原场次。' }}</p>
        <div v-if="online">
          <button type="button" class="btn btn-secondary" @click="live.refresh">
            <AppIcon :icon="Refresh" />
            <span>重新查询</span>
          </button>
        </div>
      </div>
    </div>

    <template v-if="snapshot">
      <!-- 顶部精简角色头像栏与进度/背景抽屉 -->
      <div class="chat-inner">
        <div class="participants-bar">
          <div class="participant-avatars" aria-label="参会角色">
            <span
              v-for="role in snapshot.roles"
              :key="role.id"
              class="participant-chip"
              :class="{ 'is-speaking': latestTurn?.roleId === role.id }"
            >
              <span class="avatar-circle avatar-sm" :class="avatarTone(role)" aria-hidden="true">{{ avatarChar(role) }}</span>
              <span class="participant-name">{{ role.name }}</span>
            </span>
          </div>

          <button
            type="button"
            class="btn-inline"
            :aria-expanded="showContext"
            @click="showContext = !showContext"
          >
            <AppIcon :icon="Sliders" />
            <span>背景与进度</span>
          </button>
        </div>

        <div v-if="showContext" class="context-drawer">
          <p class="meta-text">
            {{ snapshot.config.major }} · 大{{ snapshot.config.grade }} · 每周 {{ snapshot.config.weeklyHours }} 小时
          </p>
          <ProgressDetails :progress="snapshot.progress" />
        </div>

        <div v-if="mode === 'live' && snapshot.failure" class="notice-text">
          <p class="field-error" role="alert">
            {{ snapshot.failure.stage === 'finalize' ? '整理结果失败' : '生成话轮失败' }}：{{ snapshot.failure.message }}
          </p>
          <div>
            <button
              v-if="snapshot.failure.retryable"
              type="button"
              class="btn btn-secondary"
              :disabled="resuming || !online"
              @click="live.resume"
            >{{ resuming ? '正在恢复' : '继续本场访谈' }}</button>
            <RouterLink v-else class="btn btn-secondary" :to="{ name: 'setup', query: { repeat: snapshot.id } }">
              用同配置新建
            </RouterLink>
          </div>
        </div>

        <!-- Agent 对话流：头像 + 昵称 + 消息体 + 按意图显示调度操作 -->
        <ol v-if="snapshot.turns.length" class="chat-stream" aria-label="圆桌对话">
          <li
            v-for="turn in snapshot.turns"
            :id="`turn-${turn.id}`"
            :key="turn.id"
            :data-turn-id="turn.id"
            :data-intent-active="intentTurnId === turn.id || nearTurnIds.has(turn.id) || selectedTurn === turn.id"
            class="chat-message intent-zone"
            :class="{ 'is-user-msg': roles.get(turn.roleId)?.type === 'student' }"
            @click="intentTurnId = turn.id"
          >
            <div class="msg-header">
              <div class="msg-author">
                <span class="avatar-circle" :class="avatarTone(roles.get(turn.roleId))" aria-hidden="true">
                  {{ avatarChar(roles.get(turn.roleId)) }}
                </span>
                <div class="msg-author-text">
                  <h2 :id="`heading-${turn.id}`" class="msg-nickname" tabindex="-1">
                    {{ roles.get(turn.roleId)?.name }}
                  </h2>
                  <span class="meta-text">{{ turn.topic }}</span>
                </div>
              </div>
            </div>

            <div class="msg-content" :class="{ 'msg-bubble': roles.get(turn.roleId)?.type === 'student' }">
              <p class="body-text">{{ turn.text }}</p>
            </div>

            <div class="msg-actions">
              <span class="meta-text">{{ actions[turn.decision.action] }}</span>
              <button
                type="button"
                class="btn-inline intent-reveal"
                data-turn-detail
                :data-always-visible="selectedTurn === turn.id"
                :aria-expanded="selectedTurn === turn.id"
                :aria-controls="`details-${turn.id}`"
                @click.stop="toggleDetails(turn.id)"
              >
                <span>{{ selectedTurn === turn.id ? '收起调度' : '调度理由' }}</span>
                <AppIcon :icon="selectedTurn === turn.id ? AngleUp : AngleDown" />
              </button>
            </div>

            <div :id="`details-${turn.id}`" v-show="selectedTurn === turn.id" class="msg-details">
              <div class="detail-block">
                <span class="field-label">调度理由</span>
                <p class="body-text">{{ turn.decision.reason }}</p>
                <EvidenceLinks
                  :ids="turn.decision.evidenceIds"
                  :evidence="evidencePool"
                  :remote="mode === 'live'"
                  @open="openEvidence"
                />
              </div>

              <div v-if="turn.stateChanges.length" class="detail-block">
                <span class="field-label">状态变化</span>
                <div v-for="(change, index) in turn.stateChanges" :key="index" class="detail-block">
                  <span class="meta-text">{{ roles.get(change.roleId)?.name }} · {{ change.field }}</span>
                  <div class="diff-row">
                    <span class="diff-old">{{ change.before }}</span>
                    <span aria-hidden="true">→</span>
                    <span class="diff-new">{{ change.after }}</span>
                  </div>
                  <div v-if="change.basisTurnId !== turn.id">
                    <button type="button" class="btn-inline btn-inline-accent" @click.stop="showBasis(change.basisTurnId)">
                      <span>第 {{ turnNumbers.get(change.basisTurnId) }} 轮依据</span>
                      <AppIcon :icon="ArrowRight" />
                    </button>
                  </div>
                  <EvidenceLinks
                    :ids="change.evidenceIds"
                    :evidence="evidencePool"
                    :remote="mode === 'live'"
                    @open="openEvidence"
                  />
                </div>
              </div>
            </div>
          </li>
        </ol>

        <p v-else class="meta-text" style="padding: 24px 0">等待首轮发言…</p>
      </div>

      <!-- 底部 Agent 风格对话交互栏 -->
      <div class="chat-dock">
        <div class="chat-dock-inner">
          <form v-if="mode === 'local'" class="composer-box" @submit.prevent="sendFollowUp">
            <label class="sr-only" for="followup-input">追问圆桌</label>
            <input
              id="followup-input"
              v-model="followUpInput"
              type="text"
              class="dock-input"
              placeholder="输入追问继续讨论，或使用下方按钮推进圆桌…"
            />
            <div class="composer-toolbar">
              <div class="dock-btn-group">
                <template v-if="!completed">
                  <button type="button" class="toolbar-chip" @click="playing ? pause() : play()">
                    <AppIcon :icon="playing ? Pause : Play" />
                    <span>{{ playing ? '暂停' : '自动播放' }}</span>
                  </button>
                  <button type="button" class="toolbar-chip" @click="step">
                    <AppIcon :icon="SkipNext" />
                    <span>下一轮</span>
                  </button>
                </template>
                <RouterLink v-else class="toolbar-chip toolbar-chip-accent" :to="{ name: 'result', params: { mode, id } }">
                  <span>查看访谈结果</span>
                  <AppIcon :icon="ArrowRight" />
                </RouterLink>
                <button type="button" class="toolbar-chip" aria-label="重新开始" @click="restart">
                  <AppIcon :icon="Refresh" />
                </button>
              </div>
              <button type="submit" class="send-btn" :disabled="!followUpInput.trim()" aria-label="发送追问">
                <AppIcon :icon="ArrowUp" />
              </button>
            </div>
          </form>

          <div v-else-if="mode === 'replay'" class="dock-controls-row">
            <template v-if="completed">
              <RouterLink class="btn btn-primary" style="flex: 1" :to="{ name: 'result', params: { mode, id } }">
                <span>查看访谈结果</span>
                <AppIcon :icon="ArrowRight" />
              </RouterLink>
              <button type="button" class="btn btn-secondary" aria-label="重新播放" @click="restart">
                <AppIcon :icon="Refresh" />
              </button>
            </template>
            <template v-else>
              <button type="button" class="btn btn-primary" style="flex: 1" @click="playing ? pause() : play()">
                <AppIcon :icon="playing ? Pause : Play" />
                <span>{{ playing ? '暂停' : '继续播放' }}</span>
              </button>
              <button type="button" class="btn btn-secondary" @click="step">
                <AppIcon :icon="SkipNext" />
                <span>下一轮</span>
              </button>
            </template>
          </div>

          <div v-else class="dock-controls-row">
            <RouterLink v-if="completed" class="btn btn-primary" style="flex: 1" :to="{ name: 'result', params: { mode, id } }">
              <span>查看访谈结果</span>
              <AppIcon :icon="ArrowRight" />
            </RouterLink>
            <span v-else class="accent-value" role="status">{{ liveStatus }}</span>
          </div>
        </div>
      </div>

      <nav
        v-if="snapshot.turns.length"
        class="turn-rail"
        :class="{ 'is-open': turnMenuOpen }"
        aria-label="话轮导航"
      >
        <button
          type="button"
          class="turn-rail-handle"
          :aria-expanded="turnMenuOpen"
          aria-label="查看话轮列表"
          @click="turnMenuOpen = !turnMenuOpen"
        >
          <span class="turn-rail-count">{{ snapshot.turns.length }}</span>
          <span class="turn-rail-handle-text">话轮</span>
        </button>
        <ol class="turn-rail-list">
          <li v-for="turn in snapshot.turns" :key="turn.id">
            <RouterLink
              class="turn-rail-item"
              :class="{ 'is-current': selectedTurn === turn.id }"
              :to="{ hash: `#turn-${turn.id}` }"
              @click="turnMenuOpen = false"
            >
              <span class="turn-rail-meta">第 {{ turn.seq }} 轮 · {{ roles.get(turn.roleId)?.name }}</span>
              <span class="turn-rail-excerpt">{{ turn.text.slice(0, 32) }}{{ turn.text.length > 32 ? '…' : '' }}</span>
            </RouterLink>
          </li>
        </ol>
      </nav>

      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <div v-else class="chat-inner">
      <p v-if="mode === 'replay' || mode === 'local' || (online && !warning)" class="meta-text" role="status">
        {{ mode === 'live' ? (loading ? '正在查询场次…' : '等待查询场次…') : '找不到此圆桌项目，请在左侧新建或选择项目。' }}
      </p>
      <RouterLink v-if="mode === 'live' && !online" class="btn btn-secondary" :to="{ name: 'setup' }">
        返回新建页
      </RouterLink>
    </div>
  </section>
</template>
