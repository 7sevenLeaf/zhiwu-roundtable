<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import ProgressDetails from '../../components/ProgressDetails.vue'
import type { Evidence, Turn } from '../../domain/interview'
import { getLiveEvidence } from '../../services/live'
import { closeDetail, online } from '../../services/platform'
import { advanceReplay, findReplayCase, replayFrame, resetReplay } from '../../services/replay'
import { useLiveInterview } from './useLiveInterview'

const props = defineProps<{
  mode: 'live' | 'replay'
  id: string
}>()

const route = useRoute()
const router = useRouter()
const replay = computed(() => props.mode === 'replay' ? findReplayCase(props.id) : undefined)
const live = useLiveInterview(computed(() => props.mode === 'live' ? props.id : undefined))
const { warning, loading, resuming } = live
const snapshot = computed(() => replay.value ? replayFrame(replay.value) : live.snapshot.value)
const completed = computed(() => snapshot.value?.status === 'completed')
const roles = computed(() => new Map(snapshot.value?.roles.map((role) => [role.id, role])))
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const selectedTurn = ref<string>()
const playing = ref(false)
const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()
let timer: number | undefined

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
  if (!replay.value || completed.value) return
  advanceReplay(replay.value)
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
  if (!replay.value) return
  pause()
  if (route.hash) await router.replace({ hash: '' })
  resetReplay(replay.value)
  play()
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
  const latest = snapshot.value?.turns.at(-1)
  if (latest) focusTurn(latest.id)
}

function showBasis(turnId: string) {
  selectedTurn.value = turnId
  focusTurn(turnId)
}

function pauseWhenHidden() {
  if (document.hidden) pause()
}

watch(
  () => [props.id, props.mode, route.hash, Boolean(snapshot.value)] as const,
  async ([, , hash]) => {
    if (!replay.value || hash) pause()
    const turnId = hash.startsWith('#turn-') ? hash.slice(6) : undefined
    selectedTurn.value = turnId && turnNumbers.value.has(turnId) ? turnId : undefined
    if (turnId && selectedTurn.value === turnId) {
      await nextTick()
      if (selectedTurn.value === turnId) focusTurn(turnId)
    }
  },
  { immediate: true, flush: 'post' },
)

onMounted(() => document.addEventListener('visibilitychange', pauseWhenHidden))
onUnmounted(() => {
  pause()
  document.removeEventListener('visibilitychange', pauseWhenHidden)
})
</script>

<template>
  <section aria-labelledby="interview-title">
    <RouterLink v-slot="{ href, navigate }" custom :to="{ name: 'setup' }">
      <a class="back-link" :href="href" @click="closeDetail() ? $event.preventDefault() : navigate($event)">
        <span aria-hidden="true">←</span> 返回配置
      </a>
    </RouterLink>

    <div class="page-heading">
      <p class="mode-label">{{ mode === 'replay' ? '演示回放' : '实时生成' }}</p>
      <h1 id="interview-title">圆桌访谈</h1>
    </div>

    <div v-if="mode === 'live' && (!online || warning)" class="panel notice" role="status">
      <p>{{ online ? warning : '网络已断开。联网后将查询原场次，已加载的发言可以继续查看。' }}</p>
      <button v-if="online" type="button" class="action action-secondary" @click="live.refresh">重新查询</button>
    </div>

    <template v-if="snapshot">
      <details class="panel configuration-panel">
        <summary>{{ replay?.title || '本场配置与角色' }}</summary>
        <p v-if="replay" class="case-meta">案例 {{ replay.source.caseId }} · 版本 {{ replay.source.caseVersion }}</p>
        <dl class="data-list">
          <div><dt>学生背景</dt><dd>{{ snapshot.config.major }} · 大学 {{ snapshot.config.grade }} 年级</dd></div>
          <div><dt>规划目标</dt><dd>{{ snapshot.config.goal }}</dd></div>
          <div><dt>每周可用</dt><dd>{{ snapshot.config.weeklyHours }} 小时</dd></div>
          <div><dt>话轮上限</dt><dd>{{ snapshot.config.maxTurns }} 轮</dd></div>
        </dl>
        <ul class="role-list">
          <li v-for="role in snapshot.roles" :key="role.id">
            <strong>{{ role.name }}</strong>
            <span>{{ role.expertise }} · {{ role.knowledgeBoundary }}</span>
          </li>
        </ul>
      </details>

      <section class="panel replay-progress" aria-labelledby="latest-progress">
        <div class="section-heading">
          <h2 id="latest-progress">最新进度</h2>
          <span aria-live="polite">{{ snapshot.turns.length }} / {{ snapshot.config.maxTurns }} 轮</span>
        </div>
        <progress
          class="progress-meter"
          :value="snapshot.turns.length"
          :max="snapshot.config.maxTurns"
          aria-label="回放话轮进度"
        />
        <p>
          {{ snapshot.progress.currentTopic || (replay ? '准备回放' : '等待发言') }} ·
          剩余 {{ snapshot.progress.remainingTurns }} 轮
        </p>
        <details>
          <summary>查看最新进度详情</summary>
          <ProgressDetails :progress="snapshot.progress" />
        </details>
      </section>

      <div class="playback-controls">
        <template v-if="completed">
          <RouterLink class="action action-primary" :to="{ name: 'result', params: { mode, id } }">
            查看访谈结果 <span aria-hidden="true">→</span>
          </RouterLink>
          <button v-if="replay" type="button" class="action action-secondary" @click="restart">从头重播</button>
        </template>
        <template v-else-if="replay">
          <button type="button" class="action action-primary" @click="playing ? pause() : play()">
            {{ playing ? '暂停播放' : snapshot.turns.length ? '继续播放' : '开始播放' }}
          </button>
          <button type="button" class="action action-secondary" @click="step">下一轮</button>
        </template>
        <div v-else-if="snapshot.failure" class="notice">
          <p role="alert">在{{ snapshot.failure.stage === 'finalize' ? '整理结果' : '生成话轮' }}时失败。{{ snapshot.failure.message }}</p>
          <button
            v-if="snapshot.failure.retryable"
            type="button" class="action action-secondary" :disabled="resuming || !online" @click="live.resume"
          >{{ resuming ? '正在恢复' : '继续本场访谈' }}</button>
          <RouterLink v-else class="action action-secondary" :to="{ name: 'setup', query: { repeat: snapshot.id } }">
            用同配置新建一场
          </RouterLink>
        </div>
        <p v-else class="live-status" role="status">{{ liveStatus }}</p>
        <button
          v-if="snapshot.turns.length"
          type="button"
          class="action action-text"
          @click="locateLatest"
        >定位最新发言</button>
      </div>

      <ol v-if="snapshot.turns.length" class="timeline" aria-label="访谈发言">
        <li
          v-for="turn in snapshot.turns"
          :id="`turn-${turn.id}`"
          :key="turn.id"
          class="panel turn"
          :class="{ 'turn-student': roles.get(turn.roleId)?.type === 'student' }"
        >
          <p class="case-meta">第 {{ turn.seq }} 轮 · {{ turn.topic }}</p>
          <h2 :id="`heading-${turn.id}`" tabindex="-1">{{ roles.get(turn.roleId)?.name }}</h2>
          <p class="turn-text">{{ turn.text }}</p>
          <button
            type="button"
            class="action action-text"
            data-turn-detail
            :aria-expanded="selectedTurn === turn.id"
            :aria-controls="`details-${turn.id}`"
            @click="toggleDetails(turn.id)"
          >{{ selectedTurn === turn.id ? '收起' : '查看' }}第 {{ turn.seq }} 轮详情</button>

          <div :id="`details-${turn.id}`" v-show="selectedTurn === turn.id" class="turn-details">
            <h3>本轮调度</h3>
            <p class="decision-action">{{ actions[turn.decision.action] }}</p>
            <p>{{ turn.decision.reason }}</p>
            <EvidenceLinks
              :ids="turn.decision.evidenceIds"
              :evidence="replay?.evidence || []"
              :remote="!replay"
              @open="openEvidence"
            />
            <h3>本轮结束时的进度</h3>
            <ProgressDetails :progress="turn.progressAfter" />
            <h3>角色状态变化</h3>
            <p v-if="!turn.stateChanges.length">本轮暂无状态变化记录。</p>
            <ul v-else class="compact-list">
              <li v-for="(change, index) in turn.stateChanges" :key="index">
                <p><strong>{{ roles.get(change.roleId)?.name }} · {{ change.field }}</strong></p>
                <p>从「{{ change.before }}」变为「{{ change.after }}」。</p>
                <button
                  v-if="change.basisTurnId !== turn.id"
                  type="button"
                  class="action action-text"
                  @click="showBasis(change.basisTurnId)"
                >查看第 {{ turnNumbers.get(change.basisTurnId) }} 轮依据</button>
                <p v-else>依据见本轮发言。</p>
                <EvidenceLinks
                  :ids="change.evidenceIds"
                  :evidence="replay?.evidence || []"
                  :remote="!replay"
                  @open="openEvidence"
                />
              </li>
            </ul>
          </div>
        </li>
      </ol>
      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <div v-else-if="mode === 'replay' || (online && !warning)" class="panel">
      <p role="status">
        {{ mode === 'replay' ? '找不到此离线案例。请返回配置页选择案例。' : loading ? '正在查询场次。' : '等待查询场次。' }}
      </p>
    </div>
    <RouterLink v-if="mode === 'live' && !snapshot && !online" class="action action-secondary" :to="{ name: 'setup' }">
      返回首页观看离线演示
    </RouterLink>
  </section>
</template>
