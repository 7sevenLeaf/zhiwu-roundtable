<script setup lang="ts">
import { computed } from 'vue'
import { AlertTriangle, CheckCircle, Cpu, ShieldCheck, Sparkles, UserCheck } from 'reicon-vue'
import type { InterviewConfig, Progress, RoleSnapshot, SessionSnapshot, Turn } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import type { OrchestratorTrace } from '../services/live'
import { getActionBadge, getRoleTheme, parseSpeakerGateReason } from '../services/roleTheme'
import { isDarkTheme } from '../services/theme'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  progress: Progress
  config?: InterviewConfig
  snapshot?: SessionSnapshot
  roles?: RoleSnapshot[]
  mode?: 'live' | 'replay' | 'local'
  orchestratorTrace?: OrchestratorTrace | null
  configuredTopology?: string
  activeTurn?: Turn
  selectedFilterRoleId?: string | null
  targetMentionRoleId?: string | null
}>()

const emit = defineEmits<{
  filterRole: [roleId: string | null]
  mentionRole: [role: RoleSnapshot]
  selectTurn: [turnId: string]
}>()

const resolvedRoles = computed<RoleSnapshot[]>(() => props.roles ?? props.snapshot?.roles ?? [])
const teacherRoles = computed(() => resolvedRoles.value.filter((r) => r.type === 'teacher'))
const roleMap = computed(() => new Map(resolvedRoles.value.map((r) => [r.id, r])))
const allTurns = computed(() => props.snapshot?.turns ?? [])

const modeLabel = computed(() => {
  if (props.mode === 'live') return '实时服务推演'
  if (props.mode === 'replay') return '精选案例演示'
  return '本地画像推演'
})

const modeToneClass = computed(() => {
  if (props.mode === 'live') return 'is-live'
  if (props.mode === 'replay') return 'is-replay'
  return 'is-local'
})

const isRoundMode = computed(() => props.progress.completedRounds !== undefined)
const maxRounds = computed(() => props.config?.maxTurns ?? ((props.progress.completedRounds ?? 0) + props.progress.remainingTurns))

const progressPercent = computed(() => {
  if (!maxRounds.value) return 0
  if (isRoundMode.value) {
    return Math.min(100, Math.round(((props.progress.completedRounds ?? 0) / maxRounds.value) * 100))
  }
  return Math.min(100, Math.round((allTurns.value.length / maxRounds.value) * 100))
})

const roundSummary = computed(() => {
  const completed = props.progress.completedRounds ?? 0
  if (props.progress.remainingTurns === 0 && maxRounds.value > 0) {
    return `已完成全部 ${completed} / ${maxRounds.value} 轮`
  }
  if (isRoundMode.value) {
    const current = Math.min(Math.max(1, maxRounds.value), Math.max(1, props.progress.currentRound || completed + 1))
    return `第 ${current} / ${maxRounds.value} 轮 · 剩 ${props.progress.remainingTurns} 轮`
  }
  return `剩余 ${props.progress.remainingTurns} 话轮`
})

const gradeText = computed(() => {
  const g = props.config?.grade
  if (!g) return ''
  return ['大一', '大二', '大三', '大四', '研一'][Math.max(0, Math.min(4, g - 1))] ?? `大${g}`
})

// Focus turn for Speaker Gate telemetry (prefer explicit activeTurn, else latest teacher turn, else latest turn)
const gateFocusTurn = computed<Turn | undefined>(() => {
  if (props.activeTurn) return props.activeTurn
  for (let i = allTurns.value.length - 1; i >= 0; i--) {
    const t = allTurns.value[i]
    if (roleMap.value.get(t.roleId)?.type === 'teacher') return t
  }
  return allTurns.value.at(-1)
})

const gateParsed = computed(() =>
  gateFocusTurn.value ? parseSpeakerGateReason(gateFocusTurn.value.decision.reason) : null,
)

const gateSpeaker = computed(() =>
  gateFocusTurn.value ? roleMap.value.get(gateFocusTurn.value.roleId) : undefined,
)

const gateSpeakerTheme = computed(() =>
  gateSpeaker.value ? getRoleTheme(gateSpeaker.value.id, gateSpeaker.value.name, gateSpeaker.value.expertise) : null,
)

const gateActionMeta = computed(() =>
  gateFocusTurn.value
    ? getActionBadge(gateFocusTurn.value.decision.action, Boolean(gateFocusTurn.value.isSupplement))
    : null,
)

// Aggregated profile signals across all turns
const activeProfileSignals = computed(() => {
  const seen = new Set<string>()
  for (const t of allTurns.value) {
    const parsed = parseSpeakerGateReason(t.decision.reason)
    for (const sig of parsed.profileSignals) seen.add(sig)
  }
  return [...seen].slice(0, 8)
})

const anyEmotionEscalated = computed(() =>
  Boolean(props.orchestratorTrace?.emotionEscalated)
  || allTurns.value.some((t) => parseSpeakerGateReason(t.decision.reason).emotionEscalated),
)

// Parallel batch metrics (agreement & distinctness) from Live orchestrator
const batchQualityMetrics = computed(() => {
  const batches = props.orchestratorTrace?.parallelBatches ?? []
  const agreements = batches
    .map((b) => b.agreement)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  const distincts = batches
    .map((b) => b.distinctness)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  if (!agreements.length && !distincts.length) return null
  const avg = (list: number[]) => Math.round((list.reduce((a, b) => a + b, 0) / list.length) * 100)
  return {
    agreementPct: agreements.length ? Math.max(0, Math.min(100, avg(agreements))) : null,
    distinctnessPct: distincts.length ? Math.max(0, Math.min(100, avg(distincts))) : null,
    batchCount: batches.length,
  }
})

// Teacher speaking distribution & coverage
const teacherStats = computed(() => {
  const turns = allTurns.value
  const totalTeacherTurns = Math.max(
    1,
    turns.filter((t) => roleMap.value.get(t.roleId)?.type === 'teacher').length,
  )
  return teacherRoles.value.map((role) => {
    const roleTurns = turns.filter((t) => t.roleId === role.id)
    const theme = getRoleTheme(role.id, role.name, role.expertise)
    const topics = Array.from(new Set(roleTurns.map((t) => t.topic).filter(Boolean)))
    return {
      role,
      theme,
      shortName: role.name.split('·')[0]?.trim() || role.name,
      count: roleTurns.length,
      sharePct: roleTurns.length ? Math.max(12, Math.round((roleTurns.length / totalTeacherTurns) * 100)) : 0,
      latestTopic: topics.at(-1) || theme.stanceTag,
      evidenceCount: roleTurns.reduce((sum, t) => sum + t.decision.evidenceIds.length, 0),
    }
  })
})

// Per-round dispatch timeline derived from turns (for Replay / Local / Live-in-progress)
const roundDispatchTimeline = computed(() => {
  const groups = new Map<number, {
    round: number
    hasSupplement: boolean
    emotionEscalated: boolean
    speakers: Array<{ turnId: string; roleId: string; name: string; accent: string; topic: string }>
    skipped: Array<{ name: string; reason: string }>
  }>()

  for (const turn of allTurns.value) {
    const r = turn.round ?? turn.seq
    const role = roleMap.value.get(turn.roleId)
    if (!groups.has(r)) {
      groups.set(r, { round: r, hasSupplement: false, emotionEscalated: false, speakers: [], skipped: [] })
    }
    const entry = groups.get(r)!
    if (turn.isSupplement) entry.hasSupplement = true
    const parsed = parseSpeakerGateReason(turn.decision.reason)
    if (parsed.emotionEscalated) entry.emotionEscalated = true
    if (role?.type === 'teacher') {
      const theme = getRoleTheme(role.id, role.name, role.expertise)
      entry.speakers.push({
        turnId: turn.id,
        roleId: role.id,
        name: role.name.split('·')[0]?.trim() || role.name,
        accent: theme.accent,
        topic: turn.topic,
      })
      for (const sk of parsed.skippedRoles) {
        if (!entry.skipped.some((item) => item.name === sk.name)) {
          entry.skipped.push(sk)
        }
      }
    }
  }
  return [...groups.values()].sort((a, b) => a.round - b.round)
})

// Aggregated persona stateChanges across all turns
const stateChangeHistory = computed(() => {
  const items: Array<{
    turnId: string
    round: number
    roleName: string
    field: string
    after: string
    confidencePct: number | null
  }> = []
  for (const turn of allTurns.value) {
    for (const sc of turn.stateChanges ?? []) {
      const role = roleMap.value.get(sc.roleId)
      items.push({
        turnId: turn.id,
        round: turn.round ?? turn.seq,
        roleName: role?.name.split('·')[0]?.trim() || '学生',
        field: sc.field,
        after: typeof sc.after === 'string' ? sc.after : JSON.stringify(sc.after),
        confidencePct: typeof sc.confidence === 'number' ? Math.round(sc.confidence * 100) : null,
      })
    }
  }
  return items
})

const topologyLabelMap: Record<string, string> = {
  supervisor: '主持调度（Supervisor）',
  selector: '防连麦点名（Selector）',
  parallel_fanout: '并行共识（Parallel Fanout）',
  swarm: '自由交接（Swarm）',
  legacy: '顺序圆桌调度',
}

const activeTopologyLabel = computed(() => {
  const raw = props.orchestratorTrace?.topology || props.configuredTopology
  return raw ? formatTopology(raw) : ''
})

function formatTopology(raw: string) {
  return topologyLabelMap[raw] ?? raw
}
</script>

<template>
  <section class="pd-console" aria-label="基于画像的圆桌控场与调度透视">
    <!-- 1. Mode & Round Progress Header -->
    <div class="pd-card pd-overview-card">
      <div class="pd-overview-top">
        <span class="pd-mode-badge" :class="modeToneClass">
          <AppIcon :icon="Cpu" />
          <span>{{ modeLabel }}</span>
        </span>
        <span v-if="activeTopologyLabel" class="pd-soft-chip">{{ activeTopologyLabel }}</span>
        <span class="pd-round-pill">{{ roundSummary }}</span>
      </div>

      <div class="pd-progress-bar-wrap" role="progressbar" :aria-valuenow="progressPercent" aria-valuemin="0" aria-valuemax="100">
        <div class="pd-progress-bar-fill" :style="{ width: `${progressPercent}%` }" />
      </div>

      <div class="pd-kpi-row">
        <div class="pd-kpi-item">
          <span class="pd-kpi-label">当前焦点</span>
          <strong class="pd-kpi-val">{{ progress.currentTopic || '等待开场' }}</strong>
        </div>
        <div class="pd-kpi-item">
          <span class="pd-kpi-label">已覆盖议题</span>
          <strong class="pd-kpi-val">{{ progress.coveredTopics.length }} 项</strong>
        </div>
        <div class="pd-kpi-item">
          <span class="pd-kpi-label">发言总条数</span>
          <strong class="pd-kpi-val">{{ allTurns.length }} 条</strong>
        </div>
      </div>
    </div>

    <!-- 2. Student Profile Driving Signals -->
    <div v-if="config" class="pd-card">
      <div class="pd-card-head">
        <span class="pd-card-title">
          <AppIcon :icon="UserCheck" />
          <span>学生画像驱动依据</span>
        </span>
        <span class="pd-card-sub">{{ config.major }} · {{ gradeText }} · {{ config.weeklyHours }}h/周</span>
      </div>

      <p class="pd-goal-quote">{{ config.goal }}</p>

      <div v-if="activeProfileSignals.length" class="pd-signal-block">
        <span class="pd-mini-kicker">本场已命中画像特征</span>
        <div class="pd-chip-wrap">
          <span v-for="sig in activeProfileSignals" :key="sig" class="pd-signal-chip">
            <AppIcon :icon="Sparkles" />
            <span>{{ sig }}</span>
          </span>
        </div>
      </div>

      <div v-if="config.courses?.length" class="pd-signal-block">
        <span class="pd-mini-kicker">已修核心课</span>
        <div class="pd-chip-wrap">
          <span v-for="course in config.courses" :key="course" class="pd-soft-chip">{{ course }}</span>
        </div>
      </div>

      <ul v-if="config.constraints?.length" class="pd-constraint-list">
        <li v-for="c in config.constraints" :key="c">{{ c }}</li>
      </ul>
    </div>

    <!-- 3. Real-Time Speaker Gate Decision Transparency -->
    <div v-if="gateFocusTurn && gateParsed" class="pd-card pd-gate-card">
      <div class="pd-card-head">
        <span class="pd-card-title">
          <AppIcon :icon="ShieldCheck" />
          <span>实时举手门控（Speaker Gate）</span>
        </span>
        <span class="pd-card-sub">第 {{ gateFocusTurn.round ?? gateFocusTurn.seq }} 轮</span>
      </div>

      <div v-if="gateParsed.emotionEscalated || anyEmotionEscalated" class="pd-emotion-banner" role="status">
        <AppIcon :icon="AlertTriangle" />
        <div>
          <strong>情绪护航机制已触发</strong>
          <p>检测到明显压力或焦虑信号，系统自动提高身心护航导师发言优先级，先稳节奏再谈方案。</p>
        </div>
      </div>

      <div
        class="pd-gate-approved"
        :style="gateSpeakerTheme ? {
          '--role-accent': gateSpeakerTheme.accent,
          '--role-soft': isDarkTheme ? gateSpeakerTheme.darkSoftBg : gateSpeakerTheme.softBg,
        } : undefined"
      >
        <div class="pd-gate-row-head">
          <span class="pd-gate-status is-pass">
            <AppIcon :icon="CheckCircle" />
            <span>举手通过</span>
          </span>
          <strong class="pd-gate-speaker-name">
            {{ gateSpeaker?.name.split('·')[0]?.trim() || '参与者' }}
          </strong>
          <span v-if="gateSpeakerTheme" class="pd-stance-pill">{{ gateSpeakerTheme.stanceTag }}</span>
          <span
            v-if="gateActionMeta"
            class="pd-action-pill"
            :style="{
              color: gateActionMeta.accent,
              background: isDarkTheme ? gateActionMeta.darkSoftBg : gateActionMeta.softBg,
            }"
          >
            {{ gateActionMeta.label }}
          </span>
        </div>
        <p v-if="gateFocusTurn.thinkingSummary" class="pd-gate-reason">
          <strong>思考摘要：</strong>{{ gateFocusTurn.thinkingSummary }}
        </p>
        <p class="pd-gate-reason">{{ gateParsed.approvedReason }}</p>
        <p v-if="snapshot?.convergenceNote" class="pd-gate-reason">
          <strong>收敛状态：</strong>{{ snapshot.convergenceNote }}
        </p>
      </div>

      <div v-if="gateParsed.skippedRoles.length" class="pd-gate-skipped">
        <span class="pd-mini-kicker">本轮旁听 / 暂不发言（避免无效抢话）</span>
        <ul class="pd-skip-list">
          <li v-for="skip in gateParsed.skippedRoles" :key="skip.name" class="pd-skip-item">
            <span class="pd-skip-name">{{ skip.name }}</span>
            <span class="pd-skip-reason">{{ skip.reason }}</span>
          </li>
        </ul>
      </div>

      <!-- Live Backend Orchestrator Trace & Metrics -->
      <div v-if="orchestratorTrace" class="pd-orch-block">
        <div class="pd-orch-head">
          <span class="pd-mini-kicker">多智能体编排回放</span>
          <span class="pd-soft-chip">{{ formatTopology(orchestratorTrace.topology) }}</span>
          <span class="pd-soft-chip">{{ orchestratorTrace.steps }} 步</span>
          <span v-if="orchestratorTrace.converged" class="pd-pass-chip">已收敛</span>
        </div>

        <div v-if="batchQualityMetrics" class="pd-metric-bars">
          <div v-if="batchQualityMetrics.distinctnessPct !== null" class="pd-metric-row">
            <div class="pd-metric-label-row">
              <span>观点区分度</span>
              <strong>{{ batchQualityMetrics.distinctnessPct }}%</strong>
            </div>
            <div class="pd-metric-track">
              <div class="pd-metric-fill is-distinct" :style="{ width: `${batchQualityMetrics.distinctnessPct}%` }" />
            </div>
          </div>
          <div v-if="batchQualityMetrics.agreementPct !== null" class="pd-metric-row">
            <div class="pd-metric-label-row">
              <span>跨角色共识度</span>
              <strong>{{ batchQualityMetrics.agreementPct }}%</strong>
            </div>
            <div class="pd-metric-track">
              <div class="pd-metric-fill is-agree" :style="{ width: `${batchQualityMetrics.agreementPct}%` }" />
            </div>
          </div>
        </div>

        <div v-if="orchestratorTrace.speakerGateLog?.length" class="pd-wave-list">
          <div
            v-for="wave in orchestratorTrace.speakerGateLog"
            :key="`w-${wave.wave}-${wave.passIndex}`"
            class="pd-wave-item"
          >
            <div class="pd-wave-top">
              <strong>第 {{ wave.round }} 轮 · 波次 #{{ wave.wave }}</strong>
              <span v-if="wave.isSupplement" class="pd-wave-tag is-supp">插话重评</span>
              <span v-if="wave.emotionEscalated" class="pd-wave-tag is-warn">情绪护航</span>
            </div>
            <div class="pd-wave-decisions">
              <span
                v-for="dec in wave.decisions"
                :key="`${wave.wave}-${dec.roleId}`"
                class="pd-dec-chip"
                :class="dec.shouldSpeak ? 'is-speak' : 'is-wait'"
                :title="dec.reason"
              >
                {{ dec.name || dec.roleId }} · {{ dec.shouldSpeak ? '发言' : '旁听' }}
              </span>
            </div>
          </div>
        </div>
      </div>

      <!-- Round-by-round dispatch summary (for Replay / Local / in-progress Live) -->
      <div v-else-if="roundDispatchTimeline.length" class="pd-wave-list">
        <span class="pd-mini-kicker">分轮次画像调度轨迹</span>
        <div v-for="row in roundDispatchTimeline" :key="`rd-${row.round}`" class="pd-wave-item">
          <div class="pd-wave-top">
            <strong>第 {{ row.round }} 轮</strong>
            <span v-if="row.hasSupplement" class="pd-wave-tag is-supp">含轮中插话</span>
            <span v-if="row.emotionEscalated" class="pd-wave-tag is-warn">情绪护航</span>
          </div>
          <div class="pd-wave-decisions">
            <button
              v-for="sp in row.speakers"
              :key="sp.turnId"
              type="button"
              class="pd-dec-chip is-speak is-clickable"
              :style="{ borderColor: sp.accent, color: sp.accent }"
              @click="emit('selectTurn', sp.turnId)"
            >
              {{ sp.name }} · {{ sp.topic }}
            </button>
            <span
              v-for="sk in row.skipped"
              :key="sk.name"
              class="pd-dec-chip is-wait"
              :title="sk.reason"
            >
              {{ sk.name }} · 旁听
            </span>
          </div>
        </div>
      </div>
    </div>

    <!-- 4. Interactive Teacher Speaking Share & Quick Control -->
    <div v-if="teacherStats.length" class="pd-card">
      <div class="pd-card-head">
        <span class="pd-card-title">在席导师发言权与视角分布</span>
        <button
          v-if="selectedFilterRoleId"
          type="button"
          class="pd-reset-filter-btn"
          @click="emit('filterRole', null)"
        >
          显示全部
        </button>
      </div>

      <div class="pd-teacher-list">
        <div
          v-for="item in teacherStats"
          :key="item.role.id"
          class="pd-teacher-row"
          :class="{ 'is-filtered': selectedFilterRoleId === item.role.id }"
          :style="{ '--role-accent': item.theme.accent }"
        >
          <div class="pd-teacher-top">
            <div class="pd-teacher-id">
              <img
                v-if="avatarImage(item.role)"
                :src="avatarImage(item.role)"
                :alt="item.role.name"
                class="avatar-img avatar-xs pd-teacher-avatar"
              />
              <span v-else class="avatar-circle avatar-xs pd-teacher-fallback">{{ item.shortName.slice(0, 1) }}</span>
              <div class="pd-teacher-meta">
                <strong>{{ item.shortName }}</strong>
                <span>{{ item.theme.stanceTag }} · {{ item.count }} 次发言<template v-if="item.evidenceCount"> · {{ item.evidenceCount }} 依据</template></span>
              </div>
            </div>
            <div class="pd-teacher-btns">
              <button
                type="button"
                class="pd-mini-btn"
                :class="{ 'is-active': selectedFilterRoleId === item.role.id }"
                @click="emit('filterRole', selectedFilterRoleId === item.role.id ? null : item.role.id)"
              >
                {{ selectedFilterRoleId === item.role.id ? '已筛选' : '只看 TA' }}
              </button>
              <button
                v-if="mode !== 'replay'"
                type="button"
                class="pd-mini-btn is-mention"
                :class="{ 'is-active': targetMentionRoleId === item.role.id }"
                @click="emit('mentionRole', item.role)"
              >
                @点名
              </button>
            </div>
          </div>
          <div class="pd-share-track">
            <div class="pd-share-fill" :style="{ width: `${item.sharePct}%` }" />
          </div>
        </div>
      </div>
    </div>

    <!-- 5. Persona State Evolution & Open Questions -->
    <div v-if="stateChangeHistory.length || progress.openQuestions.length" class="pd-card">
      <div v-if="stateChangeHistory.length" class="pd-sub-section">
        <span class="pd-mini-kicker">画像认知动态更新（{{ stateChangeHistory.length }}）</span>
        <ul class="pd-evolution-list">
          <li v-for="(ev, idx) in stateChangeHistory" :key="`${ev.turnId}-${idx}`" class="pd-evolution-item">
            <div class="pd-evolution-top">
              <span class="pd-ev-round">第 {{ ev.round }} 轮 · {{ ev.field }}</span>
              <span v-if="ev.confidencePct !== null" class="pd-ev-conf">{{ ev.confidencePct }}% 置信</span>
            </div>
            <p class="pd-ev-text">{{ ev.after }}</p>
          </li>
        </ul>
      </div>

      <div v-if="progress.openQuestions.length" class="pd-sub-section">
        <span class="pd-mini-kicker">当前待澄清焦点</span>
        <ul class="pd-openq-list">
          <li v-for="q in progress.openQuestions" :key="q">{{ q }}</li>
        </ul>
      </div>
    </div>
  </section>
</template>
