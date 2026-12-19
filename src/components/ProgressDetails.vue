<script setup lang="ts">
import { computed } from 'vue'
import type { RoleSnapshot, SessionSnapshot, Turn } from '../domain/interview'
import { speechParts } from '../domain/speech'
import type { OrchestratorTrace } from '../services/live'
import { getRoleTheme, parseSpeakerGateReason } from '../services/roleTheme'

const props = defineProps<{
  snapshot: SessionSnapshot & { convergenceNote?: string }
  roles: RoleSnapshot[]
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

const config = computed(() => props.snapshot.config)
const progress = computed(() => props.snapshot.progress)
const completed = computed(() => props.snapshot.status === 'completed')
const topics = computed(() => [...new Set(progress.value.coveredTopics)])
const roleMap = computed(() => new Map(props.roles.map((r) => [r.id, r])))
const teacherRoles = computed(() => props.roles.filter((r) => r.type === 'teacher'))

const conclusions = computed(() => {
  const teachers = new Map(teacherRoles.value.map((role) => [role.id, role.name]))
  return props.snapshot.turns.flatMap((turn) => {
    const teacher = teachers.get(turn.roleId)
    if (!teacher) return []
    const action = speechParts(turn.text, false).find((part) => part.kind === '结论')
    return action ? [{ seq: turn.round ?? turn.seq, teacher, text: action.text }] : []
  })
})

const gateFocusTurn = computed<Turn | undefined>(() => {
  if (props.activeTurn) return props.activeTurn
  for (let i = props.snapshot.turns.length - 1; i >= 0; i--) {
    const t = props.snapshot.turns[i]
    if (roleMap.value.get(t.roleId)?.type === 'teacher') return t
  }
  return props.snapshot.turns.at(-1)
})

const gateParsed = computed(() =>
  gateFocusTurn.value ? parseSpeakerGateReason(gateFocusTurn.value.decision.reason) : null,
)

const gateSpeaker = computed(() =>
  gateFocusTurn.value ? roleMap.value.get(gateFocusTurn.value.roleId) : undefined,
)

const topologyLabelMap: Record<string, string> = {
  supervisor: '主持调度',
  selector: '防连麦点名',
  parallel_fanout: '并行共识',
  swarm: '自由交接',
  legacy: '顺序调度',
}

const activeTopologyLabel = computed(() => {
  const raw = props.orchestratorTrace?.topology || props.configuredTopology
  return raw ? (topologyLabelMap[raw] ?? raw) : ''
})

const teacherStats = computed(() => {
  const turns = props.snapshot.turns
  return teacherRoles.value.map((role) => {
    const roleTurns = turns.filter((t) => t.roleId === role.id)
    const theme = getRoleTheme(role.id, role.name, role.expertise)
    return {
      role,
      shortName: role.name.split('·')[0]?.trim() || role.name,
      stance: theme.stanceTag,
      count: roleTurns.length,
    }
  })
})

const batchMetrics = computed(() => {
  const batches = props.orchestratorTrace?.parallelBatches ?? []
  const ag = batches.map((b) => b.agreement).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  const di = batches.map((b) => b.distinctness).filter((v): v is number => typeof v === 'number' && Number.isFinite(v))
  if (!ag.length && !di.length) return null
  const avg = (arr: number[]) => Math.round((arr.reduce((a, b) => a + b, 0) / arr.length) * 100)
  return {
    agreementPct: ag.length ? avg(ag) : null,
    distinctnessPct: di.length ? avg(di) : null,
  }
})
</script>

<template>
  <dl class="progress-grid">
    <div class="progress-topic speech-part" data-kind="讨论">
      <dt>{{ completed ? '最后议题' : '当前议题' }}</dt>
      <dd>{{ progress.currentTopic || '尚未开始' }}</dd>
    </div>
    <div class="progress-count liquid-glass">
      <dt>剩余话轮</dt>
      <dd><strong>{{ completed ? 0 : progress.remainingTurns }}</strong> 轮</dd>
    </div>
    <div class="progress-wide liquid-glass">
      <dt>访谈背景</dt>
      <dd>
        <span class="progress-profile">
          {{ config.major }} · {{ config.grade }} 年级 · 每周 {{ config.weeklyHours }} 小时
          <template v-if="activeTopologyLabel"> · {{ activeTopologyLabel }}</template>
        </span>
        <p>{{ config.goal }}</p>
        <details v-if="config.background || config.courses?.length || config.constraints?.length">
          <summary>学生经历与条件</summary>
          <p v-if="config.background">{{ config.background }}</p>
          <p v-if="config.courses?.length">已修课程 · {{ config.courses.join('、') }}</p>
          <p v-if="config.constraints?.length">限制条件 · {{ config.constraints.join('、') }}</p>
        </details>
      </dd>
    </div>
    <div v-if="topics.length" class="progress-wide liquid-glass">
      <dt>已讨论主题</dt>
      <dd class="progress-topics">
        <span v-for="topic in topics" :key="topic">{{ topic }}</span>
      </dd>
    </div>
    <div v-if="conclusions.length" class="progress-wide speech-part" data-kind="结论">
      <dt>阶段结论</dt>
      <dd v-for="item in conclusions" :key="`${item.seq}-${item.teacher}`">
        <span class="progress-source">{{ item.teacher }} · 第 {{ item.seq }} 轮</span>
        <p>{{ item.text }}</p>
      </dd>
    </div>
    <div v-if="progress.openQuestions.length" class="progress-wide speech-part" data-kind="问题">
      <dt>{{ completed ? '待核实问题' : '待澄清问题' }}</dt>
      <dd>
        <ul class="plain-list">
          <li v-for="question in progress.openQuestions" :key="question">{{ question }}</li>
        </ul>
      </dd>
    </div>
    <div v-if="snapshot.convergenceNote" class="progress-wide liquid-glass">
      <dt>结束说明</dt>
      <dd>{{ snapshot.convergenceNote }}</dd>
    </div>

    <!-- Collapsible Speaker Gate & Control Telemetry (Zero Visual Clutter by Default) -->
    <div v-if="gateFocusTurn || teacherStats.length" class="progress-wide liquid-glass">
      <dt>控场与调度透视</dt>
      <dd>
        <details class="pd-details">
          <summary>查看举手门控、发言分布与点名控制</summary>

          <div v-if="gateFocusTurn && gateParsed" class="pd-inline-section">
            <p class="pd-inline-line">
              <strong>当前调度：</strong>
              {{ gateSpeaker?.name.split('·')[0]?.trim() || '参与者' }}（第 {{ gateFocusTurn.round ?? gateFocusTurn.seq }} 轮）
            </p>
            <p v-if="gateFocusTurn.thinkingSummary" class="pd-inline-line">
              <strong>思考摘要：</strong>{{ gateFocusTurn.thinkingSummary }}
            </p>
            <p v-if="gateParsed.approvedReason" class="pd-inline-sub">{{ gateParsed.approvedReason }}</p>
            <p v-if="gateParsed.skippedRoles.length" class="pd-inline-sub">
              本轮旁听：{{ gateParsed.skippedRoles.map((s) => `${s.name}（${s.reason}）`).join('；') }}
            </p>
          </div>

          <div v-if="batchMetrics" class="pd-inline-section">
            <p class="pd-inline-sub">
              <template v-if="batchMetrics.distinctnessPct !== null">观点区分度 {{ batchMetrics.distinctnessPct }}%</template>
              <template v-if="batchMetrics.distinctnessPct !== null && batchMetrics.agreementPct !== null"> · </template>
              <template v-if="batchMetrics.agreementPct !== null">共识度 {{ batchMetrics.agreementPct }}%</template>
            </p>
          </div>

          <div v-if="teacherStats.length" class="pd-teacher-compact-list">
            <div v-for="item in teacherStats" :key="item.role.id" class="pd-teacher-compact-row">
              <span class="pd-teacher-compact-name">
                {{ item.shortName }} · {{ item.count }} 次
              </span>
              <span class="pd-teacher-compact-actions">
                <button
                  type="button"
                  class="pd-tiny-btn"
                  :class="{ 'is-active': selectedFilterRoleId === item.role.id }"
                  @click="emit('filterRole', selectedFilterRoleId === item.role.id ? null : item.role.id)"
                >
                  {{ selectedFilterRoleId === item.role.id ? '已筛选' : '只看 TA' }}
                </button>
                <button
                  v-if="mode !== 'replay'"
                  type="button"
                  class="pd-tiny-btn"
                  :class="{ 'is-active': targetMentionRoleId === item.role.id }"
                  @click="emit('mentionRole', item.role)"
                >
                  @点名
                </button>
              </span>
            </div>
          </div>
        </details>
      </dd>
    </div>
  </dl>
</template>
