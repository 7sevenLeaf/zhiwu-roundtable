<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import type { Evidence, Recommendation, SessionResult } from '../../domain/interview'
import { ExportFileError, shareInterview } from '../../services/exportInterview'
import {
  getLiveEvidence, getLiveExport, getLiveResult, getLiveSnapshot, latestLiveSnapshot,
  LiveError, liveMessage, rememberLiveSnapshot,
} from '../../services/live'
import { closeDetail, foreground, online } from '../../services/platform'
import { findReplayCase, getReplayExport, replayFrame } from '../../services/replay'

const props = defineProps<{
  mode: 'live' | 'replay'
  id: string
}>()

const router = useRouter()
const replay = computed(() => props.mode === 'replay' ? findReplayCase(props.id) : undefined)
const liveResult = ref<SessionResult>()
const loading = ref(false)
const message = ref('')
const exporting = ref(false)
const exportMessage = ref('')
const snapshot = computed(() => replay.value ? replayFrame(replay.value)
  : props.mode === 'live' && latestLiveSnapshot.value?.id === props.id ? latestLiveSnapshot.value : undefined)
const result = computed(() => replay.value?.result ?? (liveResult.value?.sessionId === props.id ? liveResult.value : undefined))
const completed = computed(() => snapshot.value?.status === 'completed')
const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const teachers = computed(() =>
  snapshot.value?.roles.filter((role) => role.type === 'teacher').map((role) => ({
    ...role,
    recommendations: result.value?.recommendations.filter((item) => item.roleId === role.id) ?? [],
  })) ?? [],
)

const recommendationTypes: Record<Recommendation['kind'], string> = {
  fact: '事实',
  role_opinion: '角色观点',
  model_inference: '模型推断',
}

let readGeneration = 0
let reading = false
let disposed = false
onUnmounted(() => {
  disposed = true
  readGeneration++
})

async function loadResult(ticket = ++readGeneration) {
  const id = props.id
  if (disposed || props.mode !== 'live' || !online.value || !foreground.value || reading) return
  reading = true
  loading.value = true
  message.value = ''
  try {
    const current = snapshot.value ?? await getLiveSnapshot(id)
    if (ticket !== readGeneration) return
    rememberLiveSnapshot(current)
    if (current.status !== 'completed') {
      await router.replace({ name: 'interview', params: { mode: 'live', id } })
      return
    }
    const next = await getLiveResult(current)
    if (ticket === readGeneration) liveResult.value = next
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

watch([() => props.mode, () => props.id, online, foreground], () => { void loadResult() }, { immediate: true })

function openEvidence(source: Evidence, event: MouseEvent) {
  const id = props.id
  const load = props.mode === 'live' ? () => getLiveEvidence(id, source.id) : undefined
  if (load && !online.value) {
    void evidenceDialog.value?.open(source, event, async () => { throw new LiveError('联网后可查看资料详情。') })
  } else {
    void evidenceDialog.value?.open(source, event, load)
  }
}

async function exportResult() {
  if (!completed.value || exporting.value) return
  const { id, mode } = props
  exporting.value = true
  exportMessage.value = ''
  try {
    const file = replay.value ? getReplayExport(replay.value) : await getLiveExport(id, result.value?.evidenceIndex ?? [])
    if (disposed || props.id !== id || props.mode !== mode) return
    const outcome = await shareInterview(file)
    exportMessage.value = {
      canceled: '已取消分享，可以重新导出。',
      downloaded: '已开始下载 JSON。',
      shared: '已交给系统分享。',
    }[outcome]
  } catch (error) {
    exportMessage.value = error instanceof ExportFileError ? error.message : liveMessage(error)
  } finally {
    exporting.value = false
  }
}
</script>

<template>
  <section aria-labelledby="result-title">
    <RouterLink v-slot="{ href, navigate }" custom :to="{ name: 'interview', params: { mode, id } }">
      <a class="back-link" :href="href" @click="closeDetail() ? $event.preventDefault() : navigate($event)">
        <span aria-hidden="true">←</span> 返回圆桌
      </a>
    </RouterLink>

    <div class="page-heading">
      <p class="mode-label">{{ mode === 'replay' ? '演示回放' : '实时生成' }}</p>
      <h1 id="result-title">访谈结果</h1>
    </div>

    <div v-if="message" class="panel notice">
      <p role="alert">{{ message }}</p>
      <button type="button" class="action action-secondary" :disabled="!online" @click="() => loadResult()">重新读取结果</button>
    </div>

    <template v-if="completed && result && snapshot">
      <div class="result-overview">
        <p>{{ replay?.title || snapshot.config.goal }}</p>
        <p class="case-meta">
          <template v-if="replay">案例 {{ replay.source.caseId }} · 版本 {{ replay.source.caseVersion }} · </template>
          {{ snapshot.endReason === 'turn_limit' ? '达到话轮上限' : '主要议题已讨论' }}
        </p>
      </div>

      <section
        v-for="teacher in teachers"
        :key="teacher.id"
        class="panel teacher-result"
        :aria-labelledby="`teacher-${teacher.id}`"
      >
        <h2 :id="`teacher-${teacher.id}`">{{ teacher.name }}</h2>
        <p class="case-meta">{{ teacher.expertise }}</p>
        <p v-if="!teacher.recommendations.length">本场暂无该教师的建议。</p>
        <article v-for="item in teacher.recommendations" :key="item.id" class="recommendation">
          <p class="case-meta">{{ recommendationTypes[item.kind] }}</p>
          <h3>{{ item.text }}</h3>
          <dl class="data-list">
            <div><dt>适用条件</dt><dd>{{ item.conditions.join('、') || '暂无记录' }}</dd></div>
            <div v-if="item.pendingChecks.length">
              <dt>待核实事项</dt>
              <dd>
                <ul class="compact-list">
                  <li v-for="check in item.pendingChecks" :key="check">{{ check }}</li>
                </ul>
              </dd>
            </div>
          </dl>
          <EvidenceLinks
            v-if="item.evidenceIds.length"
            :ids="item.evidenceIds"
            :evidence="replay?.evidence ?? result.evidenceIndex"
            :remote="!replay"
            @open="openEvidence"
          />
          <p v-else class="verification-note">依据待核实</p>
          <RouterLink
            class="action action-text"
            :to="{ name: 'interview', params: { mode, id }, hash: `#turn-${item.turnId}` }"
          >返回第 {{ turnNumbers.get(item.turnId) }} 轮发言 <span aria-hidden="true">→</span></RouterLink>
        </article>
      </section>

      <section class="panel" aria-labelledby="open-questions">
        <h2 id="open-questions">仍待核实的问题</h2>
        <ul v-if="result.openQuestions.length" class="compact-list">
          <li v-for="question in result.openQuestions" :key="question">{{ question }}</li>
        </ul>
        <p v-else>暂无待核实的问题。</p>
      </section>
      <div class="export-actions">
        <button type="button" class="action action-primary" :disabled="exporting || (mode === 'live' && !online)" @click="exportResult">
          {{ exporting ? '正在准备导出' : '导出 JSON' }}
        </button>
        <p v-if="mode === 'live' && !online" role="status">联网后可读取本场的导出文件。</p>
        <p v-if="exportMessage" role="status">{{ exportMessage }}</p>
      </div>
      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <div v-else-if="!message" class="panel" role="status">
      <p v-if="mode === 'live'">{{ !online ? '联网后可读取实时访谈结果。' : loading ? '正在读取访谈结果。' : '等待读取访谈结果。' }}</p>
      <p v-else-if="replay">完成回放后即可查看教师建议与证据。</p>
      <p v-else>找不到此离线案例。请返回配置页选择案例。</p>
    </div>
  </section>
</template>
