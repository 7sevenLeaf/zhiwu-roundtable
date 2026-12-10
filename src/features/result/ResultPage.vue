<script setup lang="ts">
import { computed, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRouter } from 'vue-router'
import { ArrowLeft, ArrowRight, Download, PenLine } from 'reicon-vue'
import AppIcon from '../../components/AppIcon.vue'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import HighlightText from '../../components/HighlightText.vue'
import StringTieEnvelope from '../../components/StringTieEnvelope.vue'
import type { Evidence, SessionResult } from '../../domain/interview'
import { avatarImage } from '../../services/avatars'
import { ExportFileError, shareInterview } from '../../services/exportInterview'
import { resetHeaderState } from '../../services/headerState'
import {
  getLiveEvidence, getLiveExport, getLiveResult, getLiveSnapshot, latestLiveSnapshot,
  LiveError, liveMessage, rememberLiveSnapshot,
} from '../../services/live'
import { closeDetail, foreground, online } from '../../services/platform'
import { findProject, getLocalExport, getLocalSimulation, getLocalSnapshot } from '../../services/projects'
import { findReplayCase, getReplayExport, replayFrame } from '../../services/replay'
import { configureStage } from '../../services/stageState'

const props = defineProps<{
  mode: 'live' | 'replay' | 'local'
  id: string
}>()

const router = useRouter()
const replay = computed(() => props.mode === 'replay' ? findReplayCase(props.id) : undefined)
const localSim = computed(() => props.mode === 'local' ? getLocalSimulation(props.id) : undefined)
const liveResult = ref<SessionResult>()
const loading = ref(false)
const message = ref('')
const exporting = ref(false)
const exportMessage = ref('')
const activeTeacher = ref<'all' | string>('all')

const snapshot = computed(() => {
  if (replay.value) return replayFrame(replay.value)
  if (localSim.value) return getLocalSnapshot(props.id)
  return props.mode === 'live' && latestLiveSnapshot.value?.id === props.id ? latestLiveSnapshot.value : undefined
})
const result = computed(() => {
  if (replay.value) return replay.value.result
  if (localSim.value) return localSim.value.result
  return liveResult.value?.sessionId === props.id ? liveResult.value : undefined
})
const evidencePool = computed(() => replay.value?.evidence ?? localSim.value?.evidence ?? result.value?.evidenceIndex ?? [])
const completed = computed(() => snapshot.value?.status === 'completed')
const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const teachers = computed(() =>
  snapshot.value?.roles.filter((role) => role.type === 'teacher').map((role, index) => ({
    ...role,
    avatarClass: index === 1 ? 'avatar-teacher-b' : 'avatar-teacher-a',
    recommendations: result.value?.recommendations.filter((item) => item.roleId === role.id) ?? [],
  })) ?? [],
)
const visibleTeachers = computed(() =>
  activeTeacher.value === 'all' ? teachers.value : teachers.value.filter((teacher) => teacher.id === activeTeacher.value),
)

let readGeneration = 0
let reading = false
let disposed = false

watch(
  () => [props.mode, props.id] as const,
  () => {
    const title = findProject(props.mode, props.id)?.title ?? replay.value?.title ?? localSim.value?.title ?? '访谈结果'
    resetHeaderState(`${title} · 结果`)
    configureStage({ visible: false })
  },
  { immediate: true },
)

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
    const file = replay.value
      ? getReplayExport(replay.value)
      : localSim.value
        ? getLocalExport(id)
        : await getLiveExport(id, result.value?.evidenceIndex ?? [])
    if (disposed || props.id !== id || props.mode !== mode) return
    const outcome = await shareInterview(file)
    exportMessage.value = {
      canceled: '已取消分享',
      downloaded: '已开始下载 JSON',
      shared: '已交给系统分享',
    }[outcome]
  } catch (error) {
    exportMessage.value = error instanceof ExportFileError ? error.message : liveMessage(error)
  } finally {
    exporting.value = false
  }
}
</script>

<template>
  <section class="result-stage" aria-labelledby="result-title">
    <div class="top-nav">
      <RouterLink v-slot="{ href, navigate }" custom :to="{ name: 'interview', params: { mode, id } }">
        <a class="back-link" :href="href" @click="closeDetail() ? $event.preventDefault() : navigate($event)">
          <AppIcon :icon="ArrowLeft" />
          <span>返回对话</span>
        </a>
      </RouterLink>
    </div>

    <div class="page-header result-page-header">
      <h1 id="result-title">访谈结果</h1>
      <div v-if="snapshot" class="result-goal">
        <div class="result-goal-writing">
          <p class="result-goal-text">{{ snapshot.config.goal }}</p>
          <AppIcon :icon="PenLine" class="result-goal-pen" />
        </div>
        <svg class="result-goal-underline" viewBox="0 0 320 12" preserveAspectRatio="none" aria-hidden="true">
          <path d="M3 8 C 78 4, 184 11, 317 4" />
        </svg>
      </div>
    </div>

    <div v-if="message" class="notice-text">
      <p class="field-error" role="alert">{{ message }}</p>
      <div>
        <button type="button" class="btn btn-secondary" :disabled="!online" @click="() => loadResult()">重新读取</button>
      </div>
    </div>

    <template v-if="completed && result && snapshot">
      <div v-if="teachers.length > 1" class="filter-tabs" role="group" aria-label="按教师筛选">
        <button
          type="button"
          class="filter-tab"
          :aria-pressed="activeTeacher === 'all'"
          @click="activeTeacher = 'all'"
        >全部教师</button>
        <button
          v-for="teacher in teachers"
          :key="teacher.id"
          type="button"
          class="filter-tab"
          :aria-pressed="activeTeacher === teacher.id"
          @click="activeTeacher = teacher.id"
        >{{ teacher.name }}</button>
      </div>

      <div class="recommendation-list">
        <template v-for="teacher in visibleTeachers" :key="teacher.id">
          <p v-if="!teacher.recommendations.length" class="meta-text">{{ teacher.name }} · 暂无建议</p>

          <article
            v-for="item in teacher.recommendations"
            :key="item.id"
            class="recommendation-item"
            :class="['rec-tone-accent', 'rec-tone-grid', 'rec-tone-dark'][result.recommendations.findIndex((rec) => rec.id === item.id) % 3]"
          >
            <h3><HighlightText :text="item.text" /></h3>

            <p class="meta-text">适用条件：<HighlightText :text="item.conditions.join('、') || '暂无记录'" /></p>

            <div v-if="item.pendingChecks.length" class="detail-block">
              <span class="meta-text">待核实事项</span>
              <ul class="plain-list">
                <li v-for="check in item.pendingChecks" :key="check" class="meta-text">{{ check }}</li>
              </ul>
            </div>

            <EvidenceLinks
              v-if="item.evidenceIds.length"
              :ids="item.evidenceIds"
              :evidence="evidencePool"
              :remote="mode === 'live'"
              @open="openEvidence"
            />
            <p v-else class="accent-value" style="margin: 0; font-size: 14px">依据待核实</p>

            <div class="recommendation-foot">
              <RouterLink
                class="btn-inline btn-inline-accent"
                :to="{ name: 'interview', params: { mode, id }, hash: `#turn-${item.turnId}` }"
              >
                <span>回到第 {{ turnNumbers.get(item.turnId) }} 轮</span>
                <AppIcon :icon="ArrowRight" />
              </RouterLink>
            </div>

            <div class="rec-signature">
              <div class="rec-signature-text">
                <span class="rec-signature-name">{{ teacher.name }}</span>
                <span class="meta-text topic-dot">{{ teacher.expertise }}</span>
              </div>
              <img
                v-if="avatarImage(teacher)"
                class="avatar-signature"
                :src="avatarImage(teacher)"
                :alt="teacher.name"
              />
              <span v-else class="avatar-circle" :class="teacher.avatarClass" aria-hidden="true">
                {{ teacher.name.slice(0, 1) || '师' }}
              </span>
            </div>
          </article>
        </template>
      </div>

      <section class="section-stack" aria-labelledby="open-questions">
        <div class="top-nav">
          <h2 id="open-questions">仍待核实的问题</h2>
          <span class="accent-value" style="font-size: 14px">{{ result.openQuestions.length }} 项</span>
        </div>
        <ul v-if="result.openQuestions.length" class="plain-list">
          <li v-for="question in result.openQuestions" :key="question" class="body-text">{{ question }}</li>
        </ul>
        <p v-else class="meta-text">暂无</p>
      </section>

      <section class="section-stack">
        <button
          type="button"
          class="btn btn-primary btn-block"
          :disabled="exporting || (mode === 'live' && !online)"
          @click="exportResult"
        >
          <AppIcon :icon="Download" />
          <span>{{ exporting ? '正在导出' : '导出 JSON' }}</span>
        </button>
        <p v-if="mode === 'live' && !online" class="meta-text" role="status">联网后可导出</p>
        <p v-if="exportMessage" class="meta-text" role="status">{{ exportMessage }}</p>
      </section>

      <StringTieEnvelope
        class="result-envelope-footer"
        :meta="['智晤圆桌', `${snapshot.turns.length} 轮讨论`, '访谈结案']"
        title="访谈"
        title-accent="结案"
        :tapes="['愿每一次圆桌交流', '都照亮你的下一步']"
        summary-label="本次议题"
        :summary-value="snapshot.config.goal"
        teachers-label="参与导师"
        :teachers-value="teachers.map((t) => t.name).join(' · ')"
        :note="{
          kicker: '给你的结案小纸条',
          text: result.openQuestions[0] || '先挑出最容易验证的一小步去做，有新进展时，随时回来开启下一场圆桌。',
          cta: exporting ? '正在导出…' : '导出完整记录',
        }"
        @export="exportResult"
        @new-session="router.push({ name: 'setup' })"
        @back="router.push({ name: 'interview', params: { mode, id } })"
      />

      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <p v-else-if="!message" class="meta-text" role="status">
      {{ mode === 'live' ? (!online ? '联网后读取结果' : loading ? '正在读取结果…' : '等待读取结果…') : '完成全部轮次后即可查看结果。' }}
    </p>
  </section>
</template>
