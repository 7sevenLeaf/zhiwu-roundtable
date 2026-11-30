<script setup lang="ts">
import { computed, ref } from 'vue'
import { RouterLink } from 'vue-router'
import EvidenceDialog from '../../components/EvidenceDialog.vue'
import EvidenceLinks from '../../components/EvidenceLinks.vue'
import type { Recommendation } from '../../domain/interview'
import { findReplayCase, replayFrame } from '../../services/replay'

const props = defineProps<{
  mode: 'live' | 'replay'
  id: string
}>()

const replay = computed(() => props.mode === 'replay' ? findReplayCase(props.id) : undefined)
const snapshot = computed(() => replay.value && replayFrame(replay.value))
const completed = computed(() => snapshot.value?.status === 'completed')
const evidenceDialog = ref<InstanceType<typeof EvidenceDialog>>()
const turnNumbers = computed(() => new Map(snapshot.value?.turns.map((turn) => [turn.id, turn.seq])))
const teachers = computed(() =>
  snapshot.value?.roles.filter((role) => role.type === 'teacher').map((role) => ({
    ...role,
    recommendations: replay.value?.result.recommendations.filter((item) => item.roleId === role.id) ?? [],
  })) ?? [],
)

const recommendationTypes: Record<Recommendation['kind'], string> = {
  fact: '事实',
  role_opinion: '角色观点',
  model_inference: '模型推断',
}
</script>

<template>
  <section aria-labelledby="result-title">
    <RouterLink class="back-link" :to="{ name: 'interview', params: { mode, id } }">
      <span aria-hidden="true">←</span> 返回圆桌
    </RouterLink>

    <div class="page-heading">
      <p class="mode-label">{{ mode === 'replay' ? '演示回放' : '实时生成' }}</p>
      <h1 id="result-title">访谈结果</h1>
    </div>

    <template v-if="completed && replay && snapshot">
      <div class="result-overview">
        <p>{{ replay.title }}</p>
        <p class="case-meta">
          案例 {{ replay.source.caseId }} · 版本 {{ replay.source.caseVersion }} ·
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
            :evidence="replay.evidence"
            @open="(source, event) => evidenceDialog?.open(source, event)"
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
        <ul v-if="replay.result.openQuestions.length" class="compact-list">
          <li v-for="question in replay.result.openQuestions" :key="question">{{ question }}</li>
        </ul>
        <p v-else>暂无待核实的问题。</p>
      </section>
      <EvidenceDialog ref="evidenceDialog" />
    </template>

    <div v-else class="panel">
      <p v-if="mode === 'live'">实时访谈结果待接入。</p>
      <p v-else-if="replay">完成回放后即可查看教师建议与证据。</p>
      <p v-else>找不到此离线案例。请返回配置页选择案例。</p>
    </div>
  </section>
</template>
