<script setup lang="ts">
import { computed } from 'vue'
import type { InterviewConfig, Progress } from '../domain/interview'

const props = defineProps<{
  progress: Progress
  config?: InterviewConfig
}>()

const isRoundMode = computed(() => props.progress.completedRounds !== undefined)

const roundSummary = computed(() => {
  const completed = props.progress.completedRounds ?? 0
  const maxRounds = props.config?.maxTurns ?? (completed + props.progress.remainingTurns)
  if (props.progress.remainingTurns === 0 && maxRounds > 0) {
    return `${completed} / ${maxRounds} 轮（已完成）`
  }
  const current = Math.min(Math.max(1, maxRounds), Math.max(1, props.progress.currentRound || completed + 1))
  return `第 ${current} / ${maxRounds} 轮（已完成 ${completed} 轮，剩 ${props.progress.remainingTurns} 轮）`
})
</script>

<template>
  <dl class="progress-grid">
    <div>
      <dt>当前议题</dt>
      <dd>{{ progress.currentTopic || '尚未开始' }}</dd>
    </div>
    <div v-if="isRoundMode">
      <dt>轮次进度</dt>
      <dd class="accent-value">{{ roundSummary }}</dd>
    </div>
    <div v-else>
      <dt>剩余话轮</dt>
      <dd class="accent-value">{{ progress.remainingTurns }} 轮</dd>
    </div>
    <div>
      <dt>已讨论主题</dt>
      <dd>{{ progress.coveredTopics.join('、') || '暂无' }}</dd>
    </div>
    <div>
      <dt>待澄清问题</dt>
      <dd v-if="progress.openQuestions.length">
        <ul class="plain-list">
          <li v-for="question in progress.openQuestions" :key="question">{{ question }}</li>
        </ul>
      </dd>
      <dd v-else class="meta-text">暂无</dd>
    </div>
  </dl>
</template>
