<script setup lang="ts">
import type { Progress } from '../domain/interview'

defineProps<{ progress: Progress }>()
</script>

<template>
  <dl class="progress-grid">
    <div>
      <dt>当前议题</dt>
      <dd>{{ progress.currentTopic || '尚未开始' }}</dd>
    </div>
    <div>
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
          <li v-for="question in progress.openQuestions" :key="question" class="speech-part" data-kind="问题">{{ question }}</li>
        </ul>
      </dd>
      <dd v-else class="meta-text">暂无</dd>
    </div>
  </dl>
</template>
