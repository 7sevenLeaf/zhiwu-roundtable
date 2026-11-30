<script setup lang="ts">
import type { Progress } from '../domain/interview'

defineProps<{ progress: Progress }>()
</script>

<template>
  <dl class="data-list">
    <div>
      <dt>当前议题</dt>
      <dd>{{ progress.currentTopic || '尚未开始' }}</dd>
    </div>
    <div>
      <dt>剩余话轮</dt>
      <dd>{{ progress.remainingTurns }} 轮</dd>
    </div>
    <div>
      <dt>已讨论主题</dt>
      <dd>{{ progress.coveredTopics.join('、') || '暂无' }}</dd>
    </div>
    <div>
      <dt>待澄清问题</dt>
      <dd v-if="progress.openQuestions.length">
        <ul class="compact-list">
          <li v-for="question in progress.openQuestions" :key="question">{{ question }}</li>
        </ul>
      </dd>
      <dd v-else>暂无</dd>
    </div>
  </dl>
</template>
