<script setup lang="ts">
import { RouterLink } from 'vue-router'
import { defaultReplayCase, resetReplay } from '../../services/replay'
import LiveSetup from './LiveSetup.vue'

const { id: replayId, config } = defaultReplayCase.snapshots[0]
</script>

<template>
  <section aria-labelledby="setup-title">
    <div class="page-heading">
      <h1 id="setup-title">学业规划访谈</h1>
      <p>围绕学习目标与可用时间，比较不同专长教师的建议。</p>
    </div>

    <div class="entry-list">
      <section class="panel panel-primary" aria-labelledby="replay-title">
        <h2 id="replay-title">离线演示</h2>
        <p>{{ defaultReplayCase.title }}</p>
        <p class="case-meta">
          {{ config.major }} · 大学 {{ config.grade }} 年级 · 每周 {{ config.weeklyHours }} 小时 ·
          {{ config.maxTurns }} 轮访谈
        </p>
        <RouterLink
          class="action action-primary"
          :to="{ name: 'interview', params: { mode: 'replay', id: replayId } }"
          @click="resetReplay(defaultReplayCase)"
        >
          打开离线演示
          <span aria-hidden="true">→</span>
        </RouterLink>
      </section>

      <LiveSetup />
    </div>
  </section>
</template>
