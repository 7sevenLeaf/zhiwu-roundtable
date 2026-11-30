<script setup lang="ts">
import { RouterLink } from 'vue-router'

defineProps<{
  mode: 'live' | 'replay'
  id: string
}>()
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

    <div class="panel">
      <p>教师建议与证据待接入。</p>
    </div>
  </section>
</template>
