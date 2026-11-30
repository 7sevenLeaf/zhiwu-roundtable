<script setup lang="ts">
import { RouterLink } from 'vue-router'

defineProps<{
  mode: 'live' | 'replay'
  id: string
}>()
</script>

<template>
  <section aria-labelledby="interview-title">
    <RouterLink class="back-link" :to="{ name: 'setup' }">
      <span aria-hidden="true">←</span> 返回配置
    </RouterLink>

    <div class="page-heading">
      <p class="mode-label">{{ mode === 'replay' ? '演示回放' : '实时生成' }}</p>
      <h1 id="interview-title">圆桌访谈</h1>
    </div>

    <div class="panel">
      <p>{{ mode === 'replay' ? '离线案例正文待接入。' : '实时访谈数据待接入。' }}</p>
      <RouterLink class="action action-primary" :to="{ name: 'result', params: { mode, id } }">
        预览结果页
        <span aria-hidden="true">→</span>
      </RouterLink>
    </div>
  </section>
</template>
