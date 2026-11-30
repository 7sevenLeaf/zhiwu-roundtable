<script setup lang="ts">
import { ref, watch } from 'vue'
import { RouterLink, RouterView, useRoute } from 'vue-router'

const route = useRoute()
const mainContent = ref<HTMLElement | null>(null)

watch(
  () => route.path,
  () => mainContent.value?.focus({ preventScroll: true }),
  { flush: 'post' },
)
</script>

<template>
  <div class="app-shell">
    <header class="site-header">
      <RouterLink class="wordmark" :to="{ name: 'setup' }">智晤圆桌</RouterLink>
      <span class="simulation-label">模拟访谈</span>
    </header>

    <main ref="mainContent" class="content" tabindex="-1">
      <RouterView />
    </main>
  </div>
</template>
