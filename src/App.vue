<script setup lang="ts">
import { App } from '@capacitor/app'
import { onMounted, ref, watch } from 'vue'
import { RouterLink, RouterView, useRoute, useRouter } from 'vue-router'
import { clearExpiredExports } from './services/exportInterview'
import { closeDetail, observePlatform } from './services/platform'

const route = useRoute()
const router = useRouter()
const mainContent = ref<HTMLElement | null>(null)

onMounted(() => {
  void clearExpiredExports()
  void observePlatform((canGoBack) => {
    if (closeDetail()) return
    if (canGoBack) router.back()
    else if (route.name === 'result') void router.replace({ name: 'interview', params: route.params })
    else if (route.name !== 'setup') void router.replace({ name: 'setup' })
    else void App.exitApp()
  }).catch(() => {})
})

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
