<script setup lang="ts">
import { App } from '@capacitor/app'
import { onMounted, ref, watch } from 'vue'
import { RouterView, useRoute, useRouter } from 'vue-router'
import { Sidebar } from 'reicon-vue'
import AppIcon from './components/AppIcon.vue'
import ProjectSidebar from './components/ProjectSidebar.vue'
import { clearExpiredExports } from './services/exportInterview'
import { headerState } from './services/headerState'
import { closeDetail, observePlatform } from './services/platform'

const route = useRoute()
const router = useRouter()
const mainContent = ref<HTMLElement | null>(null)
const sidebarCollapsed = ref(false)
const mobileSidebarOpen = ref(false)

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
  () => {
    mobileSidebarOpen.value = false
    mainContent.value?.focus({ preventScroll: true })
  },
  { flush: 'post' },
)
</script>

<template>
  <div class="agent-workspace" :class="{ 'is-sidebar-collapsed': sidebarCollapsed }">
    <ProjectSidebar
      :mobile-open="mobileSidebarOpen"
      @toggle-collapse="sidebarCollapsed = !sidebarCollapsed"
      @close-mobile="mobileSidebarOpen = false"
    />

    <div class="agent-main">
      <header
        class="workspace-topbar"
        :class="{ 'is-empty-desktop': !headerState.title && !headerState.progressText && !headerState.showProgress && !sidebarCollapsed }"
      >
        <div class="topbar-left">
          <button
            type="button"
            class="icon-btn mobile-only-btn"
            aria-label="打开项目侧边栏"
            @click="mobileSidebarOpen = true"
          >
            <AppIcon :icon="Sidebar" />
          </button>
          <button
            v-if="sidebarCollapsed"
            type="button"
            class="icon-btn desktop-only-btn"
            aria-label="展开侧边栏"
            @click="sidebarCollapsed = false"
          >
            <AppIcon :icon="Sidebar" />
          </button>
          <span v-if="headerState.title" class="topbar-title">{{ headerState.title }}</span>
        </div>

        <div class="topbar-right">
          <span v-if="headerState.progressText" class="accent-value" style="font-size: 14px">
            {{ headerState.progressText }}
          </span>
        </div>

        <div
          v-if="headerState.showProgress"
          class="topbar-progress-track"
          role="progressbar"
          aria-label="圆桌进度"
          :aria-valuenow="headerState.progressPercent"
          aria-valuemin="0"
          aria-valuemax="100"
        >
          <div class="topbar-progress-fill" :style="{ width: `${headerState.progressPercent}%` }" />
        </div>
      </header>

      <main ref="mainContent" class="workspace-content" tabindex="-1">
        <RouterView />
      </main>
    </div>
  </div>
</template>
