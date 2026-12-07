<script setup lang="ts">
import { App } from '@capacitor/app'
import { onMounted, ref, watch } from 'vue'
import { RouterView, useRoute, useRouter } from 'vue-router'
import { AngleDown, AngleUp, Sidebar, Sliders, Users } from 'reicon-vue'
import AppIcon from './components/AppIcon.vue'
import PersistentRoundtable from './components/PersistentRoundtable.vue'
import ProjectSidebar from './components/ProjectSidebar.vue'
import { clearExpiredExports } from './services/exportInterview'
import { headerState, triggerHeaderContextToggle } from './services/headerState'
import { closeDetail, observePlatform } from './services/platform'
import { stageState } from './services/stageState'

const route = useRoute()
const router = useRouter()
const mainContent = ref<HTMLElement | null>(null)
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
  <div class="mobile-viewport-bg">
    <div class="mobile-app-shell">
      <ProjectSidebar
        :mobile-open="mobileSidebarOpen"
        @close-mobile="mobileSidebarOpen = false"
      />

      <header class="workspace-topbar">
        <div class="topbar-left">
          <button
            type="button"
            class="icon-btn"
            aria-label="打开项目列表"
            @click="mobileSidebarOpen = true"
          >
            <AppIcon :icon="Sidebar" />
          </button>
          <span v-if="headerState.title" class="topbar-title">{{ headerState.title }}</span>
        </div>

        <div class="topbar-right">
          <button
            v-if="stageState.visible && stageState.editable"
            type="button"
            class="topbar-pill-btn"
            data-role-strip-toggle
            :aria-expanded="stageState.roleStripOpen"
            @click="stageState.roleStripOpen = !stageState.roleStripOpen"
          >
            <AppIcon :icon="Users" />
            <span>{{ stageState.roles.length }} 人</span>
            <AppIcon :icon="stageState.roleStripOpen ? AngleUp : AngleDown" />
          </button>

          <span v-if="headerState.progressText" class="accent-value" style="font-size: 14px">
            {{ headerState.progressText }}
          </span>

          <button
            v-if="headerState.hasContextToggle"
            type="button"
            class="icon-btn"
            :aria-expanded="headerState.contextOpen"
            aria-label="访谈背景与进度"
            @click="triggerHeaderContextToggle"
          >
            <AppIcon :icon="Sliders" />
          </button>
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

      <PersistentRoundtable />

      <main ref="mainContent" class="workspace-content" tabindex="-1">
        <RouterView />
      </main>
    </div>
  </div>
</template>
