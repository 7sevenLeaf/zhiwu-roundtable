<script setup lang="ts">
import { App } from '@capacitor/app'
import { computed, onMounted, ref, watch } from 'vue'
import { RouterView, useRoute, useRouter } from 'vue-router'
import { Folder, Plus, Server, Sliders } from 'reicon-vue'
import AppIcon from './components/AppIcon.vue'
import GlassFilter from './components/GlassFilter.vue'
import IntroExperience from './components/IntroExperience.vue'
import PersistentRoundtable from './components/PersistentRoundtable.vue'
import ServerModeDrawer from './components/ServerModeDrawer.vue'
import { clearExpiredExports } from './services/exportInterview'
import { headerState, triggerHeaderContextToggle } from './services/headerState'
import { completeIntro, onboardingState } from './services/onboarding'
import { closeDetail, observePlatform } from './services/platform'
import { syncProjectsWithServer } from './services/projects'
import {
  fetchMyProfile,
  fetchServerInfo,
  isServerAuthenticated,
  isServerMode,
  openServerModeDrawer,
  serverModeState,
} from './services/serverMode'
import { stageState, triggerCinematicFlyIn } from './services/stageState'

const route = useRoute()
const router = useRouter()
const mainContent = ref<HTMLElement | null>(null)

const showTopbar = computed(() => {
  if (onboardingState.introActive) return false
  return Boolean(
    headerState.title ||
    headerState.progressText ||
    headerState.hasContextToggle ||
    headerState.showProgress,
  )
})

const showBottomNav = computed(() => {
  if (onboardingState.introActive) return false
  return route.name !== 'result'
})

function handleEnterFromIntro() {
  completeIntro()
  triggerCinematicFlyIn()
  if (route.name !== 'setup') {
    void router.replace({ name: 'setup' })
  }
}

function goNewRoundtable() {
  if (route.name === 'setup') return
  void router.push({ name: 'setup' })
}

function goProjects() {
  if (route.name === 'projects') return
  void router.push({ name: 'projects' })
}

onMounted(() => {
  void clearExpiredExports()
  if (isServerMode.value) {
    void fetchServerInfo().catch(() => {})
    if (isServerAuthenticated.value) {
      void fetchMyProfile().catch(() => {})
      void syncProjectsWithServer().catch(() => {})
    }
  }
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
    mainContent.value?.focus({ preventScroll: true })
  },
  { flush: 'post' },
)
</script>

<template>
  <div class="mobile-viewport-bg">
    <div class="mobile-app-shell" :class="{ 'has-bottom-nav': showBottomNav, 'is-intro-active': onboardingState.introActive }">
      <GlassFilter />

      <PersistentRoundtable />

      <Transition name="intro-warp">
        <IntroExperience v-if="onboardingState.introActive" @enter="handleEnterFromIntro" />
      </Transition>

      <header v-if="showTopbar" class="workspace-topbar liquid-glass-bar">
        <div class="topbar-left">
          <span v-if="headerState.title" class="topbar-title">{{ headerState.title }}</span>
        </div>

        <div class="topbar-right">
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

      <div id="stage-top-slot" class="stage-top-slot" />

      <main
        ref="mainContent"
        class="workspace-content"
        :class="{ 'is-flyin-hidden': stageState.flyInInProgress }"
        tabindex="-1"
      >
        <RouterView />
      </main>

      <nav
        v-if="showBottomNav"
        class="mobile-bottom-nav liquid-glass-dock"
        :class="{ 'is-flyin-hidden': stageState.flyInInProgress }"
        aria-label="主导航"
      >
        <button
          type="button"
          class="bottom-nav-icon-btn"
          :class="{ 'is-active': route.name === 'setup' }"
          aria-label="新建圆桌"
          @click="goNewRoundtable"
        >
          <AppIcon :icon="Plus" />
        </button>

        <button
          type="button"
          class="bottom-nav-icon-btn"
          :class="{ 'is-active': route.name === 'projects' }"
          aria-label="项目列表"
          @click="goProjects"
        >
          <AppIcon :icon="Folder" />
        </button>

        <button
          type="button"
          class="bottom-nav-icon-btn server-nav-btn"
          :class="{
            'is-active': serverModeState.drawerOpen,
            'is-server-on': isServerMode,
          }"
          :aria-label="isServerMode ? '服务器模式设置' : '本地模式与服务器设置'"
          :title="isServerMode ? '服务器模式' : '本地模式'"
          @click="openServerModeDrawer"
        >
          <AppIcon :icon="Server" />
          <span
            class="server-nav-dot"
            :class="{
              'is-green': isServerMode && serverModeState.serverInfo?.model.healthy,
              'is-blue': isServerMode && !serverModeState.serverInfo?.model.healthy,
            }"
            aria-hidden="true"
          />
        </button>
      </nav>

      <ServerModeDrawer />
    </div>
  </div>
</template>

<style scoped>
.server-nav-btn {
  position: relative;
}

.server-nav-dot {
  position: absolute;
  top: 7px;
  right: 7px;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #9ca3af;
  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.85);
}

.server-nav-dot.is-green {
  background: #16a34a;
}

.server-nav-dot.is-blue {
  background: var(--accent);
}
</style>
