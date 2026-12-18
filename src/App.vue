<script setup lang="ts">
import { App } from '@capacitor/app'
import { computed, onMounted, ref, watch } from 'vue'
import { RouterView, useRoute, useRouter } from 'vue-router'
import { Folder, Moon, Plus, Server, Sliders, Sun } from 'reicon-vue'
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
import { probeLiveBaseUrl } from './services/live'
import {
  fetchMyProfile,
  fetchServerInfo,
  formatServerModelShort,
  isServerAuthenticated,
  isServerMode,
  openServerModeDrawer,
  serverModeState,
} from './services/serverMode'
import { stageState, triggerCinematicFlyIn } from './services/stageState'
import { initTheme, isDarkTheme, toggleTheme } from './services/theme'

const route = useRoute()
const router = useRouter()
const mainContent = ref<HTMLElement | null>(null)

const currentRouteName = computed(() => String(route.name || 'setup'))

const hasPageHeaderContent = computed(() =>
  Boolean(
    headerState.title ||
    headerState.progressText ||
    headerState.hasContextToggle ||
    headerState.showProgress,
  ),
)

const showTopbar = computed(() => !onboardingState.introActive)

const showBottomNav = computed(() => {
  if (onboardingState.introActive) return false
  return route.name !== 'result'
})

const serverHealthy = computed(() => Boolean(isServerMode.value && serverModeState.serverInfo?.model.healthy))

const modeBadgeLabel = computed(() => {
  if (!isServerMode.value) return '本地演示'
  if (serverHealthy.value) {
    const shortModel = formatServerModelShort(serverModeState.serverInfo?.model.modelId)
    return shortModel === '在线' ? '已连服务' : `已连服务 · ${shortModel}`
  }
  return '在线服务'
})

const mobileModeShortLabel = computed(() => {
  if (!isServerMode.value) return '本地演示'
  return serverHealthy.value ? '已连服务' : '在线服务'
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
  initTheme()
  void clearExpiredExports()
  void (async () => {
    await probeLiveBaseUrl().catch(() => '')
    if (isServerMode.value) {
      void fetchServerInfo().catch(() => {})
      if (isServerAuthenticated.value) {
        void fetchMyProfile().catch(() => {})
        void syncProjectsWithServer().catch(() => {})
      }
    }
  })()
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
    <div
      class="mobile-app-shell"
      :data-route="currentRouteName"
      :class="{
        'has-bottom-nav': showBottomNav,
        'is-intro-active': onboardingState.introActive,
        'is-stage-visible': stageState.visible,
      }"
    >
      <GlassFilter />

      <PersistentRoundtable />

      <Transition name="intro-warp">
        <IntroExperience v-if="onboardingState.introActive" @enter="handleEnterFromIntro" />
      </Transition>

      <header
        v-if="showTopbar"
        class="workspace-topbar liquid-glass-bar"
        :class="{ 'is-compact-mobile': !hasPageHeaderContent }"
      >
        <div class="topbar-left">
          <button
            type="button"
            class="topbar-brand-btn"
            :class="{ 'hide-mobile-with-title': Boolean(headerState.title) }"
            aria-label="返回智晤圆桌首页"
            @click="goNewRoundtable"
          >
            <span class="topbar-brand-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="16" height="16" fill="none">
                <circle cx="12" cy="12" r="3.2" fill="currentColor" />
                <path
                  d="M6.2 9.4A6.8 6.8 0 0 1 17.8 9.4M17.8 14.6A6.8 6.8 0 0 1 6.2 14.6"
                  stroke="currentColor"
                  stroke-width="2"
                  stroke-linecap="round"
                />
                <circle cx="12" cy="3.2" r="1.5" fill="currentColor" />
                <circle cx="4.6" cy="16.4" r="1.5" fill="currentColor" />
                <circle cx="19.4" cy="16.4" r="1.5" fill="currentColor" />
              </svg>
            </span>
            <span class="topbar-brand-name">智晤圆桌</span>
          </button>

          <span v-if="headerState.title" class="topbar-divider hide-on-mobile" aria-hidden="true" />
          <span v-if="headerState.title" class="topbar-title">{{ headerState.title }}</span>
        </div>

        <nav class="topbar-desktop-nav" aria-label="主导航">
          <button
            type="button"
            class="topbar-nav-tab"
            :class="{ 'is-active': route.name === 'setup' }"
            @click="goNewRoundtable"
          >
            <AppIcon :icon="Plus" />
            <span>新建圆桌</span>
          </button>
          <button
            type="button"
            class="topbar-nav-tab"
            :class="{ 'is-active': route.name === 'projects' }"
            @click="goProjects"
          >
            <AppIcon :icon="Folder" />
            <span>我的记录</span>
          </button>
        </nav>

        <div class="topbar-right">
          <span v-if="headerState.progressText" class="topbar-progress-pill">
            {{ headerState.progressText }}
          </span>

          <button
            v-if="headerState.hasContextToggle"
            type="button"
            class="icon-btn topbar-action-icon"
            :aria-expanded="headerState.contextOpen"
            aria-label="访谈背景与进度"
            title="访谈背景与进度"
            @click="triggerHeaderContextToggle"
          >
            <AppIcon :icon="Sliders" />
          </button>

          <button
            type="button"
            class="topbar-mode-badge"
            :class="{
              'is-server': isServerMode,
              'desktop-only-mode': showBottomNav,
            }"
            aria-label="打开运行模式与服务设置"
            title="点击切换本地演示或在线服务"
            @click="openServerModeDrawer"
          >
            <span
              class="mode-status-dot"
              :class="{
                'is-green': serverHealthy,
                'is-blue': isServerMode && !serverHealthy,
              }"
              aria-hidden="true"
            />
            <span>{{ modeBadgeLabel }}</span>
          </button>

          <button
            type="button"
            class="topbar-theme-btn"
            :aria-label="isDarkTheme ? '切换到浅色外观' : '切换到深色外观'"
            :title="isDarkTheme ? '切换到浅色外观' : '切换到深色外观'"
            @click="toggleTheme"
          >
            <AppIcon :icon="isDarkTheme ? Sun : Moon" />
            <span class="topbar-theme-label">{{ isDarkTheme ? '浅色' : '深色' }}</span>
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
        aria-label="底部主导航"
      >
        <button
          type="button"
          class="bottom-nav-icon-btn"
          :class="{ 'is-active': route.name === 'setup' }"
          aria-label="新建圆桌"
          @click="goNewRoundtable"
        >
          <AppIcon :icon="Plus" />
          <span class="bottom-nav-label">新建圆桌</span>
        </button>

        <button
          type="button"
          class="bottom-nav-icon-btn"
          :class="{ 'is-active': route.name === 'projects' }"
          aria-label="我的记录"
          @click="goProjects"
        >
          <AppIcon :icon="Folder" />
          <span class="bottom-nav-label">我的记录</span>
        </button>

        <button
          type="button"
          class="bottom-nav-icon-btn server-nav-btn"
          :class="{
            'is-active': serverModeState.drawerOpen,
            'is-server-on': isServerMode,
          }"
          :aria-label="isServerMode ? '在线服务与档案设置' : '本地演示与服务设置'"
          @click="openServerModeDrawer"
        >
          <AppIcon :icon="Server" />
          <span class="bottom-nav-label">{{ mobileModeShortLabel }}</span>
          <span
            class="server-nav-dot"
            :class="{
              'is-green': serverHealthy,
              'is-blue': isServerMode && !serverHealthy,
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
.topbar-progress-pill {
  padding: 4px 10px;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
  font-size: 12.5px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.topbar-action-icon {
  width: 34px;
  height: 34px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--chip-bg);
}

.server-nav-btn {
  position: relative;
}

.server-nav-dot {
  position: absolute;
  top: 7px;
  right: calc(50% - 16px);
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--text-muted);
  box-shadow: 0 0 0 2px var(--bg);
}

.server-nav-dot.is-green {
  background: var(--success);
}

.server-nav-dot.is-blue {
  background: var(--accent);
}

@media (max-width: 959px) {
  .hide-on-mobile,
  .hide-mobile-with-title,
  .desktop-only-mode {
    display: none;
  }
}
</style>
