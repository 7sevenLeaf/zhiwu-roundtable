<script setup lang="ts">
import { reducedMotion, vPress } from './services/motion'
import { App } from '@capacitor/app'
import { computed, onMounted, ref, watch } from 'vue'
import { RouterView, useRoute, useRouter } from 'vue-router'
import { Folder, Plus, Sliders } from 'reicon-vue'
import AppIcon from './components/AppIcon.vue'
import GlassFilter from './components/GlassFilter.vue'
import IntroExperience from './components/IntroExperience.vue'
import PersistentRoundtable from './components/PersistentRoundtable.vue'
import { clearExpiredExports } from './services/exportInterview'
import { headerState, triggerHeaderContextToggle } from './services/headerState'
import { completeIntro, onboardingState } from './services/onboarding'
import { closeDetail, observePlatform } from './services/platform'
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

async function handleEnterFromIntro() {
  if (route.name !== 'setup') await router.replace({ name: 'setup' })
  if (!reducedMotion.matches) triggerCinematicFlyIn()
  completeIntro()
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
          v-press
          class="bottom-nav-icon-btn"
          :class="{ 'is-active': route.name === 'setup' }"
          aria-label="新建圆桌"
          @click="goNewRoundtable"
        >
          <AppIcon :icon="Plus" />
        </button>

        <button
          type="button"
          v-press
          class="bottom-nav-icon-btn"
          :class="{ 'is-active': route.name === 'projects' }"
          aria-label="项目列表"
          @click="goProjects"
        >
          <AppIcon :icon="Folder" />
        </button>
      </nav>
    </div>
  </div>
</template>
