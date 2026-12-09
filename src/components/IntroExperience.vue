<script setup lang="ts">
import { nextTick, onUnmounted, ref, watch } from 'vue'
import gsap from 'gsap'
import { ArrowRight } from 'reicon-vue'
import introAnswerImg from '../assets/intro/intro-answer.jpg'
import introConfusionImg from '../assets/intro/intro-confusion.jpg'
import introRoundtableImg from '../assets/intro/intro-roundtable.jpg'
import AppIcon from './AppIcon.vue'
import GlassLogoReveal from './GlassLogoReveal.vue'

const emit = defineEmits<{
  enter: []
}>()

interface ShowcaseItem {
  num: string
  line1: string
  line2: string
  clipId: string
  image: string
}

const ITEMS: ShowcaseItem[] = [
  {
    num: '01',
    line1: '你的任何',
    line2: '困惑',
    clipId: 'intro-clip-original',
    image: introConfusionImg,
  },
  {
    num: '02',
    line1: '都可以通过',
    line2: '智晤圆桌',
    clipId: 'intro-clip-blocks',
    image: introRoundtableImg,
  },
  {
    num: '03',
    line1: '得到想要的',
    line2: '答案',
    clipId: 'intro-clip-pixels',
    image: introAnswerImg,
  },
]

const stage = ref<'logo' | 'showcase'>('logo')
const activeIndex = ref(0)
const exiting = ref(false)
const showcaseRef = ref<HTMLElement | null>(null)
const imageRef = ref<SVGImageElement | null>(null)
const mainGroupRef = ref<SVGGElement | null>(null)

let masterTl: gsap.core.Timeline | null = null
let gsapCtx: gsap.Context | null = null

const PIXEL_CELLS = Array.from({ length: 9 }, (_, i) => ({
  x: (i % 3) * 160 + 20,
  y: Math.floor(i / 3) * 160 + 20,
}))

function playClipLoop(index: number) {
  const item = ITEMS[index]
  if (!item || !showcaseRef.value) return
  if (masterTl) {
    masterTl.kill()
    masterTl = null
  }
  if (imageRef.value) imageRef.value.setAttribute('href', item.image)
  if (mainGroupRef.value) mainGroupRef.value.setAttribute('clip-path', `url(#${item.clipId})`)

  const selector = `#${item.clipId} .intro-clip-path`
  gsap.set(selector, { scale: 0, transformOrigin: '50% 50%' })

  const tl = gsap.timeline({
    onComplete: () => {
      if (stage.value !== 'showcase' || exiting.value) return
      const nextIdx = (index + 1) % ITEMS.length
      activeIndex.value = nextIdx
      playClipLoop(nextIdx)
    },
  })

  // 1. IN (Expo Out)
  tl.to(selector, {
    scale: 1,
    duration: 0.78,
    stagger: { amount: 0.38, from: 'random' },
    ease: 'expo.out',
  })
    // 2. IDLE (Sine Breath)
    .to(selector, {
      scale: 1.045,
      duration: 1.25,
      yoyo: true,
      repeat: 1,
      ease: 'sine.inOut',
      stagger: { amount: 0.18, from: 'center' },
    })
    // 3. OUT (Expo In)
    .to(selector, {
      scale: 0,
      duration: 0.55,
      stagger: { amount: 0.28, from: 'edges' },
      ease: 'expo.in',
    })

  masterTl = tl
}

function selectItem(index: number) {
  if (index === activeIndex.value) return
  activeIndex.value = index
  playClipLoop(index)
}

function handleLogoComplete() {
  if (stage.value !== 'logo') return
  stage.value = 'showcase'
}

function handleEnterClick() {
  if (exiting.value) return
  exiting.value = true
  masterTl?.kill()
  emit('enter')
}

watch(stage, async (next) => {
  if (next === 'showcase') {
    await nextTick()
    if (!showcaseRef.value) return
    gsapCtx?.revert()
    gsapCtx = gsap.context(() => {
      playClipLoop(0)
    }, showcaseRef.value)
  }
})

onUnmounted(() => {
  masterTl?.kill()
  gsapCtx?.revert()
})
</script>

<template>
  <div class="intro-experience" :class="{ 'is-exiting': exiting }" role="dialog" aria-modal="true" aria-label="欢迎来到智晤圆桌">
    <Transition name="intro-crossfade" mode="out-in">
      <GlassLogoReveal
        v-if="stage === 'logo'"
        key="logo"
        background="#eef3fa"
        logo-color="#0071e3"
        :loop="false"
        @complete="handleLogoComplete"
      />

      <section
        v-else
        key="showcase"
        ref="showcaseRef"
        class="intro-showcase"
        aria-label="智晤圆桌开场引导"
      >
        <div class="intro-showcase-glow" aria-hidden="true" />

        <!-- Top Visual: GSAP SVG ClipPath Image Interactor -->
        <div class="intro-showcase-visual">
          <svg viewBox="0 0 500 500" class="intro-clip-svg" role="img" :aria-label="`${ITEMS[activeIndex].line1}${ITEMS[activeIndex].line2}`">
            <defs>
              <clipPath id="intro-clip-original">
                <path class="intro-clip-path" d="M480.6,235H19.4c-6,0-10.8-4.9-10.8-10.8v-9.5c0-6,4.9-10.8,10.8-10.8h461.1c6,0,10.8,4.9,10.8,10.8v9.5C491.4,230.2,486.6,235,480.6,235z" />
                <path class="intro-clip-path" d="M483.1,362.4H16.9c-4.6,0-8.3-3.7-8.3-8.3v-1.8c0-4.6,3.7-8.3,8.3-8.3h466.1c4.6,0,8.3,3.7,8.3,8.3v1.8C491.4,358.7,487.7,362.4,483.1,362.4z" />
                <path class="intro-clip-path" d="M460.3,336.3H39.7c-17.2,0-31.1-13.9-31.1-31.1v-31.5c0-17.2,13.9-31.1,31.1-31.1h420.7c17.2,0,31.1,13.9,31.1,31.1v31.5C491.4,322.4,477.5,336.3,460.3,336.3z" />
                <path class="intro-clip-path" d="M459.2,196.2H40.8v-35c0-47.5,38.5-86,86-86h246.5c47.5,0,86,38.5,86,86V196.2z" />
                <path class="intro-clip-path" d="M441.9,424.9H58.1c-9.6,0-17.3-7.8-17.3-17.3v-37.4h418.5v37.4C459.2,417.1,451.5,424.9,441.9,424.9z" />
              </clipPath>

              <clipPath id="intro-clip-blocks">
                <rect class="intro-clip-path" x="20" y="20" width="200" height="280" rx="14" />
                <rect class="intro-clip-path" x="20" y="320" width="200" height="160" rx="14" />
                <rect class="intro-clip-path" x="240" y="20" width="240" height="140" rx="14" />
                <rect class="intro-clip-path" x="240" y="180" width="110" height="160" rx="14" />
                <rect class="intro-clip-path" x="370" y="180" width="110" height="160" rx="14" />
                <rect class="intro-clip-path" x="240" y="360" width="240" height="120" rx="14" />
              </clipPath>

              <clipPath id="intro-clip-pixels">
                <rect
                  v-for="(cell, idx) in PIXEL_CELLS"
                  :key="idx"
                  class="intro-clip-path"
                  :x="cell.x"
                  :y="cell.y"
                  width="140"
                  height="140"
                  rx="6"
                />
              </clipPath>
            </defs>

            <g ref="mainGroupRef" :clip-path="`url(#${ITEMS[0].clipId})`">
              <image
                ref="imageRef"
                :href="ITEMS[0].image"
                width="500"
                height="500"
                preserveAspectRatio="xMidYMid slice"
              />
            </g>
          </svg>
        </div>

        <!-- Middle High-Contrast 3-Phrase Interactive Stack -->
        <nav class="intro-stack-nav" aria-label="核心理念">
          <ul class="intro-stack-list">
            <li
              v-for="(item, index) in ITEMS"
              :key="item.num"
              class="intro-stack-item"
              :class="{ 'is-active': activeIndex === index }"
              @mouseenter="selectItem(index)"
              @click="selectItem(index)"
            >
              <span class="intro-stack-num">{{ item.num }}</span>
              <h2 class="intro-stack-title">
                <span>{{ item.line1 }}</span>
                <span>{{ item.line2 }}</span>
              </h2>
            </li>
          </ul>
        </nav>

        <!-- Bottom CTA: Triggers Bold Immersive Fly-In into the 3D Roundtable -->
        <div class="intro-showcase-foot">
          <button type="button" class="intro-enter-btn liquid-glass-pill" @click="handleEnterClick">
            <span>进入圆桌</span>
            <AppIcon :icon="ArrowRight" />
          </button>
        </div>
      </section>
    </Transition>
  </div>
</template>
