<script setup lang="ts">
import { reducedMotion } from '../services/motion'
import { stageState } from '../services/stageState'
import { onUnmounted, ref, watch } from 'vue'
import gsap from 'gsap'
import { ArrowRight, Moon, Sun } from 'reicon-vue'
import introAnswerImg from '../assets/intro/intro-answer.jpg'
import introConfusionImg from '../assets/intro/intro-confusion.jpg'
import introRoundtableImg from '../assets/intro/intro-roundtable.jpg'
import { isDarkTheme, toggleTheme } from '../services/theme'
import AppIcon from './AppIcon.vue'
import GlassLogoReveal from './GlassLogoReveal.vue'

const emit = defineEmits<{
  enter: []
}>()

interface ShowcaseItem {
  num: string
  text: string
  clipId: string
  image: string
}

const ITEMS: ShowcaseItem[] = [
  {
    num: '01',
    text: '你的任何困惑',
    clipId: 'intro-clip-vortex',
    image: introConfusionImg,
  },
  {
    num: '02',
    text: '都可以通过智晤圆桌',
    clipId: 'intro-clip-roundtable',
    image: introRoundtableImg,
  },
  {
    num: '03',
    text: '得到想要的答案',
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
const morphARef = ref<HTMLSpanElement | null>(null)
const morphBRef = ref<HTMLSpanElement | null>(null)

let masterTl: gsap.core.Timeline | null = null
let gsapCtx: gsap.Context | null = null
let morphRaf = 0

const PIXEL_CELLS = Array.from({ length: 9 }, (_, i) => ({
  x: (i % 3) * 160 + 20,
  y: Math.floor(i / 3) * 160 + 20,
}))

function setMorphFraction(fraction: number) {
  const elA = morphARef.value
  const elB = morphBRef.value
  if (!elA || !elB) return

  const f = Math.max(0.001, Math.min(0.999, fraction))
  const inv = Math.max(0.001, 1 - f)

  // Refined lighter blur curve tuned for Chinese character strokes (crisp coalescence without muddy clumping)
  const blurB = Math.min(4.2 / f - 4.2, 22)
  const blurA = Math.min(4.2 / inv - 4.2, 22)

  elB.style.filter = `blur(${blurB}px)`
  elB.style.opacity = `${Math.pow(f, 0.55)}`

  elA.style.filter = `blur(${blurA}px)`
  elA.style.opacity = `${Math.pow(inv, 0.55)}`
}

function showStaticText(index: number) {
  if (morphRaf) {
    cancelAnimationFrame(morphRaf)
    morphRaf = 0
  }
  const elA = morphARef.value
  const elB = morphBRef.value
  if (!elA || !elB) return
  elA.textContent = ITEMS[index].text
  elA.style.filter = 'blur(0px)'
  elA.style.opacity = '1'
  elB.textContent = ITEMS[(index + 1) % ITEMS.length].text
  elB.style.filter = 'blur(0px)'
  elB.style.opacity = '0'
}

function runGooeyMorph(fromIndex: number, toIndex: number, durationMs = 520) {
  if (morphRaf) cancelAnimationFrame(morphRaf)
  const elA = morphARef.value
  const elB = morphBRef.value
  if (!elA || !elB) return

  elA.textContent = ITEMS[fromIndex].text
  elB.textContent = ITEMS[toIndex].text
  const start = performance.now()

  const tick = (now: number) => {
    const raw = Math.min(1, (now - start) / durationMs)
    // Smooth easeInOutSine for liquid ink coalescence
    const eased = -(Math.cos(Math.PI * raw) - 1) / 2
    if (raw < 1) {
      setMorphFraction(eased)
      morphRaf = requestAnimationFrame(tick)
    } else {
      morphRaf = 0
      showStaticText(toIndex)
    }
  }
  morphRaf = requestAnimationFrame(tick)
}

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
      runGooeyMorph(index, nextIdx, 520)
      activeIndex.value = nextIdx
      playClipLoop(nextIdx)
    },
  })

  // Crisp 2.3s rhythm: 1. IN -> 2. Brief Breath -> 3. OUT
  tl.to(selector, {
    scale: 1,
    duration: 0.56,
    stagger: { amount: 0.22, from: 'random' },
    ease: 'expo.out',
  })
    .to(selector, {
      scale: 1.035,
      duration: 0.62,
      yoyo: true,
      repeat: 1,
      ease: 'sine.inOut',
      stagger: { amount: 0.12, from: 'center' },
    })
    .to(selector, {
      scale: 0,
      duration: 0.42,
      stagger: { amount: 0.18, from: 'edges' },
      ease: 'expo.in',
    })

  masterTl = tl
}

function selectItem(index: number) {
  if (index === activeIndex.value) return
  const prev = activeIndex.value
  activeIndex.value = index
  runGooeyMorph(prev, index, 480)
  playClipLoop(index)
}

function handleLogoComplete() {
  if (stage.value !== 'logo') return
  stage.value = 'showcase'
}

function handleEnterClick() {
  if (exiting.value) return
  exiting.value = true
  if (morphRaf) {
    cancelAnimationFrame(morphRaf)
    morphRaf = 0
  }
  masterTl?.kill()
  if (showcaseRef.value && !reducedMotion.matches) {
    gsap.to(showcaseRef.value.querySelector('.intro-showcase-visual'), {
      scale: 1.26,
      y: -14,
      opacity: 0,
      duration: 0.52,
      ease: 'power3.in',
    })
    gsap.to(showcaseRef.value.querySelectorAll('.intro-morph-stage, .intro-showcase-foot'), {
      y: 26,
      opacity: 0,
      duration: 0.36,
      stagger: 0.04,
      ease: 'power2.in',
    })
  }
  emit('enter')
}

watch(showcaseRef, (el) => {
  if (!el) return
  showStaticText(activeIndex.value)
  gsapCtx?.revert()
  if (reducedMotion.matches) return
  gsapCtx = gsap.context(() => {
    playClipLoop(activeIndex.value)
  }, el)
})

onUnmounted(() => {
  if (morphRaf) cancelAnimationFrame(morphRaf)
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
        :background="isDarkTheme ? '#0f172a' : '#eef3fa'"
        :logo-color="isDarkTheme ? '#5caeff' : '#0071e3'"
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

        <div class="intro-top-utility">
          <span class="intro-brand-pill">智晤圆桌</span>
          <button
            type="button"
            class="intro-theme-toggle"
            :aria-label="isDarkTheme ? '切换到浅色主题' : '切换到深色主题'"
            @click="toggleTheme"
          >
            <AppIcon :icon="isDarkTheme ? Sun : Moon" />
            <span>{{ isDarkTheme ? '浅色' : '深色' }}</span>
          </button>
        </div>

        <!-- Hidden SVG Gooey Threshold Filter tuned cleanly for Chinese typography -->
        <svg class="intro-gooey-defs" aria-hidden="true" focusable="false">
          <defs>
            <filter id="intro-gooey-threshold">
              <feColorMatrix
                in="SourceGraphic"
                type="matrix"
                values="1 0 0 0 0
                        0 1 0 0 0
                        0 0 1 0 0
                        0 0 0 220 -138"
              />
            </filter>
          </defs>
        </svg>

        <!-- Upper Section: GSAP SVG ClipPath Image -->
        <div class="intro-showcase-visual">
          <svg viewBox="0 0 500 500" class="intro-clip-svg" role="img" :aria-label="ITEMS[activeIndex].text">
            <defs>
              <clipPath id="intro-clip-vortex">
                <rect class="intro-clip-path" x="34" y="28" width="206" height="92" rx="46" />
                <rect class="intro-clip-path" x="260" y="28" width="206" height="92" rx="46" />
                <rect class="intro-clip-path" x="24" y="140" width="136" height="220" rx="28" />
                <circle class="intro-clip-path" cx="250" cy="250" r="78" />
                <rect class="intro-clip-path" x="340" y="140" width="136" height="220" rx="28" />
                <rect class="intro-clip-path" x="34" y="380" width="432" height="92" rx="46" />
              </clipPath>

              <clipPath id="intro-clip-roundtable">
                <circle class="intro-clip-path" cx="250" cy="250" r="118" />
                <rect class="intro-clip-path" x="180" y="18" width="140" height="92" rx="28" />
                <rect class="intro-clip-path" x="180" y="390" width="140" height="92" rx="28" />
                <rect class="intro-clip-path" x="18" y="116" width="98" height="122" rx="26" />
                <rect class="intro-clip-path" x="384" y="116" width="98" height="122" rx="26" />
                <rect class="intro-clip-path" x="18" y="262" width="98" height="122" rx="26" />
                <rect class="intro-clip-path" x="384" y="262" width="98" height="122" rx="26" />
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

        <!-- Lower Section: Crisp Liquid-Morphing Phrase (One at a Time) -->
        <div class="intro-morph-stage">
          <span class="intro-morph-num">{{ ITEMS[activeIndex].num }}</span>
          <div class="intro-morph-box" aria-live="polite">
            <span ref="morphARef" class="intro-morph-text">{{ ITEMS[0].text }}</span>
            <span ref="morphBRef" class="intro-morph-text" style="opacity: 0">{{ ITEMS[1].text }}</span>
          </div>
          <div class="intro-morph-dots" role="tablist" aria-label="切换开场引导">
            <button
              v-for="(item, idx) in ITEMS"
              :key="item.num"
              type="button"
              role="tab"
              class="intro-morph-dot"
              :class="{ 'is-active': activeIndex === idx }"
              :aria-selected="activeIndex === idx"
              :aria-label="item.text"
              @click="selectItem(idx)"
            />
          </div>
        </div>

        <!-- Bottom CTA -->
        <div class="intro-showcase-foot">
          <button type="button" :disabled="!stageState.ready" class="intro-enter-btn liquid-glass-pill" @click="handleEnterClick">
            <span>进入圆桌</span>
            <AppIcon :icon="ArrowRight" />
          </button>
        </div>
      </section>
    </Transition>
  </div>
</template>

<style scoped>
.intro-top-utility {
  position: relative;
  z-index: 4;
  width: 100%;
  max-width: 1120px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  flex-shrink: 0;
}

.intro-brand-pill {
  padding: 5px 14px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--chip-bg);
  color: var(--text-secondary);
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.08em;
  white-space: nowrap;
  flex-shrink: 0;
  width: auto;
  min-width: 84px;
  text-align: center;
}

.intro-theme-toggle {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  width: auto;
  min-width: 78px;
  white-space: nowrap;
  flex-shrink: 0;
  height: 34px;
  padding: 0 12px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--chip-bg);
  color: var(--text-secondary);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 160ms ease, color 160ms ease, border-color 160ms ease;
}

.intro-theme-toggle:hover {
  color: var(--text);
  background: var(--surface-hover);
  border-color: var(--line-strong);
}

@media (min-width: 960px) {
  .intro-showcase :deep(.intro-morph-box) {
    min-height: 110px;
    padding: 8px 24px;
  }

  .intro-showcase :deep(.intro-morph-text) {
    padding: 0 20px;
    line-height: 1.32;
  }
}
</style>
