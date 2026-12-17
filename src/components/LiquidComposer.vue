<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'

const props = withDefaults(defineProps<{
  modelValue: string
  prompts?: string[]
  placeholder?: string
  submitAriaLabel?: string
  disabled?: boolean
  busy?: boolean
  rows?: number
  allowEmptySubmit?: boolean
}>(), {
  prompts: () => [],
  placeholder: '输入你想讨论的问题，或点击上方推荐问题…',
  submitAriaLabel: '开始会议',
  disabled: false,
  rows: 2,
  allowEmptySubmit: false,
})

const emit = defineEmits<{
  'update:modelValue': [value: string]
  submit: []
}>()

const inputRef = ref<HTMLTextAreaElement>()
const focused = ref(false)
const nudge = ref(false)
const typed = ref('')
const sheenPos = ref({ x: '50%', y: '0%' })

let typingTimer = 0
const reducedMotion = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

const isEmpty = computed(() => !props.modelValue.trim())

// Exact 7x7 pixel arrow from prompt-composer reference
const ARROW_PIXELS = [
  [3, 0],
  [2, 1], [3, 1], [4, 1],
  [1, 2], [3, 2], [5, 2],
  [0, 3], [3, 3], [6, 3],
  [3, 4], [3, 5], [3, 6],
]

function startTypingLoop() {
  window.clearTimeout(typingTimer)
  if (!props.prompts.length) {
    typed.value = props.placeholder
    return
  }
  if (reducedMotion) {
    typed.value = props.prompts[0]
    return
  }
  let idx = 0
  let n = 0
  let deleting = false

  const tick = () => {
    const full = props.prompts[idx % props.prompts.length] || props.placeholder
    if (!deleting) {
      n += 1
      typed.value = full.slice(0, n)
      if (n >= full.length) {
        deleting = true
        typingTimer = window.setTimeout(tick, 2200)
        return
      }
      typingTimer = window.setTimeout(tick, 28 + Math.random() * 36)
    } else {
      n = Math.max(0, n - 3)
      typed.value = full.slice(0, n)
      if (n === 0) {
        deleting = false
        idx += 1
        typingTimer = window.setTimeout(tick, 380)
        return
      }
      typingTimer = window.setTimeout(tick, 14)
    }
  }
  typingTimer = window.setTimeout(tick, 500)
}

function handlePointerMove(event: PointerEvent) {
  const target = event.currentTarget as HTMLElement | null
  if (!target) return
  const rect = target.getBoundingClientRect()
  sheenPos.value = {
    x: `${(((event.clientX - rect.left) / rect.width) * 100).toFixed(1)}%`,
    y: `${(((event.clientY - rect.top) / rect.height) * 100).toFixed(1)}%`,
  }
}

function handleSubmit() {
  if (props.disabled) return
  if (isEmpty.value && !props.allowEmptySubmit) {
    nudge.value = true
    window.setTimeout(() => { nudge.value = false }, 460)
    inputRef.value?.focus()
    return
  }
  emit('submit')
}

function handleKeydown(event: KeyboardEvent) {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    handleSubmit()
  }
}

watch(() => props.prompts.join('|'), startTypingLoop)
onMounted(startTypingLoop)
onUnmounted(() => window.clearTimeout(typingTimer))
</script>

<template>
  <form
    class="ppc-obsidian-card liquid-glass"
    :class="{ 'is-nudge': nudge }"
    :style="{ '--mx': sheenPos.x, '--my': sheenPos.y }"
    @pointermove="handlePointerMove"
    @submit.prevent="handleSubmit"
  >
    <span class="ppc-obsidian-sheen" aria-hidden="true" />
    <div class="ppc-obsidian-field">
      <textarea
        ref="inputRef"
        class="ppc-obsidian-input"
        :rows="rows"
        :readonly="busy"
        :value="modelValue"
        @input="emit('update:modelValue', ($event.target as HTMLTextAreaElement).value)"
        @focus="focused = true"
        @blur="focused = false"
        @keydown="handleKeydown"
      />
      <span v-if="!modelValue" class="ppc-obsidian-ph" aria-hidden="true">
        {{ focused || !prompts.length ? placeholder : typed }}
        <i v-if="!focused && prompts.length" class="ppc-obsidian-caret" />
      </span>
    </div>

    <div class="ppc-obsidian-tools">
      <div class="ppc-obsidian-chips">
        <slot name="left" />
      </div>

      <button
        type="submit"
        class="ppc-obsidian-send"
        :data-ready="(!isEmpty || allowEmptySubmit) && !disabled ? 'true' : 'false'"
        :disabled="disabled"
        :aria-busy="busy"
        :aria-label="busy ? '正在发送' : submitAriaLabel"
      >
        <svg v-if="!busy" class="ppc-pixel-icon" viewBox="0 0 7 7" aria-hidden="true">
          <rect
            v-for="([x, y], i) in ARROW_PIXELS"
            :key="i"
            :x="x + 0.08"
            :y="y + 0.08"
            width="0.84"
            height="0.84"
            rx="0.12"
          />
        </svg>
      </button>
    </div>
  </form>
</template>
