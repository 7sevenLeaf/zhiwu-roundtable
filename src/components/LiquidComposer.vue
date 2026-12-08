<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { ArrowUp } from 'reicon-vue'
import AppIcon from './AppIcon.vue'

const props = withDefaults(defineProps<{
  modelValue: string
  prompts?: string[]
  placeholder?: string
  submitLabel?: string
  submitAriaLabel?: string
  disabled?: boolean
  rows?: number
}>(), {
  prompts: () => [],
  placeholder: '输入你想讨论的问题…',
  submitLabel: '',
  submitAriaLabel: '发送',
  disabled: false,
  rows: 3,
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
      typingTimer = window.setTimeout(tick, 32 + Math.random() * 34)
    } else {
      n = Math.max(0, n - 3)
      typed.value = full.slice(0, n)
      if (n === 0) {
        deleting = false
        idx += 1
        typingTimer = window.setTimeout(tick, 360)
        return
      }
      typingTimer = window.setTimeout(tick, 16)
    }
  }
  typingTimer = window.setTimeout(tick, 450)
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
  if (isEmpty.value) {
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
    class="ppc-glass-card liquid-glass"
    :class="{ 'is-nudge': nudge }"
    :style="{ '--mx': sheenPos.x, '--my': sheenPos.y }"
    @pointermove="handlePointerMove"
    @submit.prevent="handleSubmit"
  >
    <span class="ppc-sheen" aria-hidden="true" />
    <div class="ppc-field">
      <textarea
        ref="inputRef"
        class="ppc-input"
        :rows="rows"
        :value="modelValue"
        @input="emit('update:modelValue', ($event.target as HTMLTextAreaElement).value)"
        @focus="focused = true"
        @blur="focused = false"
        @keydown="handleKeydown"
      />
      <span v-if="!modelValue" class="ppc-ph" aria-hidden="true">
        {{ focused || !prompts.length ? placeholder : typed }}
        <i v-if="!focused && prompts.length" class="ppc-caret" />
      </span>
    </div>

    <div class="ppc-tools">
      <div class="ppc-tools-left">
        <slot name="left" />
      </div>

      <button
        type="submit"
        class="ppc-send-btn"
        :class="{ 'has-label': Boolean(submitLabel) }"
        :data-ready="!isEmpty && !disabled ? 'true' : 'false'"
        :disabled="disabled"
        :aria-label="submitAriaLabel"
      >
        <span v-if="submitLabel">{{ submitLabel }}</span>
        <AppIcon :icon="ArrowUp" />
      </button>
    </div>
  </form>
</template>
