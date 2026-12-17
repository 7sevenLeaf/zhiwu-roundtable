<script setup lang="ts" generic="T extends string | number">
import { menuMotion } from '../services/motion'
import { nextTick, ref, watch } from 'vue'
import { AngleDown, Check } from 'reicon-vue'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  id: string
  modelValue: T
  options: readonly { value: T; label: string; shortLabel?: string }[]
  label: string
  disabled?: boolean
  invalid?: boolean
  describedBy?: string
}>()

const emit = defineEmits<{
  'update:modelValue': [value: T]
  change: []
}>()

const root = ref<HTMLElement>()
const list = ref<HTMLElement>()
const open = ref(false)

function selectedLabel(compact = false) {
  const item = props.options.find(option => option.value === props.modelValue)
  return (compact && item?.shortLabel) || item?.label || props.label
}

const placement = ref<Record<string, string>>({})

function positionMenu() {
  if (!root.value) return
  const rect = root.value.getBoundingClientRect()
  const viewport = window.visualViewport
  const top = viewport?.offsetTop ?? 0
  const bottom = top + (viewport?.height ?? window.innerHeight)
  const above = rect.top - top - 20
  const below = bottom - rect.bottom - 20
  const maxHeight = 326
  const flip = below < Math.min(maxHeight, props.options.length * 44 + 18) && above > below
  const left = viewport?.offsetLeft ?? 0
  const right = left + (viewport?.width ?? window.innerWidth)
  const width = Math.min(right - left - 24, Math.max(rect.width, 208))
  placement.value = {
    width: width + 'px',
    left: Math.max(left + 12, Math.min(rect.left, right - width - 12)) + 'px',
    maxHeight: Math.min(maxHeight, flip ? above : below) + 'px',
    ...(flip ? { bottom: window.innerHeight - rect.top + 8 + 'px' } : { top: rect.bottom + 8 + 'px' }),
  }
}

async function toggle() {
  if (props.disabled) return
  open.value = !open.value
  if (open.value) {
    positionMenu()
    await nextTick()
    const selected = list.value?.querySelector<HTMLElement>('[aria-selected="true"]')
    const item = selected ?? list.value?.querySelector<HTMLElement>('[role="option"]')
    item?.focus({ preventScroll: true })
    if (item && list.value) list.value.scrollTop = item.offsetTop - (list.value.clientHeight - item.offsetHeight) / 2
  }
}

function choose(value: T) {
  emit('update:modelValue', value)
  emit('change')
  open.value = false
  root.value?.querySelector<HTMLButtonElement>('.select-trigger')?.focus()
}

function onTriggerKeydown(event: KeyboardEvent) {
  if (event.key === 'ArrowDown' || event.key === 'Enter' || event.key === ' ') {
    event.preventDefault()
    if (!open.value) void toggle()
  } else if (event.key === 'Escape') {
    open.value = false
  }
}

function onListKeydown(event: KeyboardEvent) {
  const items = [...(list.value?.querySelectorAll<HTMLElement>('[role="option"]') ?? [])]
  const index = items.indexOf(document.activeElement as HTMLElement)
  if (event.key === 'Escape' || event.key === 'Tab') {
    event.stopPropagation()
    if (event.key === 'Escape') event.preventDefault()
    open.value = false
    root.value?.querySelector<HTMLButtonElement>('.select-trigger')?.focus()
  } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    event.preventDefault()
    const direction = event.key === 'ArrowDown' ? 1 : -1
    items[(index + direction + items.length) % items.length]?.focus()
  } else if (event.key === 'Home' || event.key === 'End') {
    event.preventDefault()
    items[event.key === 'Home' ? 0 : items.length - 1]?.focus()
  }
}

function onDocumentPointerDown(event: PointerEvent) {
  if (!list.value?.contains(event.target as Node) && !root.value?.contains(event.target as Node)) open.value = false
}

watch(open, (visible, _, cleanup) => {
  if (!visible) return
  const controller = new AbortController()
  const { signal } = controller
  document.addEventListener('pointerdown', onDocumentPointerDown, { signal })
  window.addEventListener('scroll', positionMenu, { capture: true, signal })
  window.addEventListener('resize', positionMenu, { signal })
  window.visualViewport?.addEventListener('scroll', positionMenu, { signal })
  window.visualViewport?.addEventListener('resize', positionMenu, { signal })
  cleanup(() => controller.abort())
})
</script>

<template>
  <div ref="root" class="select-menu">
    <button
      :id="id"
      type="button"
      class="select-trigger liquid-glass-pill"
      :aria-label="label + '，' + selectedLabel()"
      :aria-controls="open ? id + '-options' : undefined"
      :class="{ 'is-open': open }"
      :disabled="disabled"
      aria-haspopup="listbox"
      :aria-expanded="open"
      :aria-invalid="invalid"
      :aria-describedby="describedBy"
      @click="toggle"
      @keydown="onTriggerKeydown"
    >
      <span>{{ selectedLabel(true) }}</span>
      <AppIcon :icon="AngleDown" />
    </button>

    <Teleport to="body">
      <Transition v-bind="menuMotion">
        <div v-if="open" ref="list" class="select-options liquid-glass" :id="id + '-options'" :style="placement" role="listbox" :aria-labelledby="id" @keydown="onListKeydown">
          <button
            v-for="option in options"
            :key="option.value"
            type="button"
            class="select-option"
            role="option" tabindex="-1"
            :aria-selected="modelValue === option.value"
            @click="choose(option.value)"
          >
            <span>{{ option.label }}</span>
            <AppIcon v-if="modelValue === option.value" :icon="Check" />
          </button>
        </div>
      </Transition>
    </Teleport>
  </div>
</template>
