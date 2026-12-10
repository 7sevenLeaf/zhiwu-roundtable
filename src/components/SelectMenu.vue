<script setup lang="ts">
import { nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { AngleDown, Check } from 'reicon-vue'
import AppIcon from './AppIcon.vue'

const props = defineProps<{
  id: string
  modelValue: number | ''
  options: { value: number; label: string }[]
  placeholder: string
  disabled?: boolean
  invalid?: boolean
  describedBy?: string
}>()

const emit = defineEmits<{
  'update:modelValue': [value: number]
  change: []
}>()

const root = ref<HTMLElement>()
const list = ref<HTMLElement>()
const open = ref(false)

function selectedLabel() {
  return props.options.find((option) => option.value === props.modelValue)?.label ?? props.placeholder
}

async function toggle() {
  if (props.disabled) return
  open.value = !open.value
  if (open.value) {
    await nextTick()
    const selected = list.value?.querySelector<HTMLElement>('[aria-selected="true"]')
    ;(selected ?? list.value?.querySelector<HTMLElement>('[role="option"]'))?.focus()
  }
}

function choose(value: number) {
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
  if (event.key === 'Escape') {
    event.preventDefault()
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
  if (open.value && !root.value?.contains(event.target as Node)) open.value = false
}

onMounted(() => document.addEventListener('pointerdown', onDocumentPointerDown))
onBeforeUnmount(() => document.removeEventListener('pointerdown', onDocumentPointerDown))
</script>

<template>
  <div ref="root" class="select-menu">
    <button
      :id="id"
      type="button"
      class="select-trigger"
      :class="{ 'is-open': open }"
      :disabled="disabled"
      aria-haspopup="listbox"
      :aria-expanded="open"
      :aria-invalid="invalid"
      :aria-describedby="describedBy"
      @click="toggle"
      @keydown="onTriggerKeydown"
    >
      <span :class="{ 'is-placeholder': modelValue === '' }">{{ selectedLabel() }}</span>
      <AppIcon :icon="AngleDown" />
    </button>

    <Transition name="select-pop">
      <div v-if="open" ref="list" class="select-options" role="listbox" :aria-labelledby="id" @keydown="onListKeydown">
        <button
          v-for="option in options"
          :key="option.value"
          type="button"
          class="select-option"
          role="option"
          :aria-selected="modelValue === option.value"
          @click="choose(option.value)"
        >
          <span>{{ option.label }}</span>
          <AppIcon v-if="modelValue === option.value" :icon="Check" />
        </button>
      </div>
    </Transition>
  </div>
</template>
