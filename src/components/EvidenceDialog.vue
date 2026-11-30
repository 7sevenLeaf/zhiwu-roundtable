<script setup lang="ts">
import { nextTick, ref, useId } from 'vue'
import type { Evidence } from '../domain/interview'

const headingId = useId()
const dialog = ref<HTMLDialogElement | null>(null)
const closeButton = ref<HTMLButtonElement | null>(null)
const selected = ref<Evidence>()
let trigger: HTMLElement | undefined

async function open(evidence: Evidence, event: MouseEvent) {
  trigger = event.currentTarget instanceof HTMLElement ? event.currentTarget : undefined
  selected.value = evidence
  await nextTick()
  if (dialog.value && !dialog.value.open) dialog.value.showModal()
  closeButton.value?.focus()
}

function close() {
  dialog.value?.close()
}

function restoreFocus() {
  trigger?.focus({ preventScroll: true })
  trigger = undefined
  selected.value = undefined
}

defineExpose({ open })
</script>

<template>
  <dialog ref="dialog" class="evidence-dialog" :aria-labelledby="headingId" @close="restoreFocus">
    <div v-if="selected" class="dialog-body">
      <h2 :id="headingId">{{ selected.label || '引用资料' }}</h2>
      <template v-if="selected.status === 'available'">
        <p v-if="selected.locator" class="muted">{{ selected.locator }}</p>
        <blockquote v-if="selected.excerpt">{{ selected.excerpt }}</blockquote>
      </template>
      <p v-else>{{ selected.status === 'restricted' ? '此资料查看受限。' : '此资料待核实。' }}</p>
      <button ref="closeButton" type="button" class="action action-secondary" @click="close">
        关闭资料
      </button>
    </div>
  </dialog>
</template>
