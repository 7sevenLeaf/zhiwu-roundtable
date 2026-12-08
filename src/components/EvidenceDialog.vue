<script setup lang="ts">
import { nextTick, ref, useId } from 'vue'
import { ArrowRight, X } from 'reicon-vue'
import type { Evidence } from '../domain/interview'
import { liveMessage } from '../services/live'
import { openPublicSource } from '../services/platform'
import AppIcon from './AppIcon.vue'
import HighlightText from './HighlightText.vue'

const headingId = useId()
const dialog = ref<HTMLDialogElement | null>(null)
const closeButton = ref<HTMLButtonElement | null>(null)
const selected = ref<Evidence>()
const loading = ref(false)
const message = ref('')
let trigger: HTMLElement | undefined
let generation = 0

async function open(evidence: Evidence, event: MouseEvent, load?: () => Promise<Evidence>) {
  const ticket = ++generation
  trigger = event.currentTarget instanceof HTMLElement ? event.currentTarget : undefined
  selected.value = evidence
  message.value = ''
  loading.value = Boolean(load)
  await nextTick()
  if (dialog.value && !dialog.value.open) dialog.value.showModal()
  closeButton.value?.focus()
  if (!load) return
  try {
    const detail = await load()
    if (ticket === generation) selected.value = detail
  } catch (error) {
    if (ticket === generation) message.value = liveMessage(error)
  } finally {
    if (ticket === generation) loading.value = false
  }
}

function close() {
  dialog.value?.close()
}

function restoreFocus() {
  generation++
  trigger?.focus({ preventScroll: true })
  trigger = undefined
  selected.value = undefined
}

async function openSource(url: string) {
  try { await openPublicSource(url) }
  catch { message.value = '无法打开资料链接，请重试。' }
}

defineExpose({ open })
</script>

<template>
  <dialog ref="dialog" class="evidence-dialog liquid-glass-modal" :aria-labelledby="headingId" @click.self="close" @close="restoreFocus">
    <div v-if="selected" class="dialog-body">
      <div class="top-nav">
        <h2 :id="headingId">{{ selected.label || '引用资料' }}</h2>
        <button ref="closeButton" type="button" class="btn-inline" aria-label="关闭资料" @click="close">
          <AppIcon :icon="X" />
        </button>
      </div>
      <p v-if="loading" class="meta-text" role="status">正在读取资料…</p>
      <p v-else-if="message" class="field-error" role="alert">{{ message }}</p>
      <template v-else-if="selected.status === 'available'">
        <p v-if="selected.locator" class="meta-text">{{ selected.locator }}</p>
        <blockquote v-if="selected.excerpt"><HighlightText :text="selected.excerpt" /></blockquote>
        <button v-if="selected.sourceUrl" type="button" class="btn-inline btn-inline-accent" @click="openSource(selected.sourceUrl)">
          <span>用浏览器打开资料</span>
          <AppIcon :icon="ArrowRight" />
        </button>
        <p v-if="selected.exportStatus === 'restricted'" class="meta-text">可查看，导出受限</p>
      </template>
      <p v-else class="body-text">{{ selected.status === 'restricted' ? '此资料查看受限。' : '此资料待核实。' }}</p>
    </div>
  </dialog>
</template>
