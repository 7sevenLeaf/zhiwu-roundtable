<script setup lang="ts">
import { computed, nextTick, onUnmounted, ref, useId, watch } from 'vue'
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  Clock,
  Copy,
  ShieldCheck,
  ShieldLock,
  X,
} from 'reicon-vue'
import type { Evidence } from '../domain/interview'
import { liveMessage } from '../services/live'
import { openPublicSource } from '../services/platform'
import AppIcon from './AppIcon.vue'
import HighlightText from './HighlightText.vue'
import '../styles/result-rag.css'

const props = withDefaults(defineProps<{
  visible?: boolean
  evidence?: Evidence | null
  loading?: boolean
  error?: string
  contextNote?: string
}>(), {
  visible: undefined,
  evidence: null,
  loading: false,
  error: '',
  contextNote: '',
})

const emit = defineEmits<{
  close: []
}>()

const headingId = useId()
const dialog = ref<HTMLDialogElement | null>(null)
const closeButton = ref<HTMLButtonElement | null>(null)

const isImperative = ref(false)
const imperativeSelected = ref<Evidence>()
const imperativeLoading = ref(false)
const imperativeError = ref('')
const imperativeContextNote = ref('')
const copyDone = ref(false)

let trigger: HTMLElement | undefined
let generation = 0
let copyTimer: number | undefined

const activeEvidence = computed<Evidence | undefined>(() =>
  isImperative.value ? imperativeSelected.value : (props.evidence ?? undefined),
)
const activeLoading = computed(() =>
  isImperative.value ? imperativeLoading.value : Boolean(props.loading),
)
const activeError = computed(() =>
  isImperative.value ? imperativeError.value : (props.error || ''),
)
const activeContextNote = computed(() =>
  (isImperative.value ? imperativeContextNote.value : props.contextNote) || props.contextNote || '',
)

const sourceDomain = computed(() => {
  const url = activeEvidence.value?.sourceUrl
  if (!url) return ''
  try {
    return new URL(url).hostname.replace(/^www\./i, '')
  } catch {
    return ''
  }
})

const metaLine = computed(() =>
  [sourceDomain.value, activeContextNote.value, activeEvidence.value?.locator].filter(Boolean).join(' · '),
)

const statusMeta = computed(() => {
  const status = activeEvidence.value?.status
  if (status === 'available') {
    return {
      tone: 'is-available',
      label: '可溯源',
      icon: ShieldCheck,
    }
  }
  if (status === 'restricted') {
    return {
      tone: 'is-restricted',
      label: '复核中',
      icon: ShieldLock,
    }
  }
  return {
    tone: 'is-pending',
    label: '待核验',
    icon: Clock,
  }
})

function clearCopyTimer() {
  if (copyTimer !== undefined) {
    window.clearTimeout(copyTimer)
    copyTimer = undefined
  }
}

async function open(
  evidence: Evidence,
  event?: MouseEvent,
  load?: () => Promise<Evidence>,
  contextNote?: string,
) {
  const ticket = ++generation
  clearCopyTimer()
  copyDone.value = false
  isImperative.value = true
  trigger = event?.currentTarget instanceof HTMLElement ? event.currentTarget : undefined
  imperativeSelected.value = evidence
  imperativeError.value = ''
  imperativeContextNote.value = contextNote || ''
  imperativeLoading.value = Boolean(load)
  await nextTick()
  if (dialog.value && !dialog.value.open) dialog.value.showModal()
  closeButton.value?.focus()
  if (!load) return
  try {
    const detail = await load()
    if (ticket === generation) imperativeSelected.value = detail
  } catch (error) {
    if (ticket === generation) imperativeError.value = liveMessage(error)
  } finally {
    if (ticket === generation) imperativeLoading.value = false
  }
}

function close() {
  dialog.value?.close()
}

function restoreFocus() {
  generation++
  clearCopyTimer()
  copyDone.value = false
  trigger?.focus({ preventScroll: true })
  trigger = undefined
  if (isImperative.value) {
    imperativeSelected.value = undefined
    imperativeLoading.value = false
    imperativeError.value = ''
    imperativeContextNote.value = ''
    isImperative.value = false
  }
  emit('close')
}

async function openSource(url: string) {
  try {
    await openPublicSource(url)
  } catch {
    if (isImperative.value) {
      imperativeError.value = '无法打开外部链接'
    }
  }
}

function formatCitationText(item: Evidence): string {
  const lines: string[] = []
  lines.push(`【引用依据】${item.label || item.id}`)
  if (activeContextNote.value) lines.push(`出处：${activeContextNote.value}`)
  if (item.locator) lines.push(`定位：${item.locator}`)
  if (item.status === 'available' && item.excerpt) {
    lines.push(`摘录：${item.excerpt}`)
  } else if (item.status === 'restricted') {
    lines.push('状态：授权复核中')
  } else {
    lines.push('状态：待核验')
  }
  if (item.status === 'available' && item.sourceUrl) {
    lines.push(`链接：${item.sourceUrl}`)
  }
  return lines.join('\n')
}

async function copyCitation() {
  const item = activeEvidence.value
  if (!item) return
  const text = formatCitationText(item)
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
    } else {
      const textarea = document.createElement('textarea')
      textarea.value = text
      textarea.setAttribute('readonly', '')
      textarea.style.position = 'fixed'
      textarea.style.opacity = '0'
      document.body.appendChild(textarea)
      textarea.select()
      document.execCommand('copy')
      textarea.remove()
    }
    copyDone.value = true
    clearCopyTimer()
    copyTimer = window.setTimeout(() => {
      copyDone.value = false
    }, 2200)
  } catch {
    if (isImperative.value) {
      imperativeError.value = '复制失败'
    }
  }
}

watch(
  () => props.visible,
  async (wantOpen) => {
    if (wantOpen === undefined) return
    if (wantOpen) {
      isImperative.value = false
      clearCopyTimer()
      copyDone.value = false
      await nextTick()
      if (dialog.value && !dialog.value.open) {
        dialog.value.showModal()
      }
      closeButton.value?.focus()
    } else if (dialog.value?.open) {
      dialog.value.close()
    }
  },
)

onUnmounted(() => {
  clearCopyTimer()
})

defineExpose({ open, close })
</script>

<template>
  <Teleport to="body">
    <dialog
      ref="dialog"
      class="evidence-dialog rag-dialog liquid-glass-sheet"
      :aria-labelledby="headingId"
      @click.self="close"
      @close="restoreFocus"
    >
      <div v-if="activeEvidence" class="rag-dialog-inner">
        <header class="rag-dialog-head">
          <span class="rag-status-text" :class="statusMeta.tone">
            <AppIcon :icon="statusMeta.icon" />
            <span>{{ statusMeta.label }}</span>
          </span>
          <button
            ref="closeButton"
            type="button"
            class="icon-btn"
            aria-label="关闭"
            @click="close"
          >
            <AppIcon :icon="X" />
          </button>
        </header>

        <div class="rag-dialog-title-block">
          <h2 :id="headingId" class="rag-dialog-title">
            {{ activeEvidence.label || '引用依据' }}
          </h2>
          <p v-if="metaLine" class="rag-dialog-meta">{{ metaLine }}</p>
        </div>

        <div v-if="activeLoading" class="rag-dialog-loading" role="status">
          <span>正在读取原文…</span>
        </div>

        <div v-else-if="activeError" class="rag-dialog-alert" role="alert">
          <AppIcon :icon="AlertCircle" />
          <span>{{ activeError }}</span>
        </div>

        <template v-else-if="activeEvidence.status === 'available'">
          <blockquote v-if="activeEvidence.excerpt" class="rag-quote">
            <HighlightText :text="activeEvidence.excerpt" />
          </blockquote>
          <p v-if="activeEvidence.exportStatus === 'restricted'" class="rag-note-line">
            <AppIcon :icon="ShieldLock" />
            <span>导出档案时将自动脱敏</span>
          </p>
        </template>

        <p v-else-if="activeEvidence.status === 'restricted'" class="rag-note-line">
          <AppIcon :icon="ShieldLock" />
          <span>受限语料，仅保留编号与定位信息</span>
        </p>

        <p v-else class="rag-note-line">
          <AppIcon :icon="Clock" />
          <span>请以目标院校官方最新公告为准</span>
        </p>

        <footer class="rag-dialog-footer">
          <button
            type="button"
            class="rag-action-btn is-secondary"
            :class="{ 'is-copied': copyDone }"
            @click="copyCitation"
          >
            <AppIcon :icon="copyDone ? Check : Copy" />
            <span>{{ copyDone ? '已复制' : '复制引用' }}</span>
          </button>

          <button
            v-if="activeEvidence.status === 'available' && activeEvidence.sourceUrl"
            type="button"
            class="rag-action-btn is-primary"
            @click="openSource(activeEvidence.sourceUrl)"
          >
            <span>查看原文</span>
            <AppIcon :icon="ArrowUpRight" />
          </button>
        </footer>
      </div>
    </dialog>
  </Teleport>
</template>
