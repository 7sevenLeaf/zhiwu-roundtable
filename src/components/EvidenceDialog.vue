<script setup lang="ts">
import { computed, nextTick, onUnmounted, ref, useId, watch } from 'vue'
import {
  AlertCircle,
  ArrowUpRight,
  BookOpen,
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

const statusMeta = computed(() => {
  const status = activeEvidence.value?.status
  if (status === 'available') {
    return {
      tone: 'is-available',
      label: '官方可溯源',
      icon: ShieldCheck,
    }
  }
  if (status === 'restricted') {
    return {
      tone: 'is-restricted',
      label: '授权复核中',
      icon: ShieldLock,
    }
  }
  return {
    tone: 'is-pending',
    label: '检索核验中',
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
      imperativeError.value = '无法打开外部资料链接，请检查浏览器拦截设置后重试。'
    }
  }
}

function formatCitationText(item: Evidence): string {
  const lines: string[] = []
  lines.push(`【RAG 引用依据】${item.label || item.id}`)
  if (activeContextNote.value) lines.push(`引用上下文：${activeContextNote.value}`)
  if (item.locator) lines.push(`出处定位：${item.locator}`)
  if (item.status === 'available' && item.excerpt) {
    lines.push(`原文摘录：${item.excerpt}`)
  } else if (item.status === 'restricted') {
    lines.push('核验状态：授权复核中（受限语料，遵守隐私与版权边界，仅提供编号定位）')
  } else {
    lines.push('核验状态：待核验（请结合目标高校或官方最新通知核实）')
  }
  if (item.status === 'available' && item.sourceUrl) {
    lines.push(`权威来源：${item.sourceUrl}`)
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
      imperativeError.value = '复制失败，请手动选中上方依据内容复制。'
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
      class="evidence-dialog rag-dialog"
      :aria-labelledby="headingId"
      @click.self="close"
      @close="restoreFocus"
    >
    <div v-if="activeEvidence" class="rag-dialog-inner">
      <header class="rag-dialog-head">
        <div class="rag-dialog-badges">
          <span class="rag-dialog-kicker">RAG 证据溯源</span>
          <span class="rag-status-pill" :class="statusMeta.tone">
            <AppIcon :icon="statusMeta.icon" />
            <span>{{ statusMeta.label }}</span>
          </span>
        </div>
        <button
          ref="closeButton"
          type="button"
          class="rag-dialog-close"
          aria-label="关闭资料溯源弹窗"
          @click="close"
        >
          <AppIcon :icon="X" />
        </button>
      </header>

      <div class="rag-dialog-title-block">
        <h2 :id="headingId" class="rag-dialog-title">
          {{ activeEvidence.label || '引用依据详情' }}
        </h2>
        <div v-if="activeContextNote || activeEvidence.locator || sourceDomain" class="rag-dialog-meta-row">
          <span v-if="activeContextNote" class="rag-context-pill">
            {{ activeContextNote }}
          </span>
          <span v-if="sourceDomain" class="rag-domain-chip is-strong">
            {{ sourceDomain }}
          </span>
        </div>
        <p v-if="activeEvidence.locator" class="rag-dialog-locator">
          <AppIcon :icon="BookOpen" />
          <span>{{ activeEvidence.locator }}</span>
        </p>
      </div>

      <div v-if="activeLoading" class="rag-dialog-loading" role="status">
        <span class="rag-loading-dot" aria-hidden="true" />
        <span>正在核验并读取原始引证材料…</span>
      </div>

      <div v-else-if="activeError" class="rag-dialog-alert" role="alert">
        <AppIcon :icon="AlertCircle" />
        <span>{{ activeError }}</span>
      </div>

      <template v-else-if="activeEvidence.status === 'available'">
        <blockquote v-if="activeEvidence.excerpt" class="rag-quote-card">
          <span class="rag-quote-label">原文摘录</span>
          <p class="rag-quote-body">
            <HighlightText :text="activeEvidence.excerpt" />
          </p>
        </blockquote>
        <p v-else class="rag-empty-note">
          该条权威资料已通过来源核验，可直接前往下方原网页查阅完整条款。
        </p>

        <div v-if="activeEvidence.exportStatus === 'restricted'" class="rag-compliance-inline">
          <AppIcon :icon="ShieldLock" />
          <span>本条资料支持页内溯源阅读；导出数据档案时将按合规策略自动脱敏。</span>
        </div>
      </template>

      <div v-else-if="activeEvidence.status === 'restricted'" class="rag-compliance-box">
        <div class="rag-compliance-head">
          <AppIcon :icon="ShieldLock" />
          <strong>授权复核中 · 严守数据与版权合规边界</strong>
        </div>
        <p>
          该条目来源于院系内部教学复盘或受限调研语料，当前公开转载与原文导出授权仍在复核中。为避免未授权传播或隐私泄露，系统仅展示资料编号与定位摘要，不直接暴露原始全文及外部链接。
        </p>
      </div>

      <div v-else class="rag-compliance-box is-pending">
        <div class="rag-compliance-head">
          <AppIcon :icon="Clock" />
          <strong>资料待核验 · 建议以官方最新通知为准</strong>
        </div>
        <p>
          该条依据当前尚未完成在线原文校验或需要结合你所在高校最新教务政策核实。执行前请以目标院校官网与教务处当年度公告为准。
        </p>
      </div>

      <footer class="rag-dialog-footer">
        <button
          type="button"
          class="rag-action-btn is-secondary"
          :class="{ 'is-copied': copyDone }"
          @click="copyCitation"
        >
          <AppIcon :icon="copyDone ? Check : Copy" />
          <span>{{ copyDone ? '已复制引用依据' : '复制引用依据' }}</span>
        </button>

        <button
          v-if="activeEvidence.status === 'available' && activeEvidence.sourceUrl"
          type="button"
          class="rag-action-btn is-primary"
          @click="openSource(activeEvidence.sourceUrl)"
        >
          <span>前往权威原网页</span>
          <AppIcon :icon="ArrowUpRight" />
        </button>
      </footer>
    </div>
    </dialog>
  </Teleport>
</template>
