<script setup lang="ts">
import { computed } from 'vue'
import { ArrowUpRight, Clock, ShieldCheck, ShieldLock } from 'reicon-vue'
import type { Evidence } from '../domain/interview'
import AppIcon from './AppIcon.vue'
import '../styles/result-rag.css'

const props = withDefaults(defineProps<{
  ids?: string[]
  evidenceIds?: string[]
  evidence?: Evidence[]
  evidencePool?: Evidence[]
  remote?: boolean
  compact?: boolean
  accent?: string
}>(), {
  remote: false,
  compact: false,
})

const emit = defineEmits<{
  open: [evidence: Evidence, event: MouseEvent]
  'open-evidence': [evidence: Evidence, event: MouseEvent]
}>()

interface ResolvedEvidenceItem {
  index: number
  entry: Evidence
  domain: string
  statusTone: 'is-available' | 'is-restricted' | 'is-pending'
  statusLabel: string
  compactStatusLabel: string
  title: string
  preview: string
}

function extractDomain(url?: string): string {
  if (!url) return ''
  try {
    const parsed = new URL(url)
    return parsed.hostname.replace(/^www\./i, '')
  } catch {
    return ''
  }
}

const entries = computed<ResolvedEvidenceItem[]>(() => {
  const rawIds = props.evidenceIds ?? props.ids ?? []
  const pool = props.evidencePool ?? props.evidence ?? []
  const seen = new Set<string>()
  const dedupedIds: string[] = []
  for (const id of rawIds) {
    if (!id || seen.has(id)) continue
    seen.add(id)
    dedupedIds.push(id)
  }

  return dedupedIds.map((id, idx) => {
    const found = pool.find((item) => item.id === id)
    const entry: Evidence = found ?? { id, status: 'pending' }
    const domain = extractDomain(entry.sourceUrl)

    let statusTone: 'is-available' | 'is-restricted' | 'is-pending' = 'is-pending'
    let statusLabel = '检索中'
    let compactStatusLabel = '检索中'

    if (entry.status === 'available') {
      statusTone = 'is-available'
      statusLabel = '官方可溯源'
      compactStatusLabel = '可溯源'
    } else if (entry.status === 'restricted') {
      statusTone = 'is-restricted'
      statusLabel = '授权复核中'
      compactStatusLabel = '复核中'
    } else {
      statusTone = 'is-pending'
      statusLabel = props.remote && !entry.label ? '检索中' : '待核验'
      compactStatusLabel = props.remote && !entry.label ? '检索中' : '待核验'
    }

    const title = entry.label?.trim() || (props.remote ? '点击查看溯源依据' : '引用资料')
    const preview = entry.excerpt?.trim()
      || (entry.status === 'restricted' ? '受限内部复盘资料 · 点击查看合规说明与编号定位' : '')

    return {
      index: idx + 1,
      entry,
      domain,
      statusTone,
      statusLabel,
      compactStatusLabel,
      title,
      preview,
    }
  })
})

function statusIcon(tone: ResolvedEvidenceItem['statusTone']) {
  if (tone === 'is-available') return ShieldCheck
  if (tone === 'is-restricted') return ShieldLock
  return Clock
}

function handleOpen(entry: Evidence, event: MouseEvent) {
  emit('open', entry, event)
  emit('open-evidence', entry, event)
}
</script>

<template>
  <ul
    v-if="entries.length"
    class="rag-evidence-list"
    :class="{ 'is-compact': compact }"
    :style="accent ? { '--rag-accent': accent } : undefined"
    aria-label="引用依据与溯源链接"
  >
    <li v-for="item in entries" :key="item.entry.id" class="rag-evidence-item">
      <button
        type="button"
        class="rag-evidence-card"
        :class="[item.statusTone, { 'is-compact': compact }]"
        @click.stop="handleOpen(item.entry, $event)"
      >
        <template v-if="compact">
          <span class="rag-cite-index" aria-hidden="true">[{{ item.index }}]</span>
          <span class="rag-status-dot" :class="item.statusTone" aria-hidden="true" />
          <span class="rag-compact-title">{{ item.title }}</span>
          <span v-if="item.domain" class="rag-compact-domain">{{ item.domain }}</span>
          <span class="rag-compact-arrow" aria-hidden="true">
            <AppIcon :icon="ArrowUpRight" />
          </span>
        </template>

        <template v-else>
          <span class="rag-cite-index" aria-hidden="true">[{{ item.index }}]</span>
          <span class="rag-evidence-main">
            <span class="rag-evidence-topline">
              <span class="rag-status-pill" :class="item.statusTone">
                <AppIcon :icon="statusIcon(item.statusTone)" />
                <span>{{ item.statusLabel }}</span>
              </span>
              <span v-if="item.domain" class="rag-domain-chip">{{ item.domain }}</span>
              <span
                v-if="item.entry.status === 'available' && item.entry.exportStatus === 'restricted'"
                class="rag-export-note"
              >
                导出脱敏
              </span>
            </span>

            <span class="rag-evidence-title">{{ item.title }}</span>

            <span v-if="item.entry.locator" class="rag-evidence-locator">
              {{ item.entry.locator }}
            </span>

            <span v-if="item.preview" class="rag-evidence-preview">
              “{{ item.preview }}”
            </span>
          </span>

          <span class="rag-evidence-trail" aria-hidden="true">
            <AppIcon :icon="ArrowUpRight" />
          </span>
        </template>
      </button>
    </li>
  </ul>
</template>
