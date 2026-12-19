<script setup lang="ts">
import { computed } from 'vue'
import { ArrowUpRight } from 'reicon-vue'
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
  statusTone: 'is-available' | 'is-restricted' | 'is-pending'
  title: string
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
    const statusTone: 'is-available' | 'is-restricted' | 'is-pending' =
      entry.status === 'available'
        ? 'is-available'
        : entry.status === 'restricted'
          ? 'is-restricted'
          : 'is-pending'
    const title = entry.label?.trim() || (props.remote ? '查看依据' : '引用资料')
    return { index: idx + 1, entry, statusTone, title }
  })
})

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
    aria-label="引用依据"
  >
    <li v-for="item in entries" :key="item.entry.id" class="rag-evidence-item">
      <button
        type="button"
        class="rag-evidence-link"
        :class="item.statusTone"
        @click.stop="handleOpen(item.entry, $event)"
      >
        <span class="rag-cite-index" aria-hidden="true">[{{ item.index }}]</span>
        <span class="rag-status-dot" :class="item.statusTone" aria-hidden="true" />
        <span class="rag-compact-title">{{ item.title }}</span>
        <AppIcon :icon="ArrowUpRight" />
      </button>
    </li>
  </ul>
</template>
