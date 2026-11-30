<script setup lang="ts">
import { computed } from 'vue'
import { FileText } from 'reicon-vue'
import type { Evidence } from '../domain/interview'
import AppIcon from './AppIcon.vue'

const props = defineProps<{ ids: string[]; evidence: Evidence[]; remote?: boolean }>()
const emit = defineEmits<{ open: [evidence: Evidence, event: MouseEvent] }>()
const entries = computed(() => props.ids.map((id) => (
  props.evidence.find((item) => item.id === id) ?? { id, status: 'pending' } satisfies Evidence
)))

const statusText = {
  available: '可查看',
  pending: '待核实',
  restricted: '查看受限',
}
</script>

<template>
  <ul v-if="entries.length" class="evidence-list">
    <li v-for="entry in entries" :key="entry.id">
      <button type="button" class="evidence-btn" @click="emit('open', entry, $event)">
        <span style="display: inline-flex; align-items: center; gap: 8px">
          <AppIcon :icon="FileText" />
          <span>{{ entry.label || '引用资料' }}</span>
        </span>
        <span class="meta-text">
          <template v-if="entry.label || !remote">{{ statusText[entry.status] }}</template>
          <template v-else>查看资料</template>
          <template v-if="entry.status === 'available' && entry.exportStatus === 'restricted'"> · 导出受限</template>
        </span>
      </button>
    </li>
  </ul>
</template>
