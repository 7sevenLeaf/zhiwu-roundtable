<script setup lang="ts">
import { computed } from 'vue'
import type { Evidence } from '../domain/interview'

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
  <ul v-if="entries.length" class="evidence-links">
    <li v-for="entry in entries" :key="entry.id">
      <button type="button" class="evidence-link" @click="emit('open', entry, $event)">
        <span>{{ entry.label || '引用资料' }}</span>
        <small v-if="entry.label || !remote">{{ statusText[entry.status] }}</small>
        <small v-else>查看资料</small>
        <small v-if="entry.status === 'available' && entry.exportStatus === 'restricted'">导出受限</small>
      </button>
    </li>
  </ul>
</template>
