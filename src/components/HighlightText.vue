<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  text: string
}>()

interface TextSegment {
  text: string
  mark: boolean
}

// Highlight concrete durations/numbers, actionable recommendations, and key decision phrases
const HIGHLIGHT_REGEX =
  /(\d+\s*(?:小时|周|个月|天|轮|%|分|篇|次)|连续[一二两三四五六七八九十\d]+小时|先做[^，。；！？]{2,12}|建议[^，。；！？]{2,14}|优先[^，。；！？]{2,12}|基线复现|可交付[^，。；！？]{0,8}|夏令营|保研|暑期实习|时间节点|核心[^，。；！？]{2,8})/g

const segments = computed<TextSegment[]>(() => {
  const source = props.text || ''
  if (!source) return []
  const result: TextSegment[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null
  HIGHLIGHT_REGEX.lastIndex = 0

  while ((match = HIGHLIGHT_REGEX.exec(source)) !== null) {
    const start = match.index
    const value = match[0]
    if (start > lastIndex) {
      result.push({ text: source.slice(lastIndex, start), mark: false })
    }
    result.push({ text: value, mark: true })
    lastIndex = start + value.length
  }
  if (lastIndex < source.length) {
    result.push({ text: source.slice(lastIndex), mark: false })
  }
  return result
})
</script>

<template>
  <span class="hl-text">
    <template v-for="(seg, idx) in segments" :key="idx">
      <mark v-if="seg.mark" class="hl-mark">{{ seg.text }}</mark>
      <template v-else>{{ seg.text }}</template>
    </template>
  </span>
</template>
