<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  text: string
  highlights?: string[]
}>()

interface TextSegment {
  text: string
  mark: boolean
}

// Highlight concrete durations/numbers, complete actionable clauses (never cutting mid-word), and key domain terms
const HIGHLIGHT_REGEX =
  /((?:建议|先做|优先|最好先)[^，。；！？：:\n]+|\d+\s*(?:小时|周|个月|天|轮|%|分|篇|次)|连续[一二两三四五六七八九十\d]+小时|基线复现|可交付(?:成果|产出|模块|作品)?|夏令营|保研|暑期实习|时间节点|核心困惑|科研入门|工程实践)/g

const segments = computed<TextSegment[]>(() => {
  const source = props.text || ''
  if (!source) return []
  const result: TextSegment[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null
  const phrases = props.highlights?.filter(v => v && source.includes(v))
  const pattern = phrases?.length
    ? new RegExp(phrases.map(v => v.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|'), 'g')
    : HIGHLIGHT_REGEX
  pattern.lastIndex = 0

  while ((match = pattern.exec(source)) !== null) {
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
