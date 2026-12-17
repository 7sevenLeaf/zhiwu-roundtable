<script setup lang="ts">
import { computed } from 'vue'
import type { HighlightSpan } from '../domain/interview'
import { speechParts } from '../domain/speech'
import HighlightText, { type HighlightInput } from './HighlightText.vue'

const props = defineProps<{
  text: string
  student: boolean
  highlights?: ReadonlyArray<HighlightInput>
  highlightSpans?: readonly HighlightSpan[]
  preview?: 'stage' | 'lane'
}>()

const blocks = computed(() => speechParts(props.text, props.student))

const effectiveHighlights = computed<ReadonlyArray<HighlightInput> | undefined>(() => {
  const combined: HighlightInput[] = []
  if (props.highlightSpans?.length) combined.push(...props.highlightSpans)
  if (props.highlights?.length) combined.push(...props.highlights)
  return combined.length ? combined : undefined
})
</script>

<template>
  <span class="speech-blocks" :data-preview="preview">
    <span
      v-for="(block, index) in blocks" :key="block.kind"
      class="speech-part" :data-kind="block.kind"
    >
      <slot v-if="!index" />
      <span class="speech-copy">
        <span class="speech-label">{{ block.kind }}</span>
        <HighlightText :text="block.text" :highlights="effectiveHighlights" />
      </span>
      <span v-if="preview === 'stage' && index === blocks.length - 1" class="rt-bubble-tail" aria-hidden="true" />
    </span>
  </span>
</template>
