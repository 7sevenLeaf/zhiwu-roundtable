<script setup lang="ts">
import { computed } from 'vue'
import { speechParts } from '../domain/speech'
import HighlightText from './HighlightText.vue'

const props = defineProps<{
  text: string
  student: boolean
  highlights?: string[]
  preview?: 'stage' | 'lane'
}>()

const blocks = computed(() => speechParts(props.text, props.student))
</script>

<template>
  <span class="speech-blocks" :data-preview="preview">
    <span
      v-for="(block, index) in blocks" :key="block.kind"
      class="speech-part" :class="{ 'liquid-glass': preview === 'stage' }" :data-kind="block.kind"
    >
      <slot v-if="!index" />
      <span class="speech-copy">
        <span class="speech-label">{{ block.kind }}</span>
        <HighlightText :text="block.text" :highlights="highlights" />
      </span>
      <span v-if="preview === 'stage' && index === blocks.length - 1" class="rt-bubble-tail" aria-hidden="true" />
    </span>
  </span>
</template>
