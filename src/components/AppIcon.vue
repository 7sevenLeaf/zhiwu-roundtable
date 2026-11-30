<script setup lang="ts">
import type { IconComponent } from 'reicon-vue'

defineProps<{
  icon: IconComponent
}>()
</script>

<template>
  <span class="reicon-frame" aria-hidden="true">
    <component :is="icon" :size="18" :stroke-width="1.5" weight="Outline" />
  </span>
</template>
