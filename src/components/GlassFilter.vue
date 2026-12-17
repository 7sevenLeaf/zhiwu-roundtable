<script setup lang="ts">
// One shared normal map. The two colour channels offset only the backdrop
// along the normal of a rounded rectangle, with a neutral centre.
function createEdgeMap() {
  const canvas = document.createElement('canvas')
  const width = 400
  const height = 200
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')!
  const map = context.createImageData(width, height)
  const radius = 32
  const bevel = 16
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dx = x + 0.5 - width / 2
      const dy = y + 0.5 - height / 2
      const nx = Math.max(0, Math.abs(dx) - width / 2 + radius) * Math.sign(dx)
      const ny = Math.max(0, Math.abs(dy) - height / 2 + radius) * Math.sign(dy)
      const distance = Math.hypot(nx, ny)
      const t = Math.min(1, Math.max(0, (radius - distance) / bevel))
      const bend = distance ? 127 * (1 - t) ** 2 / distance : 0
      const i = (y * width + x) * 4
      map.data[i] = 128 - nx * bend
      map.data[i + 1] = 128 - ny * bend
      map.data[i + 3] = 255
    }
  }
  context.putImageData(map, 0, 0)
  return canvas.toDataURL()
}

const edgeMap = createEdgeMap()
</script>

<template>
  <svg class="glass-filter-svg" aria-hidden="true" focusable="false">
    <defs>
      <filter id="glass-distortion" x="0" y="0" width="100%" height="100%" color-interpolation-filters="sRGB">
        <feImage :href="edgeMap" preserveAspectRatio="none" result="edge" />
        <feDisplacementMap in="SourceGraphic" in2="edge" scale="48" xChannelSelector="R" yChannelSelector="G" />
      </filter>
    </defs>
  </svg>
</template>
