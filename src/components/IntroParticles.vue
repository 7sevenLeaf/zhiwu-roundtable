<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import * as THREE from 'three'
import { ArrowRight } from 'reicon-vue'
import AppIcon from './AppIcon.vue'
import { avatarImage } from '../services/avatars'
import { defaultLocalCatalog } from '../services/projects'

const emit = defineEmits<{
  enter: []
}>()

const canvasHost = ref<HTMLElement>()
const lineStage = ref(0)
const readyToEnter = ref(false)
const entering = ref(false)

const orbitNodes = [
  { role: defaultLocalCatalog.roles[0], name: '学生', style: { '--orbit-x': '-34%', '--orbit-y': '-18%', '--delay': '0.1s' } },
  { role: defaultLocalCatalog.roles[1], name: '科研', style: { '--orbit-x': '35%', '--orbit-y': '-14%', '--delay': '0.28s' } },
  { role: defaultLocalCatalog.roles[2], name: '工程', style: { '--orbit-x': '-32%', '--orbit-y': '16%', '--delay': '0.46s' } },
  { role: defaultLocalCatalog.roles[3], name: '升学', style: { '--orbit-x': '33%', '--orbit-y': '18%', '--delay': '0.62s' } },
]

let renderer: THREE.WebGLRenderer | undefined
let scene: THREE.Scene | undefined
let camera: THREE.PerspectiveCamera | undefined
let points: THREE.Points | undefined
let frameId = 0
let resizeObserver: ResizeObserver | undefined
const timers: number[] = []
let startTime = 0
let flyInStart = 0
let fastForward = false

function createDotTexture() {
  const size = 64
  const canvas = document.createElement('canvas')
  canvas.width = size
  canvas.height = size
  const ctx = canvas.getContext('2d')
  if (!ctx) return null
  const grad = ctx.createRadialGradient(size / 2, size / 2, 2, size / 2, size / 2, size / 2)
  grad.addColorStop(0, 'rgba(255,255,255,1)')
  grad.addColorStop(0.42, 'rgba(255,255,255,0.88)')
  grad.addColorStop(0.76, 'rgba(255,255,255,0.22)')
  grad.addColorStop(1, 'rgba(255,255,255,0)')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, size, size)
  const tex = new THREE.CanvasTexture(canvas)
  tex.needsUpdate = true
  return tex
}

function buildParticleTargets(count: number) {
  const starts = new Float32Array(count * 3)
  const targets = new Float32Array(count * 3)
  const colors = new Float32Array(count * 3)
  const cPrimary = new THREE.Color('#0071e3')
  const cSky = new THREE.Color('#3b9eff')
  const cMist = new THREE.Color('#93c5fd')
  const cInk = new THREE.Color('#334155')

  for (let i = 0; i < count; i++) {
    const i3 = i * 3
    // Scattered 3D cloud
    const rCloud = 3.2 + Math.random() * 5.8
    const thetaCloud = Math.random() * Math.PI * 2
    const phiCloud = Math.acos(2 * Math.random() - 1)
    starts[i3] = rCloud * Math.sin(phiCloud) * Math.cos(thetaCloud)
    starts[i3 + 1] = rCloud * Math.cos(phiCloud) * 0.72 + 0.6
    starts[i3 + 2] = rCloud * Math.sin(phiCloud) * Math.sin(thetaCloud)

    // Target: abstract non-realistic 3D roundtable dot matrix
    let tx = 0
    let ty = 0
    let tz = 0
    let color = cPrimary

    if (i < count * 0.42) {
      // Crisp outer table rim + concentric rings
      const ringIdx = i % 3
      const radius = 1.92 - ringIdx * 0.16 + (Math.random() - 0.5) * 0.04
      const angle = (i / (count * 0.42)) * Math.PI * 2 * 3 + Math.random() * 0.08
      tx = Math.cos(angle) * radius
      tz = Math.sin(angle) * radius
      ty = 0.24 + (Math.random() - 0.5) * 0.08
      color = ringIdx === 0 ? cPrimary : cSky
    } else if (i < count * 0.66) {
      // Inner tabletop dot grid
      const radius = Math.sqrt(Math.random()) * 1.48
      const angle = Math.random() * Math.PI * 2
      tx = Math.cos(angle) * radius
      tz = Math.sin(angle) * radius
      ty = 0.24 + (Math.random() - 0.5) * 0.03
      color = radius < 0.42 ? cPrimary : cMist
    } else if (i < count * 0.80) {
      // Minimalist abstract pedestal column & base ring
      const t = Math.random()
      if (t < 0.55) {
        const angle = Math.random() * Math.PI * 2
        const y = -0.92 + Math.random() * 1.12
        const r = 0.26 + Math.abs(y + 0.36) * 0.12
        tx = Math.cos(angle) * r
        tz = Math.sin(angle) * r
        ty = y
        color = cInk
      } else {
        const angle = Math.random() * Math.PI * 2
        const r = 0.82 + (Math.random() - 0.5) * 0.1
        tx = Math.cos(angle) * r
        tz = Math.sin(angle) * r
        ty = -0.94 + (Math.random() - 0.5) * 0.03
        color = cSky
      }
    } else {
      // 4 abstract seated silhouette particle nodes around the table
      const seatIdx = i % 4
      const seatAngle = -Math.PI / 2 + (seatIdx / 4) * Math.PI * 2
      const seatR = 2.58
      const localAngle = Math.random() * Math.PI * 2
      const localR = Math.random() * 0.26
      const localY = (Math.random() - 0.2) * 0.72
      tx = Math.cos(seatAngle) * seatR + Math.cos(localAngle) * localR
      tz = Math.sin(seatAngle) * seatR + Math.sin(localAngle) * localR
      ty = 0.28 + localY
      color = seatIdx === 0 ? cPrimary : cSky
    }

    targets[i3] = tx
    targets[i3 + 1] = ty + 0.52
    targets[i3 + 2] = tz

    colors[i3] = color.r
    colors[i3 + 1] = color.g
    colors[i3 + 2] = color.b
  }

  return { starts, targets, colors }
}

function skipToReady() {
  if (entering.value || readyToEnter.value) return
  fastForward = true
  lineStage.value = 3
  readyToEnter.value = true
}

function enterRoundtable() {
  if (entering.value) return
  entering.value = true
  flyInStart = performance.now()
  timers.push(
    window.setTimeout(() => {
      emit('enter')
    }, 480),
  )
}

onMounted(() => {
  const container = canvasHost.value
  if (!container) return

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches

  scene = new THREE.Scene()
  camera = new THREE.PerspectiveCamera(42, 1, 0.1, 60)
  camera.position.set(0, 4.4, 8.8)

  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.setClearColor(0x000000, 0)
  container.appendChild(renderer.domElement)

  const count = 1320
  const { starts, targets, colors } = buildParticleTargets(count)
  const positions = new Float32Array(starts)
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3))

  const texture = createDotTexture()
  const material = new THREE.PointsMaterial({
    size: 0.115,
    vertexColors: true,
    transparent: true,
    opacity: 0.92,
    depthWrite: false,
    map: texture ?? undefined,
    sizeAttenuation: true,
  })

  points = new THREE.Points(geometry, material)
  scene.add(points)

  const resize = () => {
    if (!container || !camera || !renderer) return
    const width = Math.max(container.clientWidth, 320)
    const height = Math.max(container.clientHeight, 480)
    camera.aspect = width / height
    camera.updateProjectionMatrix()
    renderer.setSize(width, height, false)
  }
  resize()
  resizeObserver = new ResizeObserver(resize)
  resizeObserver.observe(container)

  startTime = performance.now()

  if (reducedMotion) {
    fastForward = true
    lineStage.value = 3
    readyToEnter.value = true
  } else {
    timers.push(window.setTimeout(() => { lineStage.value = Math.max(lineStage.value, 1) }, 550))
    timers.push(window.setTimeout(() => { lineStage.value = Math.max(lineStage.value, 2) }, 980))
    timers.push(window.setTimeout(() => { lineStage.value = Math.max(lineStage.value, 3) }, 1420))
    timers.push(window.setTimeout(() => { readyToEnter.value = true }, 1820))
  }

  const animate = (now: number) => {
    frameId = requestAnimationFrame(animate)
    if (!points || !camera || !renderer || !scene) return

    const elapsed = (now - startTime) / 1000
    const morphRaw = fastForward ? 1 : Math.min(1, elapsed / 1.15)
    const morph = 1 - Math.pow(1 - morphRaw, 3)

    const posAttr = points.geometry.getAttribute('position') as THREE.BufferAttribute
    const arr = posAttr.array as Float32Array
    for (let i = 0; i < count; i++) {
      const i3 = i * 3
      const swirl = (1 - morph) * 0.45
      const sx = starts[i3]
      const sy = starts[i3 + 1]
      const sz = starts[i3 + 2]
      const tx = targets[i3]
      const ty = targets[i3 + 1]
      const tz = targets[i3 + 2]
      const wave = morph > 0.85 ? Math.sin(elapsed * 1.6 + i * 0.13) * 0.014 : 0
      arr[i3] = sx + (tx - sx) * morph + Math.sin(elapsed + i) * swirl * 0.14
      arr[i3 + 1] = sy + (ty - sy) * morph + wave
      arr[i3 + 2] = sz + (tz - sz) * morph + Math.cos(elapsed + i) * swirl * 0.14
    }
    posAttr.needsUpdate = true

    // Slow graceful orbit around formed particle roundtable
    points.rotation.y = elapsed * 0.22

    if (entering.value) {
      const flyT = Math.min(1, (now - flyInStart) / 480)
      const easeIn = flyT * flyT * flyT
      camera.position.set(0, 3.1 - easeIn * 1.4, 6.2 - easeIn * 4.9)
      camera.fov = 42 + easeIn * 16
      camera.updateProjectionMatrix()
      camera.lookAt(0, 0.15, 0)
    } else {
      const camT = fastForward ? 1 : Math.min(1, elapsed / 1.9)
      const camEase = 1 - Math.pow(1 - camT, 3)
      camera.position.set(
        Math.sin(elapsed * 0.28) * 0.45,
        4.6 - camEase * 1.45,
        9.2 - camEase * 3.0,
      )
      camera.lookAt(0, 0.1, 0)
    }

    renderer.render(scene, camera)
  }
  frameId = requestAnimationFrame(animate)
})

onUnmounted(() => {
  cancelAnimationFrame(frameId)
  timers.forEach((id) => clearTimeout(id))
  resizeObserver?.disconnect()
  if (points) {
    points.geometry.dispose()
    const mat = points.material as THREE.PointsMaterial
    mat.map?.dispose()
    mat.dispose()
  }
  renderer?.dispose()
  renderer?.domElement.remove()
})
</script>

<template>
  <section
    class="intro-overlay"
    :class="{ 'is-entering': entering }"
    aria-label="智晤圆桌开场"
    @click="skipToReady"
  >
    <div ref="canvasHost" class="intro-canvas" aria-hidden="true" />

    <div class="intro-orbit-layer" :class="{ 'is-visible': lineStage >= 1 }" aria-hidden="true">
      <div
        v-for="node in orbitNodes"
        :key="node.role.id"
        class="intro-orbit-chip"
        :style="node.style"
      >
        <img :src="avatarImage(node.role)" :alt="node.name" class="intro-orbit-avatar" />
      </div>
    </div>

    <div class="intro-copy-stage">
      <p class="intro-line" :class="{ 'is-shown': lineStage >= 1 }">你的任何困惑</p>
      <p class="intro-line intro-line-brand" :class="{ 'is-shown': lineStage >= 2 }">
        都可以通过<span class="intro-brand-accent">智晤圆桌</span>
      </p>
      <p class="intro-line" :class="{ 'is-shown': lineStage >= 3 }">得到想要的答案</p>
    </div>

    <div class="intro-action-area" :class="{ 'is-shown': readyToEnter }">
      <button
        type="button"
        class="btn btn-primary intro-enter-btn"
        @click.stop="enterRoundtable"
      >
        <span>进入圆桌</span>
        <AppIcon :icon="ArrowRight" />
      </button>
    </div>
  </section>
</template>
