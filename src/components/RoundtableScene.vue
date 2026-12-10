<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { createSeminarRoom } from './seminar/room'
import roomURL from '../assets/seminar/seminar-room.webp'
import { createWhitePerson, loadWhitePerson, type WhitePersonTemplate } from './seminar/participant'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import {
  finishCinematicFlyIn,
  type CharacterAction,
  type CharacterEmotion,
  type StageCameraMode,
  type StageSpeechBubble,
} from '../services/stageState'
import HighlightText from './HighlightText.vue'

const props = withDefaults(defineProps<{
  roles: RoleSnapshot[]
  sceneKey?: string
  cameraMode?: StageCameraMode
  studentCallout?: boolean
  activeRoleId?: string
  thinkingRoleId?: string
  linkFromRoleId?: string
  linkToRoleId?: string
  roleActions?: Record<string, CharacterAction>
  roleEmotions?: Record<string, CharacterEmotion>
  flyInToken?: number
  speechBubble?: StageSpeechBubble | null
  labelsVisible?: boolean
}>(), {
  sceneKey: 'setup',
  cameraMode: 'overview',
  studentCallout: false,
  roleActions: () => ({}),
  roleEmotions: () => ({}),
  flyInToken: 0,
  speechBubble: null,
  labelsVisible: true,
})

const emit = defineEmits<{
  select: [role: RoleSnapshot]
  bubbleClick: [bubble: StageSpeechBubble]
}>()

const host = ref<HTMLElement>()
const modelLoadError = ref(false)
const introSettled = ref(false)
const flyInActive = ref(false)
const bubbleEl = ref<HTMLElement>()
const thinkingEl = ref<HTMLElement>()
const labelElements = new Map<string, HTMLElement>()
const lineElements = new Map<string, SVGLineElement>()

interface CharacterRig {
  group: THREE.Group
  seatPos: THREE.Vector3
  baseRotY: number
  torso: THREE.Object3D
  head: THREE.Object3D
  leftArm: THREE.Object3D
  rightArm: THREE.Object3D
  leftForearm: THREE.Object3D
  rightForearm: THREE.Object3D
  phase: number
  enteredAt: number
  lookYaw: number
}

const people = new Map<string, CharacterRig>()

interface CameraTween {
  startTime: number
  duration: number
  fromAzimuth: number
  toAzimuth: number
  fromRadius: number
  toRadius: number
  fromY: number
  toY: number
  arcLift: number
  fromTargetY: number
  toTargetY: number
  fromFov: number
  toFov: number
  isIntro: boolean
  isCinematicDive?: boolean
}

let scene: THREE.Scene
let camera: THREE.PerspectiveCamera
let renderer: THREE.WebGLRenderer
let controls: OrbitControls
let peopleGroup: THREE.Group
let resizeObserver: ResizeObserver | undefined
let frameId = 0
let lastFrameTime = performance.now()
let cameraTween: CameraTween | null = null
let pointerStart = { x: 0, y: 0 }

const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
const anchor = new THREE.Vector3()
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

let whitePersonTemplate: WhitePersonTemplate | undefined
let roomPanorama: THREE.Texture
let architecture: ReturnType<typeof createSeminarRoom>
let disposed = false

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function setLabelElement(id: string, element: unknown) {
  if (element instanceof HTMLElement) labelElements.set(id, element)
  else labelElements.delete(id)
}

function setLineElement(id: string, element: unknown) {
  if (element instanceof SVGLineElement) lineElements.set(id, element)
  else lineElements.delete(id)
}

// Separate colour, relief and roughness maps keep the oak grain matte at grazing angles.
function createOakMaps(): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture; roughnessMap: THREE.CanvasTexture } {
  const c = document.createElement('canvas')
  c.width = 1024
  c.height = 1024
  const ctx = c.getContext('2d')!
  const grad = ctx.createLinearGradient(0, 0, 1024, 1024)
  grad.addColorStop(0, '#c7a780')
  grad.addColorStop(0.48, '#bb9870')
  grad.addColorStop(1, '#b4936b')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 1024, 1024)

  const b = document.createElement('canvas')
  b.width = 1024
  b.height = 1024
  const bCtx = b.getContext('2d')!
  bCtx.fillStyle = '#808080'
  bCtx.fillRect(0, 0, 1024, 1024)

  const r = document.createElement('canvas')
  r.width = 1024
  r.height = 1024
  const rCtx = r.getContext('2d')!
  rCtx.fillStyle = '#5a5a5a'
  rCtx.fillRect(0, 0, 1024, 1024)

  for (let i = 0; i < 240; i++) {
    const y = (i / 240) * 1024
    const dark = i % 3 === 0
    ctx.strokeStyle = dark ? 'rgba(28, 16, 8, 0.2)' : 'rgba(168, 128, 92, 0.1)'
    ctx.lineWidth = 1 + (i % 4) * 0.6
    bCtx.strokeStyle = dark ? 'rgba(40, 40, 40, 0.28)' : 'rgba(185, 185, 185, 0.15)'
    bCtx.lineWidth = ctx.lineWidth
    rCtx.strokeStyle = dark ? 'rgba(130, 130, 130, 0.35)' : 'rgba(65, 65, 65, 0.2)'
    rCtx.lineWidth = ctx.lineWidth

    ctx.beginPath()
    bCtx.beginPath()
    rCtx.beginPath()
    ctx.moveTo(0, y)
    bCtx.moveTo(0, y)
    rCtx.moveTo(0, y)
    for (let x = 0; x <= 1024; x += 40) {
      const wave = Math.sin(x * 0.0075 + i * 0.31) * 7 + Math.cos(x * 0.024 - i * 0.11) * 2.2
      ctx.lineTo(x, y + wave)
      bCtx.lineTo(x, y + wave)
      rCtx.lineTo(x, y + wave)
    }
    ctx.stroke()
    bCtx.stroke()
    rCtx.stroke()
  }

  const map = new THREE.CanvasTexture(c)
  map.colorSpace = THREE.SRGBColorSpace
  map.anisotropy = 8
  const bumpMap = new THREE.CanvasTexture(b)
  bumpMap.anisotropy = 8
  const roughnessMap = new THREE.CanvasTexture(r)
  roughnessMap.anisotropy = 8
  return { map, bumpMap, roughnessMap }
}

function createRealisticTable(): THREE.Group {
  const group = new THREE.Group()
  const oak = createOakMaps()
  const topMat = new THREE.MeshPhysicalMaterial({
    map: oak.map,
    bumpMap: oak.bumpMap,
    bumpScale: 0.0012,
    roughnessMap: oak.roughnessMap,
    roughness: 0.42,
    metalness: 0.04,
    clearcoat: 0.16,
    clearcoatRoughness: 0.22,
    envMapIntensity: 1.15,
  })
  const metalBaseMat = new THREE.MeshPhysicalMaterial({
    color: '#6b6863',
    roughness: 0.28,
    metalness: 0.42,
    clearcoat: 0.2,
    envMapIntensity: 1.3,
  })

  // Light oak veneer with a softly bevelled edge.
  const top = new THREE.Mesh(new THREE.CylinderGeometry(0.74, 0.73, 0.038, 72), topMat)
  top.position.y = 0.764
  top.castShadow = true
  top.receiveShadow = true
  group.add(top)

  // Architectural brushed gunmetal tapered pedestal
  const column = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.21, 0.71, 40), metalBaseMat)
  column.position.y = 0.37
  column.castShadow = true
  group.add(column)

  const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.40, 0.43, 0.045, 48), metalBaseMat)
  foot.position.y = 0.022
  foot.receiveShadow = true
  group.add(foot)

  return group
}

// One shared smooth white character, seated at the existing ergonomic chair.
function createPersonAtSeat(role: RoleSnapshot, index: number, total: number): CharacterRig {
  const span = Math.min(Math.PI * 1.57, Math.max(1.5, (total - 1) * 1.38))
  const angle = Math.PI + (total === 1 ? 0 : (0.5 - index / (total - 1)) * span)
  const seatRadius = .975
  const seatPos = new THREE.Vector3(Math.sin(angle) * seatRadius, 0, Math.cos(angle) * seatRadius)
  const baseRotY = Math.atan2(-seatPos.x, 0.22 - seatPos.z)

  const group = new THREE.Group()
  group.position.copy(seatPos)
  group.rotation.y = baseRotY
  group.userData = { roleId: role.id }

  // --- Modern Ergonomic Leather & Brushed Steel Conference Chair ---
  const metalMat = new THREE.MeshStandardMaterial({ color: '#343b41', roughness: 0.3, metalness: 0.78 })
  const leatherMat = new THREE.MeshStandardMaterial({ color: '#485760', roughness: 0.76, metalness: 0 })
  const chair = new THREE.Group()
  chair.position.z = -0.14

  const seat = new THREE.Mesh(new RoundedBoxGeometry(0.56, 0.075, 0.52, 4, 0.03), leatherMat)
  seat.position.y = 0.47
  seat.castShadow = true
  chair.add(seat)

  const backRest = new THREE.Mesh(new RoundedBoxGeometry(0.52, 0.56, 0.065, 4, 0.025), leatherMat)
  backRest.position.set(0, 0.78, -0.23)
  backRest.rotation.x = -0.09
  backRest.castShadow = true
  chair.add(backRest)

  const backShell = new THREE.Mesh(new RoundedBoxGeometry(0.545, 0.585, 0.035, 4, 0.025), metalMat)
  backShell.position.set(0, 0.78, -0.275)
  backShell.rotation.x = -0.09
  backShell.castShadow = true
  chair.add(backShell)
  for (const x of [-0.18, 0.18]) {
    const support = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.34, 12), metalMat)
    support.position.set(x, 0.57, -0.245)
    support.castShadow = true
    chair.add(support)
  }
  const lumbarSeam = new THREE.Mesh(new RoundedBoxGeometry(0.42, 0.008, 0.006, 2, 0.003), metalMat)
  lumbarSeam.position.set(0, 0.73, -0.19)
  chair.add(lumbarSeam)
  for (const side of [-1, 1]) {
    const armPost = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.014, 0.21, 12), metalMat)
    armPost.position.set(side * 0.28, 0.575, 0.015)
    chair.add(armPost)
    const armPad = new THREE.Mesh(new RoundedBoxGeometry(0.065, 0.038, 0.32, 3, 0.016), leatherMat)
    armPad.position.set(side * 0.28, 0.69, 0.035)
    armPad.castShadow = true
    chair.add(armPad)
  }
  const underSeat = new THREE.Mesh(new RoundedBoxGeometry(0.46, 0.034, 0.41, 3, 0.014), metalMat)
  underSeat.position.y = 0.418
  chair.add(underSeat)

  for (const [lx, lz] of [[-0.22, -0.2], [0.22, -0.2], [-0.22, 0.2], [0.22, 0.2]]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.012, 0.46, 10), metalMat)
    leg.position.set(lx, 0.23, lz)
    leg.castShadow = true
    chair.add(leg)
  }
  group.add(chair)

  const body = createWhitePerson(whitePersonTemplate!)
  group.add(body.object)

  // --- Photorealistic Tabletop Props (Brushed Aluminum Laptop / Hardcover Notebook + Real Glass Tumbler) ---
  if (role.type === 'teacher' && index % 2 === 0) {
    const laptopBase = new THREE.Mesh(
      new RoundedBoxGeometry(0.32, 0.01, 0.22, 2, 0.003),
      new THREE.MeshStandardMaterial({ color: '#c8cdd4', metalness: 0.84, roughness: 0.24 }),
    )
    laptopBase.position.set(-0.04, 0.788, 0.47)
    laptopBase.castShadow = true
    group.add(laptopBase)

    const laptopLid = new THREE.Mesh(
      new RoundedBoxGeometry(0.32, 0.21, 0.008, 2, 0.003),
      new THREE.MeshStandardMaterial({ color: '#bfc5cd', metalness: 0.86, roughness: 0.22 }),
    )
    laptopLid.position.set(-0.04, 0.892, 0.58)
    laptopLid.rotation.x = -0.22
    laptopLid.castShadow = true
    group.add(laptopLid)
  } else {
    const notebook = new THREE.Mesh(
      new RoundedBoxGeometry(0.28, 0.016, 0.2, 2, 0.004),
      new THREE.MeshStandardMaterial({ color: '#f3f1ec', roughness: 0.78 }),
    )
    notebook.position.set(-0.04, 0.791, 0.46)
    notebook.rotation.y = 0.06
    notebook.receiveShadow = true
    group.add(notebook)

    const pen = new THREE.Mesh(
      new THREE.CylinderGeometry(0.006, 0.006, 0.16, 8),
      new THREE.MeshStandardMaterial({ color: '#2b2f36', metalness: 0.78, roughness: 0.2 }),
    )
    pen.rotation.z = Math.PI / 2
    pen.rotation.y = 0.32
    pen.position.set(0.015, 0.805, 0.46)
    group.add(pen)
  }

  // Physical refractive water glass + ceramic cup
  const glassCup = new THREE.Mesh(
    new THREE.CylinderGeometry(0.036, 0.031, 0.092, 24),
    new THREE.MeshPhysicalMaterial({
      color: '#f4f9ff',
      roughness: 0.06,
      metalness: 0.0,
      transmission: 0.88,
      ior: 1.48,
      thickness: 0.04,
      envMapIntensity: 1.4,
    }),
  )
  glassCup.position.set(0.22, 0.829, 0.49)
  group.add(glassCup)

  return {
    group,
    seatPos,
    baseRotY,
    ...body,
    phase: index * 1.45,
    enteredAt: performance.now(),
    lookYaw: 0,
  }
}

function disposeObject(root: THREE.Object3D, preserveSharedPerson = true) {
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      if (preserveSharedPerson && obj.userData.sharedWhitePerson) return
      obj.geometry.dispose()
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
      for (const material of mats) {
        if (material instanceof THREE.MeshStandardMaterial) {
          for (const texture of [material.map, material.bumpMap, material.roughnessMap]) {
            texture?.dispose()
          }
        }
        material.dispose()
      }
    }
  })
}

function rebuildPeople() {
  if (!peopleGroup || !whitePersonTemplate) return
  for (const entry of people.values()) {
    disposeObject(entry.group)
    peopleGroup.remove(entry.group)
  }
  people.clear()

  props.roles.forEach((role, index) => {
    const rig = createPersonAtSeat(role, index, props.roles.length)
    peopleGroup.add(rig.group)
    people.set(role.id, rig)
  })
}

function currentAzimuth() {
  return Math.atan2(camera.position.x, camera.position.z)
}

function cameraPresetForMode(mode: StageCameraMode) {
  const aspect = camera?.aspect || 0.5
  const fov = 46
  const halfWidth = mode === 'student-third-person' ? .78 : 1.10
  const radius = Math.max(3.25, halfWidth / (Math.tan(THREE.MathUtils.degToRad(fov / 2)) * aspect) + 0.25)
  if (mode === 'student-third-person') {
    return { azimuth: -0.28, radius, y: 1.49, targetY: 1.04, fov }
  }
  return { azimuth: 0, radius, y: 1.49, targetY: 1.02, fov }
}

function startCameraTransition(duration = 1050, isIntro = false) {
  if (!camera || !controls) return
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    camera.position.set(Math.sin(target.azimuth) * target.radius, target.y, Math.cos(target.azimuth) * target.radius)
    controls.target.set(0, target.targetY, 0)
    camera.fov = target.fov
    camera.updateProjectionMatrix()
    controls.update()
    introSettled.value = true
    finishCinematicFlyIn()
    return
  }

  const fromAz = currentAzimuth()
  const fromRad = Math.hypot(camera.position.x, camera.position.z)
  let deltaAz = target.azimuth - fromAz
  while (deltaAz > Math.PI) deltaAz -= Math.PI * 2
  while (deltaAz < -Math.PI) deltaAz += Math.PI * 2

  cameraTween = {
    startTime: performance.now(),
    duration,
    fromAzimuth: fromAz,
    toAzimuth: fromAz + deltaAz,
    fromRadius: fromRad,
    toRadius: target.radius,
    fromY: camera.position.y,
    toY: target.y,
    arcLift: isIntro ? 0.45 : 0.14,
    fromTargetY: controls.target.y,
    toTargetY: target.targetY,
    fromFov: camera.fov,
    toFov: target.fov,
    isIntro,
  }
  controls.enabled = false
}

// Bold immersive spiral dive fly-in; UI cards & bottom nav reveal smoothly once camera arrives
function startCinematicFlyIn() {
  if (!camera || !controls) return
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    startCameraTransition(240, false)
    finishCinematicFlyIn()
    return
  }
  introSettled.value = false
  flyInActive.value = true
  const startAz = target.azimuth - 2.05
  camera.position.set(Math.sin(startAz) * 14.2, 7.8, Math.cos(startAz) * 14.2)
  controls.target.set(0, 1.5, 0)
  camera.fov = 72
  camera.updateProjectionMatrix()
  camera.lookAt(controls.target)

  cameraTween = {
    startTime: performance.now(),
    duration: 2100,
    fromAzimuth: startAz,
    toAzimuth: target.azimuth,
    fromRadius: 14.2,
    toRadius: target.radius,
    fromY: 7.8,
    toY: target.y,
    arcLift: -1.1,
    fromTargetY: 1.5,
    toTargetY: target.targetY,
    fromFov: 72,
    toFov: target.fov,
    isIntro: true,
    isCinematicDive: true,
  }
  controls.enabled = false
}

function updateLabels() {
  if (!host.value || !camera) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  if (!width || !height) return

  interface PlacedLabel {
    roleId: string
    headX: number
    headY: number
    x: number
    y: number
    hidden: boolean
  }

  const placed: PlacedLabel[] = []
  for (const role of props.roles) {
    const rig = people.get(role.id)
    if (!rig) continue
    rig.head.localToWorld(anchor.set(0, 0.17, 0))
    anchor.project(camera)
    const headX = (anchor.x * 0.5 + 0.5) * width
    const headY = (-anchor.y * 0.5 + 0.5) * height
    const hidden = anchor.z > 1 || anchor.z < -1
    const y = Math.max(46, Math.min(height - 96, headY - 32))
    const x = Math.max(66, Math.min(width - 66, headX))
    placed.push({ roleId: role.id, headX, headY, x, y, hidden })
  }

  placed.sort((a, b) => a.y - b.y)
  for (let i = 1; i < placed.length; i++) {
    const prev = placed[i - 1]
    const curr = placed[i]
    if (Math.abs(curr.x - prev.x) < 92 && curr.y - prev.y < 32) {
      curr.y = Math.min(height - 96, prev.y + 34)
    }
  }

  for (const item of placed) {
    const label = labelElements.get(item.roleId)
    const line = lineElements.get(item.roleId)
    if (!label || !line) continue
    label.style.left = `${item.x}px`
    label.style.top = `${item.y}px`
    label.style.visibility = item.hidden ? 'hidden' : 'visible'
    line.setAttribute('x1', `${item.headX}`)
    line.setAttribute('y1', `${item.headY - 2}`)
    line.setAttribute('x2', `${item.x}`)
    line.setAttribute('y2', `${item.y + 2}`)
    line.style.visibility = item.hidden ? 'hidden' : 'visible'
  }

  if (bubbleEl.value && props.speechBubble) {
    const speaker = placed.find((p) => p.roleId === props.speechBubble?.roleId)
    if (speaker && !speaker.hidden && props.labelsVisible) {
      const bubbleWidth = Math.min(228, width - 28)
      const preferRight = speaker.headX < width * 0.56
      const rawLeft = preferRight ? speaker.headX + 18 : speaker.headX - bubbleWidth - 18
      const clampedLeft = Math.min(width - bubbleWidth - 14, Math.max(14, rawLeft))
      const highestHead = Math.min(...placed.filter(person => !person.hidden).map(person => person.headY))
      const clampedTop = Math.max(66, highestHead - bubbleEl.value.offsetHeight - 56)
      bubbleEl.value.style.left = `${clampedLeft}px`
      bubbleEl.value.style.top = `${clampedTop}px`
      bubbleEl.value.style.visibility = 'visible'
      bubbleEl.value.dataset.side = preferRight ? 'right' : 'left'
    } else {
      bubbleEl.value.style.visibility = 'hidden'
    }
  }

  if (thinkingEl.value && props.thinkingRoleId) {
    const thinker = placed.find((p) => p.roleId === props.thinkingRoleId)
    if (thinker && !thinker.hidden && props.labelsVisible) {
      const preferRight = thinker.headX < width * 0.62
      const rawLeft = preferRight ? thinker.headX + 26 : thinker.headX - 26
      thinkingEl.value.style.left = `${Math.min(width - 26, Math.max(26, rawLeft))}px`
      thinkingEl.value.style.top = `${Math.max(54, thinker.headY - 12)}px`
      thinkingEl.value.dataset.side = preferRight ? 'right' : 'left'
      thinkingEl.value.style.visibility = 'visible'
    } else {
      thinkingEl.value.style.visibility = 'hidden'
    }
  }
}

function resolveAction(roleId: string, rig: CharacterRig, now: number): CharacterAction {
  const explicit = props.roleActions[roleId]
  if (explicit) return explicit
  if (props.thinkingRoleId === roleId) return 'thinking'
  if (props.activeRoleId === roleId) return 'speaking'
  if (props.linkToRoleId === roleId && props.activeRoleId && props.activeRoleId !== roleId) return 'nodding'
  if (now - rig.enteredAt < 1700) return 'greeting'
  return 'idle'
}

function animate(time: number) {
  frameId = requestAnimationFrame(animate)

  if (cameraTween) {
    const raw = Math.min(1, (time - cameraTween.startTime) / cameraTween.duration)
    const eased = cameraTween.isCinematicDive
      ? (raw < 0.5 ? 4 * raw * raw * raw : 1 - Math.pow(-2 * raw + 2, 3) / 2)
      : 1 - Math.pow(1 - raw, 4.2)
    const az = cameraTween.fromAzimuth + (cameraTween.toAzimuth - cameraTween.fromAzimuth) * eased
    const rad = cameraTween.fromRadius + (cameraTween.toRadius - cameraTween.fromRadius) * eased
    const y = cameraTween.fromY + (cameraTween.toY - cameraTween.fromY) * eased + Math.sin(raw * Math.PI) * cameraTween.arcLift
    const targetY = cameraTween.fromTargetY + (cameraTween.toTargetY - cameraTween.fromTargetY) * eased
    const fov = cameraTween.fromFov + (cameraTween.toFov - cameraTween.fromFov) * eased

    camera.position.set(Math.sin(az) * rad, y, Math.cos(az) * rad)
    controls.target.set(0, targetY, 0)
    if (Math.abs(camera.fov - fov) > 0.02) {
      camera.fov = fov
      camera.updateProjectionMatrix()
    }
    camera.lookAt(controls.target)

    if (cameraTween.isIntro && raw >= 0.86 && !introSettled.value) {
      introSettled.value = true
    }
    if (cameraTween.isCinematicDive && raw >= 0.94) {
      finishCinematicFlyIn()
    }
    if (raw >= 1) {
      introSettled.value = true
      flyInActive.value = false
      finishCinematicFlyIn()
      cameraTween = null
      controls.enabled = true
      controls.update()
    }
  } else {
    controls.update()
  }

  const tSec = time * 0.001
  const delta = Math.min(0.05, Math.max(0.001, (time - lastFrameTime) * 0.001))
  lastFrameTime = time
  for (const [roleId, rig] of people) {
    const action = resolveAction(roleId, rig, time)
    const emotion = props.roleEmotions[roleId] ?? 'neutral'
    const p = tSec + rig.phase

    // restrained conversational eye contact, without twisting the shoulders
    let targetYaw = 0
    const partnerId = props.activeRoleId && props.activeRoleId !== roleId
      ? props.activeRoleId
      : (props.linkFromRoleId === roleId ? props.linkToRoleId : undefined)
    if (partnerId) {
      const partner = people.get(partnerId)
      if (partner) {
        const worldAngle = Math.atan2(partner.seatPos.x - rig.seatPos.x, partner.seatPos.z - rig.seatPos.z)
        let rel = worldAngle - rig.baseRotY
        while (rel > Math.PI) rel -= Math.PI * 2
        while (rel < -Math.PI) rel += Math.PI * 2
        targetYaw = THREE.MathUtils.clamp(rel, -0.30, 0.30)
      }
    }
    rig.lookYaw = THREE.MathUtils.damp(rig.lookYaw, targetYaw, 2.4, delta)

    let torsoPitch = 0.002 + Math.sin(p * 1.1) * 0.0015
    let headPitch = Math.sin(p * 0.8) * 0.006
    let headRoll = Math.sin(p * 0.55) * 0.003
    let leftElbow = 0
    let rightElbow = 0

    if (action === 'speaking') {
      torsoPitch = 0.004 + Math.sin(p * 1.4) * 0.002
      headPitch = 0.006 + Math.sin(p * 2.1) * 0.012
      headRoll = Math.sin(p * 1.3) * 0.005
      leftElbow = -0.018 + Math.sin(p * 1.8) * 0.018
      rightElbow = -0.022 + Math.cos(p * 1.6) * 0.016
    } else if (action === 'thinking') {
      headPitch = 0.065 + Math.sin(p * 0.8) * 0.005
      headRoll = 0.032
      rightElbow = -0.025
    } else if (action === 'nodding') {
      headPitch = 0.015 + Math.sin(p * 2.5) * 0.024
    } else if (action === 'raising_hand') {
      headPitch = 0.022
      rightElbow = -0.045
    } else if (action === 'writing') {
      headPitch = 0.09
      rightElbow = -0.018 + Math.sin(p * 3.4) * 0.009
    } else if (action === 'greeting') {
      headPitch = 0.028 + Math.sin(p * 1.4) * 0.008
      rightElbow = -0.028 + Math.sin(p * 1.8) * 0.012
    } else if (action === 'celebrating') {
      headPitch = 0.012 + Math.sin(p * 1.8) * 0.015
    }

    const emotionPitch = emotion === 'curious' ? -0.008 : emotion === 'inspired' ? -0.012 : 0
    rig.torso.rotation.x = THREE.MathUtils.damp(rig.torso.rotation.x, torsoPitch, 4, delta)
    rig.torso.rotation.y = THREE.MathUtils.damp(rig.torso.rotation.y, rig.lookYaw * 0.12, 3, delta)
    rig.head.rotation.x = THREE.MathUtils.damp(rig.head.rotation.x, headPitch + emotionPitch, 4, delta)
    rig.head.rotation.y = THREE.MathUtils.damp(rig.head.rotation.y, rig.lookYaw * 0.85, 3.5, delta)
    rig.head.rotation.z = THREE.MathUtils.damp(rig.head.rotation.z, headRoll, 3.5, delta)
    rig.leftForearm.rotation.x = THREE.MathUtils.damp(rig.leftForearm.rotation.x, leftElbow, 4.5, delta)
    rig.rightForearm.rotation.x = THREE.MathUtils.damp(rig.rightForearm.rotation.x, rightElbow, 4.5, delta)
  }

  architecture.partition.visible = !flyInActive.value
  architecture.ceiling.visible = !flyInActive.value || camera.position.y < 2.9
  renderer.render(scene, camera)
  updateLabels()
}

function handleResize() {
  if (!host.value || !renderer || !camera) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  if (!width || !height) return
  camera.aspect = width / height
  camera.updateProjectionMatrix()
  renderer.setSize(width, height)
}

function onPointerDown(event: PointerEvent) {
  pointerStart = { x: event.clientX, y: event.clientY }
}

function onPointerMove(event: PointerEvent) {
  if (!host.value || !renderer || !camera) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, camera)
  const hits = raycaster.intersectObjects(peopleGroup.children, true)
  renderer.domElement.style.cursor = hits.length > 0 ? 'pointer' : 'grab'
}

function onPointerUp(event: PointerEvent) {
  if (Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 8) return
  if (!renderer || !camera) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, camera)
  const hits = raycaster.intersectObjects(peopleGroup.children, true)
  if (!hits.length) return
  let node: THREE.Object3D | null = hits[0].object
  while (node && !node.userData?.roleId) node = node.parent
  const roleId = node?.userData?.roleId as string | undefined
  const role = props.roles.find((r) => r.id === roleId)
  if (role) emit('select', role)
}

onMounted(async () => {
  if (!host.value) return
  const width = host.value.clientWidth || 390
  const height = host.value.clientHeight || 844

  scene = new THREE.Scene()
  const loader = new THREE.TextureLoader()
  roomPanorama = loader.load(roomURL)
  roomPanorama.colorSpace = THREE.SRGBColorSpace
  roomPanorama.mapping = THREE.EquirectangularReflectionMapping
  scene.background = roomPanorama
  scene.backgroundRotation.y = 0.77
  scene.environment = roomPanorama
  scene.environmentRotation.copy(scene.backgroundRotation)
  scene.environmentIntensity = .42

  camera = new THREE.PerspectiveCamera(46, width / height, 0.04, 60)
  const preset = cameraPresetForMode(props.cameraMode)
  camera.position.set(Math.sin(preset.azimuth) * preset.radius, preset.y, Math.cos(preset.azimuth) * preset.radius)

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
  renderer.setSize(width, height)
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFShadowMap
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 0.88
  host.value.appendChild(renderer.domElement)

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.enablePan = false
  controls.zoomSpeed = 0.65
  controls.minDistance = 3.25
  controls.maxDistance = 7.4
  controls.minPolarAngle = 1.32
  controls.maxPolarAngle = Math.PI / 2 - 0.15
  controls.minAzimuthAngle = -1.15
  controls.maxAzimuthAngle = 1.15
  controls.target.set(0, preset.targetY, 0)
  controls.update()

  // Natural Architectural Daylight Studio Lighting
  const hemi = new THREE.HemisphereLight('#eef4fc', '#c6b9a8', 0.85)
  scene.add(hemi)

  const windowSun = new THREE.DirectionalLight('#fff8ee', 1.75)
  windowSun.position.set(-5.4, 8.2, 4.4)
  windowSun.castShadow = true
  windowSun.shadow.mapSize.set(1024, 1024)
  windowSun.shadow.radius = 3
  windowSun.shadow.camera.near = 1
  windowSun.shadow.camera.far = 24
  windowSun.shadow.camera.left = -6
  windowSun.shadow.camera.right = 6
  windowSun.shadow.camera.top = 6
  windowSun.shadow.camera.bottom = -6
  windowSun.shadow.bias = -0.0005
  scene.add(windowSun)

  const coolFill = new THREE.DirectionalLight('#d7e6f7', 0.62)
  coolFill.position.set(5.2, 4.8, -5.0)
  scene.add(coolFill)

  const tableBounce = new THREE.PointLight('#fff8ee', 0.42, 7.0)
  tableBounce.position.set(0, 1.8, 0)
  scene.add(tableBounce)

  architecture = createSeminarRoom(roomPanorama)
  scene.add(architecture.room)
  scene.add(createRealisticTable())

  peopleGroup = new THREE.Group()
  scene.add(peopleGroup)

  renderer.domElement.addEventListener('pointerdown', onPointerDown)
  renderer.domElement.addEventListener('pointerup', onPointerUp)
  renderer.domElement.addEventListener('pointermove', onPointerMove)

  resizeObserver = new ResizeObserver(handleResize)
  resizeObserver.observe(host.value)

  if (props.flyInToken > 0) {
    startCinematicFlyIn()
  } else {
    introSettled.value = true
  }

  frameId = requestAnimationFrame(animate)

  try {
    whitePersonTemplate = await loadWhitePerson()
    if (disposed) return
    rebuildPeople()
  } catch (error) {
    if (!disposed) {
      modelLoadError.value = true
      console.error('统一白色人物模型加载失败', error)
    }
  }
})

watch(() => props.roles, () => {
  rebuildPeople()
  nextTick(updateLabels)
}, { deep: true })

watch(() => [props.cameraMode, props.sceneKey], () => {
  if (flyInActive.value && cameraTween?.isCinematicDive) {
    const target = cameraPresetForMode(props.cameraMode)
    cameraTween.toAzimuth = target.azimuth
    cameraTween.toRadius = target.radius
    cameraTween.toY = target.y
    cameraTween.toTargetY = target.targetY
    cameraTween.toFov = target.fov
    return
  }
  startCameraTransition(920, false)
})

watch(() => props.flyInToken, (val, prev) => {
  if (val && val !== prev) {
    startCinematicFlyIn()
  }
})

onUnmounted(() => {
  disposed = true
  cancelAnimationFrame(frameId)
  resizeObserver?.disconnect()
  controls?.dispose()
  finishCinematicFlyIn()
  if (renderer) {
    renderer.domElement.removeEventListener('pointerdown', onPointerDown)
    renderer.domElement.removeEventListener('pointerup', onPointerUp)
    renderer.domElement.removeEventListener('pointermove', onPointerMove)
    disposeObject(scene, false)
    if (whitePersonTemplate) disposeObject(whitePersonTemplate.object, false)
    roomPanorama.dispose()
    renderer.dispose()
    renderer.domElement.remove()
  }
  people.clear()
  labelElements.clear()
  lineElements.clear()
})
</script>

<template>
  <div ref="host" class="roundtable-scene" :class="{ 'is-flyin-active': flyInActive }" role="region" aria-label="三维师生圆桌">
    <div v-if="modelLoadError" class="roundtable-model-error" role="status">人物暂时无法显示，请刷新重试</div>
    <div v-if="flyInActive" class="cinematic-flyin-vignette" aria-hidden="true" />
    <svg class="roundtable-connectors" :class="{ 'is-settled': introSettled }" aria-hidden="true">
      <line v-for="role in roles" :key="role.id" :ref="(element) => setLineElement(role.id, element)" />
    </svg>
    <div v-show="labelsVisible" class="roundtable-labels" :class="{ 'is-settled': introSettled }" :inert="!labelsVisible">
      <button
        v-for="role in roles"
        :key="role.id"
        :ref="(element) => setLabelElement(role.id, element)"
        type="button"
        class="roundtable-person-label"
        :class="{ 'is-speaking': activeRoleId === role.id }"
        :aria-label="`查看或编辑${role.name}`"
        @click="emit('select', role)"
      >
        <img v-if="avatarImage(role)" class="avatar-img avatar-xs" :src="avatarImage(role)" :alt="role.name" />
        <span v-else class="avatar-circle avatar-xs avatar-teacher-a" aria-hidden="true">{{ role.name.slice(0, 1) }}</span>
        <span class="roundtable-person-name">{{ shortRoleName(role.name) }}</span>
      </button>

      <div
        v-if="thinkingRoleId"
        ref="thinkingEl"
        class="roundtable-thinking-bubbles"
        aria-label="正在思考"
      >
        <span class="thought-bubble thought-bubble-1" />
        <span class="thought-bubble thought-bubble-2" />
        <span class="thought-bubble thought-bubble-3" />
      </div>

      <Transition name="bubble-pop">
        <button
          v-if="speechBubble"
          :key="speechBubble.turnId"
          ref="bubbleEl"
          type="button"
          class="roundtable-speech-bubble liquid-glass"
          @click="emit('bubbleClick', speechBubble)"
        >
          <span class="rt-bubble-head">
            <span class="rt-bubble-name">{{ shortRoleName(speechBubble.roleName) }}</span>
            <span class="rt-bubble-seq">第 {{ speechBubble.seq }} 轮</span>
          </span>
          <span class="rt-bubble-text"><HighlightText :text="speechBubble.text" /></span>
        </button>
      </Transition>
    </div>
  </div>
</template>
