<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { ArrowRight, FileText, Stop, VolumeHigh } from 'reicon-vue'
import roomURL from '../assets/seminar/seminar-room.webp'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import { getActionBadge, getRoleTheme, type RoleThemeProfile } from '../services/roleTheme'
import {
  finishCinematicFlyIn,
  type CharacterAction,
  type CharacterEmotion,
  type StageCameraMode,
  type StageSpeechBubble,
} from '../services/stageState'
import { isDarkTheme } from '../services/theme'
import { toggleSpeak, ttsState } from '../services/tts'
import AppIcon from './AppIcon.vue'
import HighlightText from './HighlightText.vue'
import { createWhitePerson, loadWhitePerson, type WhitePersonTemplate } from './seminar/participant'
import { createSeminarRoom } from './seminar/room'
import '../styles/interview-stage.css'

const props = withDefaults(defineProps<{
  roles: RoleSnapshot[]
  sceneKey?: string
  cameraMode?: StageCameraMode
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
  roleActions: () => ({}),
  roleEmotions: () => ({}),
  flyInToken: 0,
  speechBubble: null,
  labelsVisible: true,
})

const emit = defineEmits<{
  select: [role: RoleSnapshot]
  bubbleClick: [bubble: StageSpeechBubble]
  bubbleEvidenceClick: [bubble: StageSpeechBubble, event: MouseEvent]
}>()

const host = ref<HTMLElement>()
const modelLoadError = ref(false)
const webglFallback = ref(false)
const introSettled = ref(false)
const flyInActive = ref(false)
const bubbleEl = ref<HTMLElement>()
const bubbleConnectorEl = ref<SVGLineElement>()
const thinkingEl = ref<HTMLElement>()
const labelElements = new Map<string, HTMLElement>()
const lineElements = new Map<string, SVGLineElement>()

function canCreateWebGLContext(): boolean {
  if (typeof document === 'undefined') return false
  try {
    const probe = document.createElement('canvas')
    const gl = probe.getContext('webgl2', { failIfMajorPerformanceCaveat: false })
      || probe.getContext('webgl', { failIfMajorPerformanceCaveat: false })
    if (!gl) return false
    const lose = (gl as WebGLRenderingContext).getExtension('WEBGL_lose_context')
    lose?.loseContext()
    return true
  } catch {
    return false
  }
}

interface FallbackSeatLayout {
  role: RoleSnapshot
  theme: RoleThemeProfile
  shortName: string
  stance: string
  xPct: number
  yPct: number
  svgX: number
  svgY: number
}

const fallbackSeats = computed<FallbackSeatLayout[]>(() => {
  const list = props.roles
  const total = list.length
  if (!total) return []
  const cx = 250
  const cy = 206
  const rx = 148
  const ry = 112

  const makeSeat = (role: RoleSnapshot, svgX: number, svgY: number): FallbackSeatLayout => ({
    role,
    theme: themeForRole(role),
    shortName: shortRoleName(role.name),
    stance: shortStanceLabel(role),
    xPct: Number(((svgX / 500) * 100).toFixed(2)),
    yPct: Number(((svgY / 400) * 100).toFixed(2)),
    svgX,
    svgY,
  })

  if (total === 1) {
    return [makeSeat(list[0], cx, 108)]
  }

  const students = list.filter((r) => r.type === 'student')
  const teachers = list.filter((r) => r.type !== 'student')
  const seats: FallbackSeatLayout[] = []

  // Seat mentors across the upper-to-side arc facing the student with generous collision-free spacing
  const tCount = teachers.length
  const teacherAnglesDeg: Record<number, number[]> = {
    1: [-90],
    2: [-132, -48],
    3: [-164, -90, -16],
    4: [-174, -125, -55, -6],
    5: [-176, -138, -90, -42, -4],
  }
  const presetDeg = teacherAnglesDeg[tCount]
  teachers.forEach((role, idx) => {
    const deg = presetDeg
      ? presetDeg[idx]
      : (-176 + (tCount <= 1 ? 86 : (idx / (tCount - 1)) * 172))
    const rad = (deg * Math.PI) / 180
    const svgX = Math.round(cx + Math.cos(rad) * rx)
    const svgY = Math.round(cy + Math.sin(rad) * ry)
    seats.push(makeSeat(role, svgX, svgY))
  })

  // Seat student at the near edge of the seminar table (POV position facing the mentors)
  students.forEach((role, idx) => {
    const offset = students.length > 1 ? (idx - (students.length - 1) / 2) * 140 : 0
    seats.push(makeSeat(role, Math.round(cx + offset), 326))
  })

  return seats
})

const fallbackActiveSeat = computed(() => {
  const activeId = ttsState.speakingRoleId ?? props.activeRoleId ?? props.thinkingRoleId
  if (!activeId) return null
  return fallbackSeats.value.find((s) => s.role.id === activeId) ?? null
})

const fallbackDialogueArc = computed(() => {
  if (!props.linkFromRoleId || !props.linkToRoleId || props.linkFromRoleId === props.linkToRoleId) return null
  if (props.cameraMode === 'student-third-person' || props.cameraMode === 'setup-invite') return null
  const from = fallbackSeats.value.find((s) => s.role.id === props.linkFromRoleId)
  const to = fallbackSeats.value.find((s) => s.role.id === props.linkToRoleId)
  if (!from || !to) return null
  const sx = Math.round(250 + (from.svgX - 250) * 0.58)
  const sy = Math.round(206 + (from.svgY - 206) * 0.58)
  const ex = Math.round(250 + (to.svgX - 250) * 0.58)
  const ey = Math.round(206 + (to.svgY - 206) * 0.58)
  const mx = Math.round((sx + ex) * 0.5)
  const my = Math.round(Math.min(sy, ey) - 24)
  return {
    path: `M ${sx} ${sy} Q ${mx} ${my} ${ex} ${ey}`,
    color: to.theme.accent,
  }
})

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
  roleMaterials: THREE.MeshStandardMaterial[]
  accentHex: string
  accentColor: THREE.Color
  floorRingMat: THREE.MeshBasicMaterial
  nameplateStripMat: THREE.MeshStandardMaterial
  phase: number
  enteredAt: number
  lookYaw: number
}

const people = new Map<string, CharacterRig>()

interface CameraPreset {
  azimuth: number
  radius: number
  y: number
  targetX: number
  targetY: number
  targetZ: number
  fov: number
}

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
  fromTargetX: number
  toTargetX: number
  fromTargetY: number
  toTargetY: number
  fromTargetZ: number
  toTargetZ: number
  fromFov: number
  toFov: number
  isIntro: boolean
  isCinematicDive?: boolean
  shuttleCurve?: THREE.CatmullRomCurve3
}

let scene: THREE.Scene
let camera: THREE.PerspectiveCamera
let renderer: THREE.WebGLRenderer
let controls: OrbitControls
let peopleGroup: THREE.Group
let hemiLight: THREE.HemisphereLight | null = null
let windowSunLight: THREE.DirectionalLight | null = null
let coolFillLight: THREE.DirectionalLight | null = null
let tableBounceLight: THREE.PointLight | null = null
let resizeObserver: ResizeObserver | undefined
let frameId = 0
let lastFrameTime = performance.now()
let cameraTween: CameraTween | null = null
let pointerStart = { x: 0, y: 0 }
let isUserDragging = false
let userOrbitCooldownUntil = 0
let settledTarget = new THREE.Vector3(0, 1.02, 0)
let hasSettledTarget = false

// 3D Shuttle Depth Motes & Inter-Character Dialogue Visuals
let softGlowTexture: THREE.CanvasTexture | null = null
let haloTexture: THREE.CanvasTexture | null = null
let shuttleMotes: THREE.Points | null = null
let shuttleMotePositions: Float32Array | null = null
let speakerHalo: THREE.Mesh | null = null
let speakerHaloMat: THREE.MeshBasicMaterial | null = null
let speakerHaloPos = new THREE.Vector3(0, 0.785, -0.42)
let speakerHaloOpacity = 0
const speakerHaloTargetColor = new THREE.Color('#0071e3')

let dialogueArcMesh: THREE.Mesh | null = null
let dialogueArcMat: THREE.MeshBasicMaterial | null = null
let dialogueArcBead: THREE.Sprite | null = null
let dialogueArcBeadMat: THREE.SpriteMaterial | null = null
let dialogueArcCurve: THREE.QuadraticBezierCurve3 | null = null
let dialogueArcStartTime = 0
let activeDialogueKey = ''

const shuttleSamplePos = new THREE.Vector3()
const arcBeadPos = new THREE.Vector3()

const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
const anchor = new THREE.Vector3()
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')
const darkNightBg = new THREE.Color('#0b1322')

let whitePersonTemplate: WhitePersonTemplate | undefined
let roomPanorama: THREE.Texture
let architecture: ReturnType<typeof createSeminarRoom>
let disposed = false

function shortRoleName(name: string) {
  return name.split('·')[0]?.trim() || name
}

function themeForRole(role: RoleSnapshot): RoleThemeProfile {
  return getRoleTheme(role.id, role.name, role.expertise)
}

function shortStanceLabel(role: RoleSnapshot): string {
  const theme = themeForRole(role)
  return theme.stanceTag.replace(/派$/, '')
}

function roleLabelStyle(role: RoleSnapshot) {
  const theme = themeForRole(role)
  return {
    '--role-accent': theme.accent,
    '--role-soft': isDarkTheme.value ? theme.darkSoftBg : theme.softBg,
    '--role-border': theme.border,
  }
}

const bubbleTheme = computed(() => {
  const b = props.speechBubble
  if (!b) return null
  return getRoleTheme(b.roleId, b.roleName, b.expertise)
})

const bubbleActionBadge = computed(() => {
  const b = props.speechBubble
  if (!b || !b.action) return null
  return getActionBadge(b.action, Boolean(b.isSupplement))
})

const isBubbleSpeaking = computed(() => {
  const b = props.speechBubble
  return Boolean(b && ttsState.speakingKey === `turn:${b.turnId}`)
})

function toggleBubbleTts() {
  const b = props.speechBubble
  if (!b) return
  toggleSpeak(`turn:${b.turnId}`, b.text, b.roleId, b.roleName)
}

function setLabelElement(id: string, element: unknown) {
  if (element instanceof HTMLElement) labelElements.set(id, element)
  else labelElements.delete(id)
}

function setLineElement(id: string, element: unknown) {
  if (element instanceof SVGLineElement) lineElements.set(id, element)
  else lineElements.delete(id)
}

function applySceneTheme(dark: boolean) {
  if (!scene || !renderer) return
  if (architecture?.partition) {
    architecture.partition.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.material instanceof THREE.MeshBasicMaterial && obj.material.map === roomPanorama) {
        obj.material.color.set(dark ? '#2b3c5a' : '#ffffff')
      }
    })
  }
  if (dark) {
    scene.background = darkNightBg
    scene.environmentIntensity = 0.2
    renderer.toneMappingExposure = 0.62
    hemiLight?.color.set('#466794')
    hemiLight?.groundColor.set('#141c2b')
    if (hemiLight) hemiLight.intensity = 0.72
    windowSunLight?.color.set('#9ec6ff')
    if (windowSunLight) windowSunLight.intensity = 0.54
    coolFillLight?.color.set('#4674b8')
    if (coolFillLight) coolFillLight.intensity = 0.5
    tableBounceLight?.color.set('#ffe4be')
    if (tableBounceLight) tableBounceLight.intensity = 1.5
  } else {
    scene.background = roomPanorama
    scene.environmentIntensity = 0.42
    renderer.toneMappingExposure = 0.88
    hemiLight?.color.set('#eef4fc')
    hemiLight?.groundColor.set('#c6b9a8')
    if (hemiLight) hemiLight.intensity = 0.85
    windowSunLight?.color.set('#fff8ee')
    if (windowSunLight) windowSunLight.intensity = 1.75
    coolFillLight?.color.set('#d7e6f7')
    if (coolFillLight) coolFillLight.intensity = 0.62
    tableBounceLight?.color.set('#fff8ee')
    if (tableBounceLight) tableBounceLight.intensity = 0.42
  }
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

  const top = new THREE.Mesh(new THREE.CylinderGeometry(0.74, 0.73, 0.038, 72), topMat)
  top.position.y = 0.764
  top.castShadow = true
  top.receiveShadow = true
  group.add(top)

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

// Role-differentiated architectural figure seated at ergonomic chair with persona accent trim & nameplate.
function createPersonAtSeat(role: RoleSnapshot, index: number, total: number): CharacterRig {
  const span = Math.min(Math.PI * 1.57, Math.max(1.5, (total - 1) * 1.38))
  const angle = Math.PI + (total === 1 ? 0 : (0.5 - index / (total - 1)) * span)
  const seatRadius = 0.975
  const seatPos = new THREE.Vector3(Math.sin(angle) * seatRadius, 0, Math.cos(angle) * seatRadius)
  const baseRotY = Math.atan2(-seatPos.x, 0.22 - seatPos.z)

  const theme = themeForRole(role)
  const accentColor = new THREE.Color(theme.accent)

  const group = new THREE.Group()
  group.position.copy(seatPos)
  group.rotation.y = baseRotY
  group.userData = { roleId: role.id }

  // --- Modern Ergonomic Leather & Brushed Steel Conference Chair with Persona Accent Trim ---
  const metalMat = new THREE.MeshStandardMaterial({ color: '#343b41', roughness: 0.3, metalness: 0.78 })
  const leatherColor = new THREE.Color('#485760').lerp(accentColor, role.type === 'student' ? 0.1 : 0.16)
  const leatherMat = new THREE.MeshStandardMaterial({ color: leatherColor, roughness: 0.74, metalness: 0 })
  const accentTrimMat = new THREE.MeshStandardMaterial({
    color: accentColor,
    emissive: accentColor,
    emissiveIntensity: 0.22,
    roughness: 0.32,
    metalness: 0.25,
  })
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

  // Signature colored crest strip along top of chair backrest
  const crestTrim = new THREE.Mesh(new RoundedBoxGeometry(0.46, 0.026, 0.052, 3, 0.01), accentTrimMat)
  crestTrim.position.set(0, 1.055, -0.26)
  crestTrim.rotation.x = -0.09
  chair.add(crestTrim)

  for (const x of [-0.18, 0.18]) {
    const support = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.34, 12), metalMat)
    support.position.set(x, 0.57, -0.245)
    support.castShadow = true
    chair.add(support)
  }
  const lumbarSeam = new THREE.Mesh(new RoundedBoxGeometry(0.42, 0.012, 0.01, 2, 0.004), accentTrimMat)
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

  // Subtle role-colored floor ring under chair (pulses bright when speaking)
  const floorRingMat = new THREE.MeshBasicMaterial({
    color: accentColor,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
  })
  const floorRing = new THREE.Mesh(new THREE.RingGeometry(0.32, 0.365, 44), floorRingMat)
  floorRing.rotation.x = -Math.PI / 2
  floorRing.position.set(0, 0.006, -0.14)
  group.add(floorRing)

  const body = createWhitePerson(whitePersonTemplate!, theme.accent, role.type === 'student')
  group.add(body.object)

  // --- Photorealistic Tabletop Props with Persona Color Details ---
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

    const laptopBadge = new THREE.Mesh(
      new RoundedBoxGeometry(0.09, 0.014, 0.004, 2, 0.002),
      accentTrimMat,
    )
    laptopBadge.position.set(-0.04, 0.91, 0.586)
    laptopBadge.rotation.x = -0.22
    group.add(laptopBadge)
  } else {
    const coverColor = new THREE.Color('#f3f1ec').lerp(accentColor, 0.28)
    const notebook = new THREE.Mesh(
      new RoundedBoxGeometry(0.28, 0.016, 0.2, 2, 0.004),
      new THREE.MeshStandardMaterial({ color: coverColor, roughness: 0.72 }),
    )
    notebook.position.set(-0.04, 0.791, 0.46)
    notebook.rotation.y = 0.06
    notebook.receiveShadow = true
    group.add(notebook)

    const pen = new THREE.Mesh(
      new THREE.CylinderGeometry(0.006, 0.006, 0.16, 8),
      new THREE.MeshStandardMaterial({ color: accentColor, metalness: 0.45, roughness: 0.28 }),
    )
    pen.rotation.z = Math.PI / 2
    pen.rotation.y = 0.32
    pen.position.set(0.015, 0.805, 0.46)
    group.add(pen)
  }

  // Tabletop Acrylic Identity Nameplate with Luminous Persona Color Bar
  const nameplateBody = new THREE.Mesh(
    new RoundedBoxGeometry(0.145, 0.042, 0.014, 2, 0.003),
    new THREE.MeshStandardMaterial({ color: '#242b35', roughness: 0.35, metalness: 0.5 }),
  )
  nameplateBody.position.set(0.145, 0.803, 0.56)
  nameplateBody.rotation.x = -0.24
  nameplateBody.rotation.y = -0.18
  nameplateBody.castShadow = true
  group.add(nameplateBody)

  const nameplateStripMat = new THREE.MeshStandardMaterial({
    color: accentColor,
    emissive: accentColor,
    emissiveIntensity: 0.35,
    roughness: 0.22,
    metalness: 0.15,
  })
  const nameplateStrip = new THREE.Mesh(
    new RoundedBoxGeometry(0.136, 0.011, 0.017, 2, 0.002),
    nameplateStripMat,
  )
  nameplateStrip.position.set(0.145, 0.818, 0.561)
  nameplateStrip.rotation.x = -0.24
  nameplateStrip.rotation.y = -0.18
  group.add(nameplateStrip)

  // Physical refractive water glass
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
  glassCup.position.set(0.24, 0.829, 0.47)
  group.add(glassCup)

  return {
    group,
    seatPos,
    baseRotY,
    ...body,
    accentHex: theme.accent,
    accentColor,
    floorRingMat,
    nameplateStripMat,
    phase: index * 1.45,
    enteredAt: performance.now(),
    lookYaw: 0,
  }
}

function disposeObject(root: THREE.Object3D, preserveSharedPerson = true) {
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      if (preserveSharedPerson && obj.userData.sharedWhitePerson) {
        if (obj.userData.clonedRoleMaterial) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
          for (const material of mats) material.dispose()
        }
        return
      }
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

function createRadialGlowTexture(inner: string, mid: string, outer: string) {
  const canvas = document.createElement('canvas')
  canvas.width = 128
  canvas.height = 128
  const ctx = canvas.getContext('2d')!
  const grad = ctx.createRadialGradient(64, 64, 2, 64, 64, 62)
  grad.addColorStop(0, inner)
  grad.addColorStop(0.45, mid)
  grad.addColorStop(1, outer)
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 128, 128)
  const tex = new THREE.CanvasTexture(canvas)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

function initSceneEffects() {
  softGlowTexture = createRadialGlowTexture(
    'rgba(255, 255, 255, 0.96)',
    'rgba(255, 255, 255, 0.56)',
    'rgba(255, 255, 255, 0)',
  )
  // Neutral white radial texture so MeshBasicMaterial.color tints cleanly to each mentor's accent
  haloTexture = createRadialGlowTexture(
    'rgba(255, 255, 255, 0.72)',
    'rgba(255, 255, 255, 0.34)',
    'rgba(255, 255, 255, 0)',
  )

  const moteCount = 48
  shuttleMotePositions = new Float32Array(moteCount * 3)
  for (let i = 0; i < moteCount; i++) {
    shuttleMotePositions[i * 3] = (Math.random() - 0.5) * 6.4
    shuttleMotePositions[i * 3 + 1] = 0.65 + Math.random() * 1.95
    shuttleMotePositions[i * 3 + 2] = 0.6 + Math.random() * 8.2
  }
  const moteGeo = new THREE.BufferGeometry()
  moteGeo.setAttribute('position', new THREE.BufferAttribute(shuttleMotePositions, 3))
  const moteMat = new THREE.PointsMaterial({
    map: softGlowTexture,
    color: '#7ec8ff',
    size: 0.14,
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    sizeAttenuation: true,
  })
  shuttleMotes = new THREE.Points(moteGeo, moteMat)
  shuttleMotes.visible = false
  scene.add(shuttleMotes)

  speakerHaloMat = new THREE.MeshBasicMaterial({
    map: haloTexture,
    color: '#0071e3',
    transparent: true,
    opacity: 0,
    depthWrite: false,
  })
  speakerHalo = new THREE.Mesh(new THREE.CircleGeometry(0.34, 40), speakerHaloMat)
  speakerHalo.rotation.x = -Math.PI / 2
  speakerHalo.position.copy(speakerHaloPos)
  speakerHalo.visible = false
  scene.add(speakerHalo)

  dialogueArcBeadMat = new THREE.SpriteMaterial({
    map: softGlowTexture,
    color: '#6ec0ff',
    transparent: true,
    opacity: 0,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  })
  dialogueArcBead = new THREE.Sprite(dialogueArcBeadMat)
  dialogueArcBead.scale.set(0.15, 0.15, 1)
  dialogueArcBead.visible = false
  scene.add(dialogueArcBead)
}

function clearDialogueArc() {
  if (dialogueArcMesh) {
    scene.remove(dialogueArcMesh)
    dialogueArcMesh.geometry.dispose()
    dialogueArcMesh = null
  }
  if (dialogueArcMat) {
    dialogueArcMat.dispose()
    dialogueArcMat = null
  }
  if (dialogueArcBead) {
    dialogueArcBead.visible = false
  }
  dialogueArcCurve = null
  activeDialogueKey = ''
}

function syncDialogueArc() {
  if (!scene) return
  const fromId = props.linkFromRoleId
  const toId = props.linkToRoleId
  if (!fromId || !toId || fromId === toId || props.cameraMode === 'student-third-person' || props.cameraMode === 'setup-invite') {
    clearDialogueArc()
    return
  }
  const fromRig = people.get(fromId)
  const toRig = people.get(toId)
  if (!fromRig || !toRig) {
    clearDialogueArc()
    return
  }
  const key = `${fromId}->${toId}:${props.speechBubble?.turnId ?? ''}`
  if (key === activeDialogueKey && dialogueArcMesh) return

  clearDialogueArc()
  activeDialogueKey = key

  const start = new THREE.Vector3(fromRig.seatPos.x * 0.64, 0.90, fromRig.seatPos.z * 0.64)
  const end = new THREE.Vector3(toRig.seatPos.x * 0.64, 0.90, toRig.seatPos.z * 0.64)
  const mid = start.clone().add(end).multiplyScalar(0.36)
  mid.y = 1.18

  dialogueArcCurve = new THREE.QuadraticBezierCurve3(start, mid, end)
  const tubeGeo = new THREE.TubeGeometry(dialogueArcCurve, 32, 0.0052, 6, false)
  dialogueArcMat = new THREE.MeshBasicMaterial({
    color: toRig.accentColor,
    transparent: true,
    opacity: reducedMotion.matches ? 0.25 : 0.48,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  })
  dialogueArcMesh = new THREE.Mesh(tubeGeo, dialogueArcMat)
  scene.add(dialogueArcMesh)
  dialogueArcStartTime = performance.now()
  if (dialogueArcBead && dialogueArcBeadMat && !reducedMotion.matches) {
    dialogueArcBeadMat.color.copy(toRig.accentColor)
    dialogueArcBead.visible = true
    dialogueArcBead.position.copy(start)
  }
}

function rebuildPeople() {
  if (!peopleGroup || !whitePersonTemplate) return
  const prevState = new Map<string, { enteredAt: number; lookYaw: number }>()
  for (const [id, entry] of people) {
    prevState.set(id, { enteredAt: entry.enteredAt, lookYaw: entry.lookYaw })
    disposeObject(entry.group)
    peopleGroup.remove(entry.group)
  }
  people.clear()

  const now = performance.now()
  props.roles.forEach((role, index) => {
    const rig = createPersonAtSeat(role, index, props.roles.length)
    const prev = prevState.get(role.id)
    if (prev) {
      rig.enteredAt = prev.enteredAt
      rig.lookYaw = prev.lookYaw
    } else {
      rig.enteredAt = now
    }
    peopleGroup.add(rig.group)
    people.set(role.id, rig)
  })
  syncDialogueArc()
}

function currentAzimuth() {
  return Math.atan2(camera.position.x - controls.target.x, camera.position.z - controls.target.z)
}

function cameraPresetForMode(mode: StageCameraMode): CameraPreset {
  const aspect = camera?.aspect || 0.5
  const baseFov = 46
  const halfWidth = mode === 'student-third-person' ? 0.78 : 1.10
  const baseRadius = Math.max(3.25, halfWidth / (Math.tan(THREE.MathUtils.degToRad(baseFov / 2)) * aspect) + 0.25)

  if (mode === 'student-third-person') {
    return { azimuth: -0.28, radius: baseRadius, y: 1.49, targetX: 0, targetY: 1.04, targetZ: 0, fov: baseFov }
  }

  if (mode === 'role-inspect') {
    const focal = props.activeRoleId ? people.get(props.activeRoleId) : undefined
    if (focal) {
      const azimuth = THREE.MathUtils.clamp(-focal.seatPos.x * 0.48, -0.60, 0.60)
      return {
        azimuth,
        radius: Math.max(3.25, baseRadius * 0.87),
        y: 1.43,
        targetX: focal.seatPos.x * 0.36,
        targetY: 0.78,
        targetZ: focal.seatPos.z * 0.22,
        fov: 42.8,
      }
    }
  }

  if (mode === 'meeting-focus') {
    const focalId = props.activeRoleId ?? props.thinkingRoleId
    const focal = focalId ? people.get(focalId) : undefined
    if (focal) {
      const partnerId = props.linkFromRoleId && props.linkFromRoleId !== focalId
        ? props.linkFromRoleId
        : (props.thinkingRoleId && props.thinkingRoleId !== focalId ? props.thinkingRoleId : undefined)
      const partner = partnerId ? people.get(partnerId) : undefined

      let azimuth = 0
      if (Math.abs(focal.seatPos.x) > 0.18) {
        azimuth = THREE.MathUtils.clamp(-focal.seatPos.x * 0.30, -0.36, 0.36)
      } else if (partner && Math.abs(partner.seatPos.x) > 0.18) {
        azimuth = THREE.MathUtils.clamp(-partner.seatPos.x * 0.18, -0.22, 0.22)
      }

      const isThinkingOnly = !props.activeRoleId && Boolean(props.thinkingRoleId)
      return {
        azimuth,
        radius: Math.max(3.25, baseRadius * (isThinkingOnly ? 0.98 : 0.96)),
        y: isThinkingOnly ? 1.48 : 1.46,
        targetX: focal.seatPos.x * 0.18 + (partner ? partner.seatPos.x * 0.06 : 0),
        targetY: 1.05,
        targetZ: focal.seatPos.z * 0.12,
        fov: isThinkingOnly ? 45.6 : 45.0,
      }
    }
  }

  return { azimuth: 0, radius: baseRadius, y: 1.49, targetX: 0, targetY: 1.02, targetZ: 0, fov: baseFov }
}

function buildShuttleCurve(target: CameraPreset) {
  const endPos = new THREE.Vector3(
    target.targetX + Math.sin(target.azimuth) * target.radius,
    target.y,
    target.targetZ + Math.cos(target.azimuth) * target.radius,
  )
  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(-2.15, 2.48, 8.6),
    new THREE.Vector3(-0.88, 2.02, 5.75),
    new THREE.Vector3(0.34, 1.65, 4.15),
    endPos,
  ], false, 'catmullrom', 0.45)
}

function startCameraTransition(duration = 1050, isIntro = false) {
  if (!camera || !controls) return
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    camera.position.set(
      target.targetX + Math.sin(target.azimuth) * target.radius,
      target.y,
      target.targetZ + Math.cos(target.azimuth) * target.radius,
    )
    controls.target.set(target.targetX, target.targetY, target.targetZ)
    settledTarget.copy(controls.target)
    hasSettledTarget = true
    camera.fov = target.fov
    camera.updateProjectionMatrix()
    controls.update()
    introSettled.value = true
    finishCinematicFlyIn()
    return
  }

  const fromAz = currentAzimuth()
  const fromRad = Math.hypot(camera.position.x - controls.target.x, camera.position.z - controls.target.z)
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
    arcLift: isIntro ? 0.32 : 0.08,
    fromTargetX: controls.target.x,
    toTargetX: target.targetX,
    fromTargetY: controls.target.y,
    toTargetY: target.targetY,
    fromTargetZ: controls.target.z,
    toTargetZ: target.targetZ,
    fromFov: camera.fov,
    toFov: target.fov,
    isIntro,
  }
  controls.enabled = !isIntro
}

function startCinematicFlyIn() {
  if (webglFallback.value || !camera || !controls) {
    introSettled.value = true
    flyInActive.value = false
    finishCinematicFlyIn()
    return
  }
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    startCameraTransition(240, false)
    finishCinematicFlyIn()
    return
  }
  introSettled.value = false
  flyInActive.value = true
  const shuttleCurve = buildShuttleCurve(target)
  const startPos = shuttleCurve.getPoint(0)
  camera.position.copy(startPos)
  controls.target.set(0.32, 1.24, -0.85)
  camera.fov = 68
  camera.updateProjectionMatrix()
  camera.lookAt(controls.target)

  if (shuttleMotes) {
    shuttleMotes.visible = true
  }

  cameraTween = {
    startTime: performance.now(),
    duration: 2250,
    fromAzimuth: Math.atan2(startPos.x, startPos.z),
    toAzimuth: target.azimuth,
    fromRadius: Math.hypot(startPos.x, startPos.z),
    toRadius: target.radius,
    fromY: startPos.y,
    toY: target.y,
    arcLift: 0,
    fromTargetX: 0.32,
    toTargetX: target.targetX,
    fromTargetY: 1.24,
    toTargetY: target.targetY,
    fromTargetZ: -0.85,
    toTargetZ: target.targetZ,
    fromFov: 68,
    toFov: target.fov,
    isIntro: true,
    isCinematicDive: true,
    shuttleCurve,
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
    templeX: number
    templeY: number
    x: number
    y: number
    halfW: number
    hidden: boolean
  }

  const placed: PlacedLabel[] = []
  for (const role of props.roles) {
    const rig = people.get(role.id)
    if (!rig) continue
    anchor.set(rig.seatPos.x, 1.32, rig.seatPos.z)
    anchor.project(camera)
    const headX = Math.round((anchor.x * 0.5 + 0.5) * width)
    const headY = Math.round((-anchor.y * 0.5 + 0.5) * height)
    const hidden = anchor.z > 1 || anchor.z < -1

    anchor.set(rig.seatPos.x, 1.19, rig.seatPos.z)
    anchor.project(camera)
    const templeX = Math.round((anchor.x * 0.5 + 0.5) * width)
    const templeY = Math.round((-anchor.y * 0.5 + 0.5) * height)

    const el = labelElements.get(role.id)
    const halfW = Math.max(52, Math.min(96, (el?.offsetWidth || 124) * 0.5))
    const y = Math.round(Math.max(76, Math.min(height - 96, headY - 24)))
    const x = Math.round(Math.max(halfW + 10, Math.min(width - halfW - 10, headX)))
    placed.push({ roleId: role.id, headX, headY, templeX, templeY, x, y, halfW, hidden })
  }

  placed.sort((a, b) => a.y - b.y)
  for (let i = 1; i < placed.length; i++) {
    const curr = placed[i]
    for (let j = 0; j < i; j++) {
      const prev = placed[j]
      if (Math.abs(curr.x - prev.x) < prev.halfW + curr.halfW + 6 && Math.abs(curr.y - prev.y) < 42) {
        if (prev.y - 44 >= 76) {
          prev.y = Math.round(prev.y - 44)
        } else {
          curr.y = Math.round(Math.min(height - 96, prev.y + 44))
        }
      }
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
    line.setAttribute('y1', `${item.headY}`)
    line.setAttribute('x2', `${item.x}`)
    line.setAttribute('y2', `${item.y + 2}`)
    line.style.visibility = item.hidden ? 'hidden' : 'visible'
  }

  if (bubbleEl.value && props.speechBubble) {
    const speaker = placed.find((p) => p.roleId === props.speechBubble?.roleId)
    if (speaker && !speaker.hidden && props.labelsVisible) {
      const maxW = width >= 540 ? 324 : 272
      const bubbleWidth = Math.min(maxW, width - 24)
      const clampedLeft = Math.round(Math.min(width - bubbleWidth - 12, Math.max(12, speaker.x - bubbleWidth * 0.5)))
      const bubbleCenter = clampedLeft + bubbleWidth * 0.5
      const overlappingPills = placed.filter(
        (person) => !person.hidden && (
          person.roleId === speaker.roleId ||
          Math.abs(person.x - bubbleCenter) < bubbleWidth * 0.5 + person.halfW - 4
        ),
      )
      const highestPillTop = overlappingPills.length
        ? Math.min(...overlappingPills.map((person) => person.y - 38))
        : speaker.y - 38
      const bubbleHeight = bubbleEl.value.offsetHeight || 124
      const clampedTop = Math.round(Math.max(70, highestPillTop - bubbleHeight - 16))
      const tailX = Math.round(Math.max(24, Math.min(bubbleWidth - 24, speaker.x - clampedLeft)))

      bubbleEl.value.style.width = `${bubbleWidth}px`
      bubbleEl.value.style.left = `${clampedLeft}px`
      bubbleEl.value.style.top = `${clampedTop}px`
      bubbleEl.value.style.setProperty('--tail-x', `${tailX}px`)
      bubbleEl.value.style.visibility = 'visible'

      if (bubbleConnectorEl.value) {
        const tailTipY = clampedTop + bubbleHeight + 7
        const pillTopY = speaker.y - 36
        if (pillTopY - tailTipY > 6) {
          bubbleConnectorEl.value.setAttribute('x1', `${clampedLeft + tailX}`)
          bubbleConnectorEl.value.setAttribute('y1', `${tailTipY}`)
          bubbleConnectorEl.value.setAttribute('x2', `${speaker.x}`)
          bubbleConnectorEl.value.setAttribute('y2', `${pillTopY}`)
          bubbleConnectorEl.value.style.visibility = 'visible'
        } else {
          bubbleConnectorEl.value.style.visibility = 'hidden'
        }
      }
    } else {
      bubbleEl.value.style.visibility = 'hidden'
      if (bubbleConnectorEl.value) bubbleConnectorEl.value.style.visibility = 'hidden'
    }
  } else if (bubbleConnectorEl.value) {
    bubbleConnectorEl.value.style.visibility = 'hidden'
  }

  if (thinkingEl.value && props.thinkingRoleId) {
    const thinker = placed.find((p) => p.roleId === props.thinkingRoleId)
    if (thinker && !thinker.hidden && props.labelsVisible) {
      const preferLeft = thinker.x > width * 0.62
      const originX = preferLeft ? thinker.x - 10 : thinker.x + 10
      const clampedX = Math.round(Math.min(width - 48, Math.max(48, originX)))
      const clampedY = Math.round(Math.max(92, thinker.y - 38))
      thinkingEl.value.style.left = `${clampedX}px`
      thinkingEl.value.style.top = `${clampedY}px`
      thinkingEl.value.dataset.side = preferLeft ? 'left' : 'right'
      thinkingEl.value.style.visibility = 'visible'
    } else {
      thinkingEl.value.style.visibility = 'hidden'
    }
  }
}

function resolveAction(roleId: string, rig: CharacterRig, now: number): CharacterAction {
  if (ttsState.speakingRoleId === roleId) return 'speaking'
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

  const tSec = time * 0.001
  const delta = Math.min(0.05, Math.max(0.001, (time - lastFrameTime) * 0.001))
  lastFrameTime = time

  if (cameraTween) {
    const raw = Math.max(0, Math.min(1, (time - cameraTween.startTime) / cameraTween.duration))
    const rawEased = cameraTween.isCinematicDive
      ? (raw < 0.35
          ? 0.5 * Math.pow(raw / 0.35, 1.75) * 0.72
          : 0.36 + 0.64 * (1 - Math.pow(1 - (raw - 0.35) / 0.65, 3.2)))
      : 1 - Math.pow(1 - raw, 3.8)
    const eased = THREE.MathUtils.clamp(rawEased, 0, 1)

    const targetX = cameraTween.fromTargetX + (cameraTween.toTargetX - cameraTween.fromTargetX) * eased
    const targetY = cameraTween.fromTargetY + (cameraTween.toTargetY - cameraTween.fromTargetY) * eased
    const targetZ = cameraTween.fromTargetZ + (cameraTween.toTargetZ - cameraTween.fromTargetZ) * eased
    const fov = cameraTween.fromFov + (cameraTween.toFov - cameraTween.fromFov) * eased

    controls.target.set(targetX, targetY, targetZ)

    if (cameraTween.shuttleCurve) {
      cameraTween.shuttleCurve.getPoint(eased, shuttleSamplePos)
      camera.position.copy(shuttleSamplePos)
      camera.lookAt(controls.target)
      const bank = Math.sin(raw * Math.PI) * Math.sin(raw * Math.PI * 2) * 0.026
      camera.rotateZ(bank)

      if (shuttleMotes && shuttleMotePositions) {
        const moteMat = shuttleMotes.material as THREE.PointsMaterial
        const fadeIn = Math.min(1, raw / 0.14)
        const fadeOut = raw > 0.65 ? Math.max(0, 1 - (raw - 0.65) / 0.28) : 1
        moteMat.opacity = fadeIn * fadeOut * 0.68
        const posAttr = shuttleMotes.geometry.getAttribute('position') as THREE.BufferAttribute
        for (let i = 0; i < posAttr.count; i++) {
          let z = shuttleMotePositions[i * 3 + 2] + delta * 1.45
          if (z > 9.0) z = 0.6
          shuttleMotePositions[i * 3 + 2] = z
        }
        posAttr.needsUpdate = true
      }
    } else {
      const az = cameraTween.fromAzimuth + (cameraTween.toAzimuth - cameraTween.fromAzimuth) * eased
      const rad = cameraTween.fromRadius + (cameraTween.toRadius - cameraTween.fromRadius) * eased
      const y = cameraTween.fromY + (cameraTween.toY - cameraTween.fromY) * eased + Math.sin(raw * Math.PI) * cameraTween.arcLift
      camera.position.set(targetX + Math.sin(az) * rad, y, targetZ + Math.cos(az) * rad)
      camera.lookAt(controls.target)
    }

    if (Math.abs(camera.fov - fov) > 0.02) {
      camera.fov = fov
      camera.updateProjectionMatrix()
    }

    if (cameraTween.isIntro && raw >= 0.84 && !introSettled.value) {
      introSettled.value = true
    }
    if (cameraTween.isCinematicDive && raw >= 0.92) {
      finishCinematicFlyIn()
    }
    if (raw >= 1) {
      introSettled.value = true
      flyInActive.value = false
      if (shuttleMotes) shuttleMotes.visible = false
      settledTarget.copy(controls.target)
      hasSettledTarget = true
      finishCinematicFlyIn()
      cameraTween = null
      controls.enabled = true
      controls.update()
    }
  } else {
    controls.update()
  }

  const effectiveSpeakerId = ttsState.speakingRoleId ?? props.activeRoleId

  for (const [roleId, rig] of people) {
    const action = resolveAction(roleId, rig, time)
    const emotion = props.roleEmotions[roleId] ?? 'neutral'
    const p = tSec + rig.phase
    const isActiveOrTts = effectiveSpeakerId === roleId

    // Pulse per-role floor ring and desktop nameplate strip when active/speaking
    const targetRingOpacity = isActiveOrTts
      ? 0.68 + Math.sin(tSec * 2.8) * 0.16
      : props.thinkingRoleId === roleId
        ? 0.44 + Math.sin(tSec * 3.4) * 0.12
        : 0.2
    rig.floorRingMat.opacity = THREE.MathUtils.damp(rig.floorRingMat.opacity, targetRingOpacity, 4.5, delta)
    const targetEmissive = isActiveOrTts ? 0.9 + Math.sin(tSec * 3.1) * 0.22 : 0.28
    rig.nameplateStripMat.emissiveIntensity = THREE.MathUtils.damp(
      rig.nameplateStripMat.emissiveIntensity,
      targetEmissive,
      4.5,
      delta,
    )

    const entryProgress = reducedMotion.matches ? 1 : Math.min(1, Math.max(0, (time - rig.enteredAt) / 560))
    const entryEase = 1 - Math.pow(1 - entryProgress, 3)
    rig.group.position.y = (1 - entryEase) * -0.055
    const entryScale = 0.955 + entryEase * 0.045
    rig.group.scale.setScalar(entryScale)

    let targetYaw = 0
    const partnerId = effectiveSpeakerId && effectiveSpeakerId !== roleId
      ? effectiveSpeakerId
      : (effectiveSpeakerId === roleId && props.linkFromRoleId && props.linkFromRoleId !== roleId
          ? props.linkFromRoleId
          : (props.thinkingRoleId && props.thinkingRoleId !== roleId ? props.thinkingRoleId : undefined))
    if (partnerId) {
      const partner = people.get(partnerId)
      if (partner) {
        const worldAngle = Math.atan2(partner.seatPos.x - rig.seatPos.x, partner.seatPos.z - rig.seatPos.z)
        let rel = worldAngle - rig.baseRotY
        while (rel > Math.PI) rel -= Math.PI * 2
        while (rel < -Math.PI) rel += Math.PI * 2
        targetYaw = THREE.MathUtils.clamp(rel, -0.40, 0.40)
      }
    } else if (action === 'speaking') {
      targetYaw = Math.sin(tSec * 0.55 + rig.phase) * 0.16
    }
    rig.lookYaw = THREE.MathUtils.damp(rig.lookYaw, targetYaw, 3.0, delta)

    let torsoPitch = 0.004 + Math.sin(p * 1.15) * 0.004
    let headPitch = Math.sin(p * 0.85) * 0.012
    let headRoll = Math.sin(p * 0.55) * 0.008
    let leftArmX = 0
    let rightArmX = 0
    let leftArmZ = 0
    let rightArmZ = 0
    let leftElbow = 0
    let rightElbow = 0

    if (action === 'speaking') {
      const cadence = Math.sin(p * 2.3) * 0.6 + Math.sin(p * 3.9 + 0.8) * 0.4
      const emphasis = Math.max(0, Math.sin(p * 1.35))
      torsoPitch = 0.028 + Math.sin(p * 1.4) * 0.008
      headPitch = 0.012 + cadence * 0.038
      headRoll = Math.sin(p * 1.45) * 0.026
      leftArmX = -0.02 - emphasis * 0.028
      rightArmX = -0.025 - (1 - emphasis) * 0.032
      leftArmZ = 0.018 + Math.sin(p * 1.8) * 0.014
      rightArmZ = -0.018 + Math.cos(p * 1.6) * 0.014
      leftElbow = -0.055 + Math.sin(p * 2.1) * 0.048
      rightElbow = -0.068 + Math.cos(p * 1.85) * 0.052
    } else if (action === 'thinking') {
      torsoPitch = -0.012 + Math.sin(p * 0.7) * 0.004
      headPitch = 0.095 + Math.sin(p * 0.85) * 0.012
      headRoll = 0.068 + Math.sin(p * 0.6) * 0.01
      rightArmX = -0.04
      rightElbow = -0.105 + Math.sin(p * 0.9) * 0.012
    } else if (action === 'nodding') {
      const cycle = ((p * 0.92) % 3.4) / 3.4
      const nodPulse = cycle < 0.32 ? Math.sin((cycle / 0.32) * Math.PI * 2) * (1 - cycle / 0.32) : 0
      torsoPitch = 0.012 + nodPulse * 0.01
      headPitch = 0.018 + nodPulse * 0.072
      headRoll = Math.sin(p * 0.75) * 0.016
    } else if (action === 'raising_hand') {
      torsoPitch = 0.042 + Math.sin(p * 1.2) * 0.006
      headPitch = -0.032 + Math.sin(p * 1.5) * 0.014
      rightArmX = -0.12
      rightArmZ = -0.035
      rightElbow = -0.195 + Math.sin(p * 1.9) * 0.018
    } else if (action === 'writing') {
      torsoPitch = 0.036
      headPitch = 0.155 + Math.sin(p * 1.4) * 0.01
      headRoll = -0.025
      rightArmX = -0.025
      rightElbow = -0.048 + Math.sin(p * 5.2) * 0.024
    } else if (action === 'greeting') {
      torsoPitch = 0.022
      headPitch = 0.048 + Math.sin(p * 2.2) * 0.028
      rightArmX = -0.055
      rightElbow = -0.095 + Math.sin(p * 2.4) * 0.032
    } else if (action === 'celebrating') {
      torsoPitch = -0.01 + Math.sin(p * 1.8) * 0.01
      headPitch = -0.012 + Math.sin(p * 2.4) * 0.032
      headRoll = Math.sin(p * 1.4) * 0.022
      leftElbow = -0.04 + Math.sin(p * 2.2) * 0.02
      rightElbow = -0.04 + Math.cos(p * 2.2) * 0.02
    }

    const emotionPitch = emotion === 'curious' ? -0.018 : emotion === 'inspired' ? -0.026 : emotion === 'warm' ? 0.01 : 0
    rig.torso.rotation.x = THREE.MathUtils.damp(rig.torso.rotation.x, torsoPitch, 4.2, delta)
    rig.torso.rotation.y = THREE.MathUtils.damp(rig.torso.rotation.y, rig.lookYaw * 0.22, 3.2, delta)
    rig.head.rotation.x = THREE.MathUtils.damp(rig.head.rotation.x, headPitch + emotionPitch, 4.5, delta)
    rig.head.rotation.y = THREE.MathUtils.damp(rig.head.rotation.y, rig.lookYaw * 0.78, 3.8, delta)
    rig.head.rotation.z = THREE.MathUtils.damp(rig.head.rotation.z, headRoll, 3.8, delta)
    rig.leftArm.rotation.x = THREE.MathUtils.damp(rig.leftArm.rotation.x, leftArmX, 4.2, delta)
    rig.rightArm.rotation.x = THREE.MathUtils.damp(rig.rightArm.rotation.x, rightArmX, 4.2, delta)
    rig.leftArm.rotation.z = THREE.MathUtils.damp(rig.leftArm.rotation.z, leftArmZ, 4.2, delta)
    rig.rightArm.rotation.z = THREE.MathUtils.damp(rig.rightArm.rotation.z, rightArmZ, 4.2, delta)
    rig.leftForearm.rotation.x = THREE.MathUtils.damp(rig.leftForearm.rotation.x, leftElbow, 4.8, delta)
    rig.rightForearm.rotation.x = THREE.MathUtils.damp(rig.rightForearm.rotation.x, rightElbow, 4.8, delta)
  }

  // Update tabletop speaker focus halo (colored dynamically per speaking persona!)
  if (speakerHalo && speakerHaloMat) {
    const showHalo = !flyInActive.value && props.cameraMode !== 'student-third-person' && props.cameraMode !== 'setup-invite'
    const focalId = showHalo ? (effectiveSpeakerId ?? props.thinkingRoleId) : undefined
    const focalRig = focalId ? people.get(focalId) : undefined
    const targetOpacity = focalRig
      ? (effectiveSpeakerId ? 0.8 + Math.sin(tSec * 2.4) * 0.14 : 0.48)
      : 0
    if (focalRig) {
      speakerHaloPos.x = THREE.MathUtils.damp(speakerHaloPos.x, focalRig.seatPos.x * 0.44, 4.5, delta)
      speakerHaloPos.z = THREE.MathUtils.damp(speakerHaloPos.z, focalRig.seatPos.z * 0.44, 4.5, delta)
      speakerHalo.position.set(speakerHaloPos.x, 0.786, speakerHaloPos.z)
      speakerHaloTargetColor.copy(focalRig.accentColor)
      speakerHaloMat.color.lerp(speakerHaloTargetColor, Math.min(1, delta * 5.2))
      const pulse = 1 + Math.sin(tSec * 2.2) * 0.07
      speakerHalo.scale.set(pulse, pulse, 1)
    }
    speakerHaloOpacity = THREE.MathUtils.damp(speakerHaloOpacity, targetOpacity, 4.2, delta)
    speakerHaloMat.opacity = speakerHaloOpacity
    speakerHalo.visible = speakerHaloOpacity > 0.01
  }

  // Update inter-character conversational handoff arc & traveling bead
  if (dialogueArcCurve && dialogueArcMat && dialogueArcBead && dialogueArcBeadMat) {
    const elapsed = time - dialogueArcStartTime
    const travel = Math.min(1, elapsed / 1250)
    const travelEase = 1 - Math.pow(1 - travel, 3)
    if (!reducedMotion.matches && travel < 1) {
      dialogueArcCurve.getPoint(travelEase, arcBeadPos)
      dialogueArcBead.position.copy(arcBeadPos)
      dialogueArcBead.visible = true
      const beadFade = travel < 0.15 ? travel / 0.15 : (travel > 0.8 ? (1 - travel) / 0.2 : 1)
      dialogueArcBeadMat.opacity = beadFade * 0.94
      dialogueArcMat.opacity = 0.26 + Math.sin(travel * Math.PI) * 0.3
    } else {
      dialogueArcBead.visible = false
      const settle = Math.min(1, Math.max(0, (elapsed - 1250) / 1400))
      dialogueArcMat.opacity = 0.24 * (1 - settle * 0.42) + Math.sin(tSec * 1.8) * 0.03
    }
  }

  architecture.partition.visible = true
  architecture.ceiling.visible = true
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

function onControlsStart() {
  isUserDragging = true
  userOrbitCooldownUntil = performance.now() + 7000
  if (cameraTween && !cameraTween.isCinematicDive) {
    cameraTween = null
  }
}

function onControlsEnd() {
  isUserDragging = false
  settledTarget.copy(controls.target)
  hasSettledTarget = true
}

onMounted(async () => {
  if (!host.value) return
  if (!canCreateWebGLContext()) {
    webglFallback.value = true
    introSettled.value = true
    flyInActive.value = false
    finishCinematicFlyIn()
    return
  }

  const width = host.value.clientWidth || 390
  const height = host.value.clientHeight || 844

  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  } catch {
    webglFallback.value = true
    introSettled.value = true
    flyInActive.value = false
    finishCinematicFlyIn()
    return
  }

  scene = new THREE.Scene()
  const loader = new THREE.TextureLoader()
  roomPanorama = loader.load(roomURL)
  roomPanorama.colorSpace = THREE.SRGBColorSpace
  roomPanorama.mapping = THREE.EquirectangularReflectionMapping
  scene.background = roomPanorama
  scene.backgroundRotation.y = 0.77
  scene.environment = roomPanorama
  scene.environmentRotation.copy(scene.backgroundRotation)
  scene.environmentIntensity = 0.42

  camera = new THREE.PerspectiveCamera(46, width / height, 0.04, 60)
  const preset = cameraPresetForMode(props.cameraMode)
  camera.position.set(Math.sin(preset.azimuth) * preset.radius, preset.y, Math.cos(preset.azimuth) * preset.radius)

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
  controls.target.set(preset.targetX, preset.targetY, preset.targetZ)
  settledTarget.copy(controls.target)
  hasSettledTarget = true
  controls.addEventListener('start', onControlsStart)
  controls.addEventListener('end', onControlsEnd)
  controls.update()

  hemiLight = new THREE.HemisphereLight('#eef4fc', '#c6b9a8', 0.85)
  scene.add(hemiLight)

  windowSunLight = new THREE.DirectionalLight('#fff8ee', 1.75)
  windowSunLight.position.set(-5.4, 8.2, 4.4)
  windowSunLight.castShadow = true
  windowSunLight.shadow.mapSize.set(1024, 1024)
  windowSunLight.shadow.radius = 3
  windowSunLight.shadow.camera.near = 1
  windowSunLight.shadow.camera.far = 24
  windowSunLight.shadow.camera.left = -6
  windowSunLight.shadow.camera.right = 6
  windowSunLight.shadow.camera.top = 6
  windowSunLight.shadow.camera.bottom = -6
  windowSunLight.shadow.bias = -0.0005
  scene.add(windowSunLight)

  coolFillLight = new THREE.DirectionalLight('#d7e6f7', 0.62)
  coolFillLight.position.set(5.2, 4.8, -5.0)
  scene.add(coolFillLight)

  tableBounceLight = new THREE.PointLight('#fff8ee', 0.42, 7.5)
  tableBounceLight.position.set(0, 1.82, 0)
  scene.add(tableBounceLight)

  architecture = createSeminarRoom(roomPanorama)
  scene.add(architecture.room)
  scene.add(createRealisticTable())

  peopleGroup = new THREE.Group()
  scene.add(peopleGroup)
  initSceneEffects()
  applySceneTheme(isDarkTheme.value)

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
    if (!flyInActive.value && (props.cameraMode === 'meeting-focus' || props.cameraMode === 'role-inspect')) {
      startCameraTransition(900, false)
    }
  } catch (error) {
    if (!disposed) {
      modelLoadError.value = true
      console.error('统一白色人物模型加载失败', error)
    }
  }
})

watch(isDarkTheme, (dark) => {
  if (webglFallback.value) return
  applySceneTheme(dark)
})

watch(() => props.roles, () => {
  if (webglFallback.value) return
  rebuildPeople()
  nextTick(updateLabels)
}, { deep: true })

watch(() => [props.cameraMode, props.sceneKey], ([nextMode]) => {
  if (webglFallback.value) return
  if (flyInActive.value && cameraTween?.isCinematicDive) {
    const target = cameraPresetForMode(props.cameraMode)
    cameraTween.toAzimuth = target.azimuth
    cameraTween.toRadius = target.radius
    cameraTween.toY = target.y
    cameraTween.toTargetX = target.targetX
    cameraTween.toTargetY = target.targetY
    cameraTween.toTargetZ = target.targetZ
    cameraTween.toFov = target.fov
    cameraTween.shuttleCurve = buildShuttleCurve(target)
    return
  }
  if (nextMode === 'role-inspect') {
    userOrbitCooldownUntil = 0
  }
  startCameraTransition(nextMode === 'role-inspect' ? 860 : 980, false)
  syncDialogueArc()
})

watch(() => [props.activeRoleId, props.thinkingRoleId, props.linkFromRoleId, props.linkToRoleId, props.speechBubble?.turnId], () => {
  if (webglFallback.value) return
  syncDialogueArc()
  if (flyInActive.value || !camera || !controls) return
  if (props.cameraMode === 'role-inspect') {
    userOrbitCooldownUntil = 0
    startCameraTransition(840, false)
    return
  }
  if (props.cameraMode === 'meeting-focus' && performance.now() > userOrbitCooldownUntil) {
    startCameraTransition(1160, false)
  }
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
  if (controls) {
    controls.removeEventListener('start', onControlsStart)
    controls.removeEventListener('end', onControlsEnd)
    controls.dispose()
  }
  finishCinematicFlyIn()
  clearDialogueArc()
  softGlowTexture?.dispose()
  haloTexture?.dispose()
  if (shuttleMotes) {
    shuttleMotes.geometry.dispose()
    ;(shuttleMotes.material as THREE.Material).dispose()
  }
  if (speakerHalo) {
    speakerHalo.geometry.dispose()
    speakerHaloMat?.dispose()
  }
  dialogueArcBeadMat?.dispose()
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
  <div
    ref="host"
    class="roundtable-scene"
    :class="{
      'is-flyin-active': flyInActive,
      'is-dark-scene': isDarkTheme,
      'is-2d-fallback': webglFallback,
    }"
    role="region"
    aria-label="师生研讨圆桌舞台"
  >
    <!-- High-Craft 2D Architectural Seminar Room Fallback (Zero-Error when WebGL is unavailable) -->
    <div v-if="webglFallback" class="rt-fallback-stage" :class="{ 'is-setup-invite': cameraMode === 'setup-invite' }">
      <div class="rt-fallback-canvas-wrap">
        <svg class="rt-fallback-svg" viewBox="0 0 500 400" preserveAspectRatio="xMidYMid meet" aria-hidden="true">
          <defs>
            <radialGradient id="rt-oak-grad" cx="46%" cy="38%" r="64%">
              <stop offset="0%" :stop-color="isDarkTheme ? '#6d563f' : '#e6cfb2'" />
              <stop offset="60%" :stop-color="isDarkTheme ? '#54402d' : '#cfa981'" />
              <stop offset="100%" :stop-color="isDarkTheme ? '#3c2d1f' : '#b78e64'" />
            </radialGradient>
            <radialGradient id="rt-room-glow" cx="50%" cy="46%" r="55%">
              <stop offset="0%" :stop-color="isDarkTheme ? 'rgba(77, 163, 255, 0.16)' : 'rgba(0, 113, 227, 0.12)'" />
              <stop offset="100%" stop-color="rgba(0, 0, 0, 0)" />
            </radialGradient>
          </defs>

          <!-- Subtle Architectural Studio Floor & Glass Mullions -->
          <rect x="0" y="0" width="500" height="400" fill="url(#rt-room-glow)" />
          <g :stroke="isDarkTheme ? 'rgba(148,163,184,0.1)' : 'rgba(15,23,42,0.06)'" stroke-width="1">
            <line x1="80" y1="24" x2="80" y2="128" />
            <line x1="190" y1="24" x2="190" y2="128" />
            <line x1="310" y1="24" x2="310" y2="128" />
            <line x1="420" y1="24" x2="420" y2="128" />
            <line x1="40" y1="128" x2="460" y2="128" />
          </g>

          <!-- Outer Seating Orbit Guide -->
          <ellipse
            cx="250"
            cy="206"
            rx="150"
            ry="114"
            fill="none"
            :stroke="isDarkTheme ? 'rgba(148,163,184,0.16)' : 'rgba(15,23,42,0.08)'"
            stroke-width="1.2"
            stroke-dasharray="4 6"
          />

          <!-- Oak Circular Seminar Table -->
          <ellipse
            cx="250"
            cy="216"
            rx="98"
            ry="62"
            :fill="isDarkTheme ? 'rgba(0,0,0,0.45)' : 'rgba(15,23,42,0.12)'"
          />
          <ellipse
            cx="250"
            cy="206"
            rx="96"
            ry="60"
            fill="url(#rt-oak-grad)"
            :stroke="isDarkTheme ? 'rgba(255,235,205,0.22)' : 'rgba(255,255,255,0.72)'"
            stroke-width="2"
          />
          <ellipse
            cx="250"
            cy="206"
            rx="78"
            ry="46"
            fill="none"
            :stroke="isDarkTheme ? 'rgba(255,235,205,0.12)' : 'rgba(120,82,45,0.16)'"
            stroke-width="1"
          />

          <!-- Center Table Brand Ring -->
          <circle
            cx="250"
            cy="206"
            r="15"
            :fill="isDarkTheme ? 'rgba(15,23,42,0.45)' : 'rgba(255,255,255,0.42)'"
            :stroke="fallbackActiveSeat?.theme.accent || 'var(--accent)'"
            stroke-width="1.8"
          />
          <circle
            cx="250"
            cy="206"
            r="5"
            :fill="fallbackActiveSeat?.theme.accent || 'var(--accent)'"
          />

          <!-- Active Speaker Tabletop Pulse Halo -->
          <circle
            v-if="fallbackActiveSeat"
            :cx="Math.round(250 + (fallbackActiveSeat.svgX - 250) * 0.44)"
            :cy="Math.round(206 + (fallbackActiveSeat.svgY - 206) * 0.44)"
            r="22"
            :fill="fallbackActiveSeat.theme.accent"
            opacity="0.22"
            class="rt-2d-halo-pulse"
          />

          <!-- Inter-Character Conversational Arc -->
          <g v-if="fallbackDialogueArc">
            <path
              :d="fallbackDialogueArc.path"
              fill="none"
              :stroke="fallbackDialogueArc.color"
              stroke-width="2.5"
              stroke-linecap="round"
              stroke-dasharray="6 4"
              opacity="0.82"
              class="rt-2d-arc"
            />
          </g>

          <!-- Connector Lines from Seats to Table -->
          <line
            v-for="seat in fallbackSeats"
            :key="`fl-${seat.role.id}`"
            :x1="seat.svgX"
            :y1="seat.svgY"
            :x2="Math.round(250 + (seat.svgX - 250) * 0.56)"
            :y2="Math.round(206 + (seat.svgY - 206) * 0.56)"
            :stroke="seat.theme.accent"
            stroke-width="1.5"
            opacity="0.34"
          />
        </svg>

        <!-- Interactive 2D Seated Role Nodes & Nameplates -->
        <div v-show="labelsVisible" class="rt-fallback-seats">
          <button
            v-for="seat in fallbackSeats"
            :key="`fs-${seat.role.id}`"
            type="button"
            class="roundtable-person-label rt-role-pill rt-2d-seat-pill"
            :style="{
              ...roleLabelStyle(seat.role),
              left: `${seat.xPct}%`,
              top: `${seat.yPct}%`,
            }"
            :class="{
              'is-speaking': activeRoleId === seat.role.id || ttsState.speakingRoleId === seat.role.id,
              'is-thinking': thinkingRoleId === seat.role.id && activeRoleId !== seat.role.id,
              'is-addressed': linkFromRoleId === seat.role.id && activeRoleId && activeRoleId !== seat.role.id && linkToRoleId === activeRoleId,
            }"
            :aria-label="`查看${seat.role.name}画像与发言`"
            @click="emit('select', seat.role)"
          >
            <span class="rt-role-avatar-ring">
              <img v-if="avatarImage(seat.role)" class="avatar-img avatar-xs" :src="avatarImage(seat.role)" :alt="seat.role.name" />
              <span v-else class="avatar-circle avatar-xs rt-role-fallback" aria-hidden="true">{{ seat.shortName.slice(0, 1) }}</span>
            </span>
            <span class="rt-role-copy">
              <span class="roundtable-person-name">{{ seat.shortName }}</span>
              <span class="rt-role-stance">
                <i class="rt-stance-dot" aria-hidden="true" />
                <span>{{ seat.stance }}</span>
              </span>
            </span>
            <span
              v-if="(activeRoleId === seat.role.id && speechBubble) || ttsState.speakingRoleId === seat.role.id"
              class="rt-speaking-wave"
              aria-hidden="true"
            >
              <i />
              <i />
              <i />
            </span>
          </button>
        </div>
      </div>

      <!-- Docked Rich Speech Bubble in 2D Stage (Clean, Zero Overlap, TTS + RAG Clickable) -->
      <Transition name="bubble-pop">
        <div
          v-if="labelsVisible && speechBubble && bubbleTheme"
          :key="`fb-${speechBubble.turnId}`"
          class="roundtable-speech-bubble rt-rich-bubble rt-2d-bubble liquid-glass"
          :style="{
            '--role-accent': bubbleTheme.accent,
            '--role-soft': isDarkTheme ? bubbleTheme.darkSoftBg : bubbleTheme.softBg,
            '--role-border': bubbleTheme.border,
          }"
          role="region"
          :aria-label="`${shortRoleName(speechBubble.roleName)}的发言`"
        >
          <span class="rt-bubble-accent-bar" aria-hidden="true" />

          <div class="rt-bubble-head">
            <div class="rt-bubble-speaker-meta">
              <span class="rt-bubble-dot" aria-hidden="true" />
              <span class="rt-bubble-name">{{ shortRoleName(speechBubble.roleName) }}</span>
              <span
                v-if="bubbleActionBadge"
                class="rt-bubble-badge"
                :style="{
                  color: bubbleActionBadge.accent,
                  background: isDarkTheme ? bubbleActionBadge.darkSoftBg : bubbleActionBadge.softBg,
                }"
              >
                {{ bubbleActionBadge.shortLabel }}
              </span>
            </div>

            <div class="rt-bubble-head-right">
              <span class="rt-bubble-seq" :class="{ 'is-supplement': speechBubble.isSupplement }">
                第 {{ speechBubble.round ?? speechBubble.seq }} 轮
              </span>
              <button
                v-if="ttsState.supported"
                type="button"
                class="rt-bubble-tts-btn"
                :class="{ 'is-playing': isBubbleSpeaking }"
                :aria-label="isBubbleSpeaking ? '停止语音播报' : `用${bubbleTheme.voiceProfile.toneLabel}声线朗读`"
                :title="isBubbleSpeaking ? '停止朗读' : `朗读（${bubbleTheme.voiceProfile.toneLabel}声线）`"
                @click.stop="toggleBubbleTts"
              >
                <AppIcon :icon="isBubbleSpeaking ? Stop : VolumeHigh" />
              </button>
            </div>
          </div>

          <button
            type="button"
            class="rt-bubble-body-hit"
            @click="emit('bubbleClick', speechBubble)"
          >
            <span class="rt-bubble-text"><HighlightText :text="speechBubble.text" /></span>
          </button>

          <button
            v-if="(speechBubble.evidenceCount ?? 0) > 0"
            type="button"
            class="rt-bubble-evidence-btn"
            @click.stop="emit('bubbleEvidenceClick', speechBubble, $event)"
          >
            <AppIcon :icon="FileText" />
            <span class="rt-bubble-ev-label">
              引用 {{ speechBubble.evidenceCount }} 份依据<template v-if="speechBubble.firstEvidenceLabel"> · {{ speechBubble.firstEvidenceLabel }}</template>
            </span>
            <AppIcon :icon="ArrowRight" />
          </button>
        </div>
      </Transition>
    </div>

    <!-- Native 3D WebGL Roundtable Overlays -->
    <template v-else>
      <div v-if="modelLoadError" class="roundtable-model-error" role="status">人物暂时无法显示，请刷新重试</div>
      <div v-if="flyInActive" class="cinematic-flyin-vignette" aria-hidden="true" />
      <svg class="roundtable-connectors" :class="{ 'is-settled': introSettled }" aria-hidden="true">
        <line
          v-for="role in roles"
          :key="role.id"
          :ref="(element) => setLineElement(role.id, element)"
          :stroke="themeForRole(role).accent"
        />
        <line
          ref="bubbleConnectorEl"
          class="rt-bubble-connector"
          :stroke="bubbleTheme?.accent || 'var(--accent)'"
        />
      </svg>
      <div v-show="labelsVisible" class="roundtable-labels" :class="{ 'is-settled': introSettled }" :inert="!labelsVisible">
        <button
          v-for="role in roles"
          :key="role.id"
          :ref="(element) => setLabelElement(role.id, element)"
          type="button"
          class="roundtable-person-label rt-role-pill"
          :style="roleLabelStyle(role)"
          :class="{
            'is-speaking': activeRoleId === role.id || ttsState.speakingRoleId === role.id,
            'is-thinking': thinkingRoleId === role.id && activeRoleId !== role.id,
            'is-addressed': linkFromRoleId === role.id && activeRoleId && activeRoleId !== role.id && linkToRoleId === activeRoleId,
          }"
          :aria-label="`查看${role.name}画像与发言`"
          @click="emit('select', role)"
        >
          <span class="rt-role-avatar-ring">
            <img v-if="avatarImage(role)" class="avatar-img avatar-xs" :src="avatarImage(role)" :alt="role.name" />
            <span v-else class="avatar-circle avatar-xs rt-role-fallback" aria-hidden="true">{{ role.name.slice(0, 1) }}</span>
          </span>
          <span class="rt-role-copy">
            <span class="roundtable-person-name">{{ shortRoleName(role.name) }}</span>
            <span class="rt-role-stance">
              <i class="rt-stance-dot" aria-hidden="true" />
              <span>{{ shortStanceLabel(role) }}</span>
            </span>
          </span>
          <span
            v-if="(activeRoleId === role.id && speechBubble) || ttsState.speakingRoleId === role.id"
            class="rt-speaking-wave"
            aria-hidden="true"
          >
            <i />
            <i />
            <i />
          </span>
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
          <div
            v-if="speechBubble && bubbleTheme"
            :key="speechBubble.turnId"
            ref="bubbleEl"
            class="roundtable-speech-bubble rt-rich-bubble liquid-glass"
            :style="{
              '--role-accent': bubbleTheme.accent,
              '--role-soft': isDarkTheme ? bubbleTheme.darkSoftBg : bubbleTheme.softBg,
              '--role-border': bubbleTheme.border,
            }"
            role="region"
            :aria-label="`${shortRoleName(speechBubble.roleName)}的发言`"
          >
            <span class="rt-bubble-accent-bar" aria-hidden="true" />

            <div class="rt-bubble-head">
              <div class="rt-bubble-speaker-meta">
                <span class="rt-bubble-dot" aria-hidden="true" />
                <span class="rt-bubble-name">{{ shortRoleName(speechBubble.roleName) }}</span>
                <span
                  v-if="bubbleActionBadge"
                  class="rt-bubble-badge"
                  :style="{
                    color: bubbleActionBadge.accent,
                    background: isDarkTheme ? bubbleActionBadge.darkSoftBg : bubbleActionBadge.softBg,
                  }"
                >
                  {{ bubbleActionBadge.shortLabel }}
                </span>
              </div>

              <div class="rt-bubble-head-right">
                <span class="rt-bubble-seq" :class="{ 'is-supplement': speechBubble.isSupplement }">
                  第 {{ speechBubble.round ?? speechBubble.seq }} 轮
                </span>
                <button
                  v-if="ttsState.supported"
                  type="button"
                  class="rt-bubble-tts-btn"
                  :class="{ 'is-playing': isBubbleSpeaking }"
                  :aria-label="isBubbleSpeaking ? '停止语音播报' : `用${bubbleTheme.voiceProfile.toneLabel}声线朗读`"
                  :title="isBubbleSpeaking ? '停止朗读' : `朗读（${bubbleTheme.voiceProfile.toneLabel}声线）`"
                  @click.stop="toggleBubbleTts"
                >
                  <AppIcon :icon="isBubbleSpeaking ? Stop : VolumeHigh" />
                </button>
              </div>
            </div>

            <button
              type="button"
              class="rt-bubble-body-hit"
              @click="emit('bubbleClick', speechBubble)"
            >
              <span class="rt-bubble-text"><HighlightText :text="speechBubble.text" /></span>
            </button>

            <button
              v-if="(speechBubble.evidenceCount ?? 0) > 0"
              type="button"
              class="rt-bubble-evidence-btn"
              @click.stop="emit('bubbleEvidenceClick', speechBubble, $event)"
            >
              <AppIcon :icon="FileText" />
              <span class="rt-bubble-ev-label">
                引用 {{ speechBubble.evidenceCount }} 份依据<template v-if="speechBubble.firstEvidenceLabel"> · {{ speechBubble.firstEvidenceLabel }}</template>
              </span>
              <AppIcon :icon="ArrowRight" />
            </button>

            <span class="rt-bubble-tail" aria-hidden="true" />
          </div>
        </Transition>
      </div>
    </template>
  </div>
</template>
