<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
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
  torso: THREE.Group
  head: THREE.Group
  leftEye: THREE.Mesh
  rightEye: THREE.Mesh
  leftBrow: THREE.Mesh
  rightBrow: THREE.Mesh
  mouth: THREE.Mesh
  leftArm: THREE.Group
  rightArm: THREE.Group
  leftForearm: THREE.Group
  rightForearm: THREE.Group
  ringMaterial: THREE.MeshBasicMaterial
  auraMaterial: THREE.MeshBasicMaterial
  phase: number
  enterProgress: number
  enteredAt: number
  blinkTimer: number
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
let tableGroup: THREE.Group
let centerRingMat: THREE.MeshStandardMaterial
let peopleGroup: THREE.Group
let arcMesh: THREE.Mesh | null = null
let arcMaterial: THREE.MeshBasicMaterial | null = null
let arcOrb: THREE.Mesh | null = null
let arcCurve: THREE.QuadraticBezierCurve3 | null = null
let arcTriggerTime = 0
let resizeObserver: ResizeObserver | undefined
let frameId = 0
let cameraTween: CameraTween | null = null
let pointerStart = { x: 0, y: 0 }

const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
const anchor = new THREE.Vector3()
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

const TABLE_AZIMUTHS = [0.68, 1.32, 2.02, -0.66, -1.28]

// Realistic architectural studio wardrobe palettes (muted modern tailoring)
const STUDENT_WARDROBE = {
  skin: '#e6bfa3',
  hair: '#1f1c1b',
  outer: '#3f5978',
  inner: '#eceff3',
  pants: '#2c333d',
  glasses: false,
  hairStyle: 'short' as const,
}

const TEACHER_WARDROBES = [
  {
    skin: '#e2baa0',
    hair: '#2a2828',
    outer: '#2d3540',
    inner: '#f2f3f5',
    pants: '#20252d',
    glasses: true,
    hairStyle: 'parted' as const,
  },
  {
    skin: '#e4be9f',
    hair: '#1d1b1a',
    outer: '#4a5552',
    inner: '#eeeae4',
    pants: '#2b302e',
    glasses: false,
    hairStyle: 'short' as const,
  },
  {
    skin: '#e9c5ac',
    hair: '#2d221d',
    outer: '#7d6c5d',
    inner: '#f5f2ed',
    pants: '#342e2a',
    glasses: false,
    hairStyle: 'bob' as const,
  },
  {
    skin: '#dfb79c',
    hair: '#282626',
    outer: '#3b4252',
    inner: '#eff1f5',
    pants: '#252932',
    glasses: true,
    hairStyle: 'parted' as const,
  },
  {
    skin: '#e7c1a7',
    hair: '#261e1a',
    outer: '#4e5d6c',
    inner: '#f3f5f8',
    pants: '#293038',
    glasses: false,
    hairStyle: 'bob' as const,
  },
]

function hashKey(key: string) {
  let h = 0
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) >>> 0
  return h
}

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

// High-detail procedural American walnut PBR maps (albedo + bump + roughness) for photorealistic tabletop
function createWalnutPBR(): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture; roughnessMap: THREE.CanvasTexture } {
  const c = document.createElement('canvas')
  c.width = 1024
  c.height = 1024
  const ctx = c.getContext('2d')!
  const grad = ctx.createLinearGradient(0, 0, 1024, 1024)
  grad.addColorStop(0, '#6e4e35')
  grad.addColorStop(0.48, '#5c3f29')
  grad.addColorStop(1, '#4a3220')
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

// Procedural woven linen rug texture
function createLinenRugTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 512
  c.height = 512
  const ctx = c.getContext('2d')!
  ctx.fillStyle = '#d7d4ce'
  ctx.fillRect(0, 0, 512, 512)
  ctx.fillStyle = 'rgba(90, 86, 80, 0.07)'
  for (let y = 0; y < 512; y += 4) {
    ctx.fillRect(0, y, 512, 1)
  }
  ctx.fillStyle = 'rgba(255, 255, 255, 0.08)'
  for (let x = 0; x < 512; x += 4) {
    ctx.fillRect(x, 0, 1, 512)
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.wrapS = THREE.RepeatWrapping
  tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(3, 3)
  return tex
}

// Procedural subtle micro-cement architectural floor texture
function createMicrocementTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 512
  c.height = 512
  const ctx = c.getContext('2d')!
  ctx.fillStyle = '#e4e6e8'
  ctx.fillRect(0, 0, 512, 512)
  for (let i = 0; i < 900; i++) {
    const x = (i * 73) % 512
    const y = (i * 197) % 512
    const r = 12 + (i % 34)
    ctx.fillStyle = i % 2 === 0 ? 'rgba(200, 204, 208, 0.14)' : 'rgba(250, 251, 252, 0.16)'
    ctx.beginPath()
    ctx.arc(x, y, r, 0, Math.PI * 2)
    ctx.fill()
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.wrapS = THREE.RepeatWrapping
  tex.wrapT = THREE.RepeatWrapping
  tex.repeat.set(4, 4)
  return tex
}

function createSkyDome(): THREE.Mesh {
  const geom = new THREE.SphereGeometry(28, 32, 20)
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      topColor: { value: new THREE.Color('#c8d9ec') },
      midColor: { value: new THREE.Color('#e6ebf1') },
      bottomColor: { value: new THREE.Color('#ecebe7') },
    },
    vertexShader: `
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: `
      uniform vec3 topColor;
      uniform vec3 midColor;
      uniform vec3 bottomColor;
      varying vec3 vWorldPos;
      void main() {
        float h = normalize(vWorldPos).y;
        vec3 col = mix(bottomColor, midColor, smoothstep(-0.2, 0.22, h));
        col = mix(col, topColor, smoothstep(0.2, 0.82, h));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
  return new THREE.Mesh(geom, mat)
}

function createRealisticStudio(): THREE.Group {
  const env = new THREE.Group()

  // Micro-cement architectural floor
  const floor = new THREE.Mesh(
    new THREE.CylinderGeometry(12, 12, 0.1, 64),
    new THREE.MeshStandardMaterial({
      map: createMicrocementTexture(),
      roughness: 0.78,
      metalness: 0.04,
    }),
  )
  floor.position.y = -0.05
  floor.receiveShadow = true
  env.add(floor)

  // Woven architectural linen rug
  const rug = new THREE.Mesh(
    new THREE.CylinderGeometry(3.25, 3.28, 0.018, 64),
    new THREE.MeshStandardMaterial({ map: createLinenRugTexture(), roughness: 0.95, metalness: 0 }),
  )
  rug.position.y = 0.009
  rug.receiveShadow = true
  env.add(rug)

  // Matte architectural plaster curved wall
  const wall = new THREE.Mesh(
    new THREE.CylinderGeometry(6.2, 6.2, 5.4, 48, 1, true, Math.PI * 0.45, Math.PI * 1.25),
    new THREE.MeshStandardMaterial({
      color: '#ecebe8',
      roughness: 0.9,
      metalness: 0.02,
      side: THREE.BackSide,
    }),
  )
  wall.position.y = 2.6
  wall.receiveShadow = true
  env.add(wall)

  // Architectural floor-to-ceiling black steel-framed windows with daylight
  const daylightMat = new THREE.MeshBasicMaterial({ color: '#f8fbff', transparent: true, opacity: 0.94 })
  const steelMat = new THREE.MeshStandardMaterial({ color: '#2b2e33', roughness: 0.35, metalness: 0.72 })
  const beamMat = new THREE.MeshBasicMaterial({
    color: '#ffffff',
    transparent: true,
    opacity: 0.055,
    depthWrite: false,
    side: THREE.DoubleSide,
  })

  for (const ang of [-2.76, -2.2]) {
    const winGroup = new THREE.Group()
    const r = 6.06
    winGroup.position.set(Math.sin(ang) * r, 2.35, Math.cos(ang) * r)
    winGroup.lookAt(0, 2.35, 0)

    const pane = new THREE.Mesh(new THREE.PlaneGeometry(1.42, 3.5), daylightMat)
    winGroup.add(pane)

    // Slim architectural steel frame & mullions
    const leftBar = new THREE.Mesh(new THREE.BoxGeometry(0.05, 3.54, 0.07), steelMat)
    leftBar.position.x = -0.71
    winGroup.add(leftBar)
    const rightBar = new THREE.Mesh(new THREE.BoxGeometry(0.05, 3.54, 0.07), steelMat)
    rightBar.position.x = 0.71
    winGroup.add(rightBar)
    const centerBar = new THREE.Mesh(new THREE.BoxGeometry(0.032, 3.5, 0.05), steelMat)
    winGroup.add(centerBar)
    for (const ty of [-0.55, 0.65, 1.75]) {
      const hBar = new THREE.Mesh(new THREE.BoxGeometry(1.44, 0.035, 0.06), steelMat)
      hBar.position.y = ty
      winGroup.add(hBar)
    }

    const beam = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 5.2), beamMat)
    beam.position.set(0.15, -0.7, 2.4)
    beam.rotation.x = -Math.PI * 0.34
    winGroup.add(beam)

    env.add(winGroup)
  }

  // Modern walnut & matte-black steel bookshelf
  const shelfGroup = new THREE.Group()
  const shelfAng = 2.66
  shelfGroup.position.set(Math.sin(shelfAng) * 5.45, 0, Math.cos(shelfAng) * 5.45)
  shelfGroup.lookAt(0, 0, 0)
  const shelfWalnut = new THREE.MeshStandardMaterial({ color: '#6b4f3a', roughness: 0.56 })
  for (const sx of [-0.96, 0, 0.96]) {
    const upright = new THREE.Mesh(new THREE.BoxGeometry(0.035, 2.55, 0.34), steelMat)
    upright.position.set(sx, 1.28, 0)
    shelfGroup.add(upright)
  }
  const bookTones = ['#394859', '#6e5c4f', '#4b5c55', '#8c867e', '#2c333d', '#a59d91']
  for (let row = 0; row < 4; row++) {
    const y = 0.48 + row * 0.56
    const plank = new THREE.Mesh(new THREE.BoxGeometry(1.98, 0.036, 0.36), shelfWalnut)
    plank.position.set(0, y, 0)
    plank.castShadow = true
    shelfGroup.add(plank)
    for (let b = 0; b < 8; b++) {
      if ((row + b) % 5 === 0) continue
      const bh = 0.24 + ((row * 3 + b * 2) % 4) * 0.032
      const book = new THREE.Mesh(
        new THREE.BoxGeometry(0.045 + (b % 2) * 0.02, bh, 0.21),
        new THREE.MeshStandardMaterial({ color: bookTones[(row * 5 + b) % bookTones.length], roughness: 0.78 }),
      )
      book.position.set(-0.78 + b * 0.21, y + 0.018 + bh / 2, 0.03)
      shelfGroup.add(book)
    }
  }
  env.add(shelfGroup)

  // Realistic minimalist architectural planter (ceramic cylinder + slender stems + angled flat leaves, no cartoon balls)
  const planterMat = new THREE.MeshStandardMaterial({ color: '#dcd9d2', roughness: 0.72 })
  const stemMat = new THREE.MeshStandardMaterial({ color: '#4d4136', roughness: 0.85 })
  const foliageMat = new THREE.MeshStandardMaterial({ color: '#3f5e4d', roughness: 0.58, side: THREE.DoubleSide })
  for (const [px, pz, s] of [[-3.75, -3.55, 1.0], [3.65, -3.5, 0.9]] as const) {
    const plant = new THREE.Group()
    plant.position.set(px, 0, pz)
    plant.scale.setScalar(s)
    const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.26, 0.23, 0.46, 28), planterMat)
    pot.position.y = 0.23
    pot.castShadow = true
    plant.add(pot)

    const branches: [number, number, number, number][] = [
      [0, 1.28, 0.02, 0.1],
      [-0.12, 1.05, 0.08, -0.35],
      [0.14, 1.12, -0.06, 0.32],
    ]
    branches.forEach(([bx, bh, bz, tilt], idx) => {
      const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.022, bh - 0.35, 8), stemMat)
      stem.position.set(bx * 0.5, 0.38 + (bh - 0.35) / 2, bz * 0.5)
      stem.rotation.z = tilt * 0.45
      plant.add(stem)
      for (let l = 0; l < 4; l++) {
        const leaf = new THREE.Mesh(new THREE.CircleGeometry(0.14, 10), foliageMat)
        leaf.scale.set(0.68, 1.35, 1)
        const a = idx * 2.1 + l * 1.55
        leaf.position.set(bx + Math.cos(a) * 0.14, bh - 0.14 + (l % 2) * 0.14, bz + Math.sin(a) * 0.14)
        leaf.rotation.set(-0.65 + (l % 3) * 0.2, a, 0.25)
        leaf.castShadow = true
        plant.add(leaf)
      }
    })
    env.add(plant)
  }

  return env
}

function createRealisticTable(): THREE.Group {
  const group = new THREE.Group()
  const walnut = createWalnutPBR()
  const topMat = new THREE.MeshPhysicalMaterial({
    map: walnut.map,
    bumpMap: walnut.bumpMap,
    bumpScale: 0.006,
    roughnessMap: walnut.roughnessMap,
    roughness: 0.42,
    metalness: 0.04,
    clearcoat: 0.52,
    clearcoatRoughness: 0.22,
    envMapIntensity: 1.15,
  })
  const metalBaseMat = new THREE.MeshPhysicalMaterial({
    color: '#282c33',
    roughness: 0.28,
    metalness: 0.88,
    clearcoat: 0.2,
    envMapIntensity: 1.3,
  })

  // Walnut round conference table (refined chamfered edge)
  const top = new THREE.Mesh(new THREE.CylinderGeometry(1.48, 1.44, 0.065, 72), topMat)
  top.position.y = 0.75
  top.castShadow = true
  top.receiveShadow = true
  group.add(top)

  // Architectural brushed gunmetal tapered pedestal
  const column = new THREE.Mesh(new THREE.CylinderGeometry(0.19, 0.32, 0.69, 40), metalBaseMat)
  column.position.y = 0.37
  column.castShadow = true
  group.add(column)

  const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.66, 0.045, 48), metalBaseMat)
  foot.position.y = 0.022
  foot.receiveShadow = true
  group.add(foot)

  // Recessed brushed-aluminum & physical-glass center roundtable hub
  const hubBase = new THREE.Mesh(
    new THREE.CylinderGeometry(0.24, 0.26, 0.014, 48),
    new THREE.MeshStandardMaterial({ color: '#cfd6df', roughness: 0.2, metalness: 0.78 }),
  )
  hubBase.position.y = 0.788
  group.add(hubBase)

  centerRingMat = new THREE.MeshStandardMaterial({
    color: '#0071e3',
    emissive: '#0071e3',
    emissiveIntensity: 0.32,
    roughness: 0.16,
  })
  const hubRing = new THREE.Mesh(new THREE.TorusGeometry(0.155, 0.011, 14, 48), centerRingMat)
  hubRing.rotation.x = Math.PI / 2
  hubRing.position.y = 0.796
  group.add(hubRing)

  // Suspended modern architectural ring pendant lamp above the table
  const pendantMat = new THREE.MeshStandardMaterial({ color: '#26292f', roughness: 0.3, metalness: 0.85 })
  const pendantRing = new THREE.Mesh(new THREE.TorusGeometry(0.92, 0.022, 16, 64), pendantMat)
  pendantRing.rotation.x = Math.PI / 2
  pendantRing.position.y = 3.15
  group.add(pendantRing)

  const pendantGlow = new THREE.Mesh(
    new THREE.TorusGeometry(0.92, 0.014, 12, 64),
    new THREE.MeshBasicMaterial({ color: '#fff8ec' }),
  )
  pendantGlow.rotation.x = Math.PI / 2
  pendantGlow.position.y = 3.132
  group.add(pendantGlow)

  for (const ang of [0, (Math.PI * 2) / 3, (Math.PI * 4) / 3]) {
    const wire = new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 2.2, 6), pendantMat)
    wire.position.set(Math.cos(ang) * 0.92, 4.25, Math.sin(ang) * 0.92)
    group.add(wire)
  }

  return group
}

// Realistic adult human proportions (non-cartoon: natural head-to-shoulder ratio, tailored silhouette, ergonomic chair)
function createRealisticPerson(role: RoleSnapshot, index: number, total: number): CharacterRig {
  const angle = (index / Math.max(total, 1)) * Math.PI * 2
  const seatRadius = 1.88
  const seatPos = new THREE.Vector3(Math.sin(angle) * seatRadius, 0, Math.cos(angle) * seatRadius)
  const baseRotY = Math.atan2(-seatPos.x, -seatPos.z)

  const group = new THREE.Group()
  group.position.copy(seatPos)
  group.rotation.y = baseRotY
  group.userData = { roleId: role.id }

  const palette = role.type === 'student'
    ? STUDENT_WARDROBE
    : TEACHER_WARDROBES[hashKey(role.id) % TEACHER_WARDROBES.length]

  // --- Modern Ergonomic Leather & Brushed Steel Conference Chair ---
  const metalMat = new THREE.MeshStandardMaterial({ color: '#32363d', roughness: 0.32, metalness: 0.78 })
  const leatherMat = new THREE.MeshStandardMaterial({ color: '#d8d5cf', roughness: 0.62, metalness: 0.04 })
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

  for (const [lx, lz] of [[-0.22, -0.2], [0.22, -0.2], [-0.22, 0.2], [0.22, 0.2]]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.012, 0.46, 10), metalMat)
    leg.position.set(lx, 0.23, lz)
    leg.castShadow = true
    chair.add(leg)
  }
  group.add(chair)

  // --- Seated Lower Body (Realistic Adult Proportions) ---
  const pantsMat = new THREE.MeshStandardMaterial({ color: palette.pants, roughness: 0.82 })
  const shoeMat = new THREE.MeshStandardMaterial({ color: '#272a30', roughness: 0.45 })
  for (const side of [-1, 1]) {
    const thigh = new THREE.Mesh(new THREE.CapsuleGeometry(0.078, 0.34, 8, 14), pantsMat)
    thigh.rotation.x = Math.PI / 2
    thigh.position.set(side * 0.115, 0.55, 0.06)
    group.add(thigh)

    const shin = new THREE.Mesh(new THREE.CapsuleGeometry(0.062, 0.38, 8, 14), pantsMat)
    shin.position.set(side * 0.115, 0.28, 0.25)
    group.add(shin)

    const shoe = new THREE.Mesh(new RoundedBoxGeometry(0.095, 0.062, 0.2, 3, 0.022), shoeMat)
    shoe.position.set(side * 0.115, 0.04, 0.31)
    group.add(shoe)
  }

  // --- Realistic Tailored Upper Torso ---
  const torso = new THREE.Group()
  torso.position.set(0, 0.72, -0.02)
  torso.scale.setScalar(1.24)
  group.add(torso)

  const outerMat = new THREE.MeshPhysicalMaterial({
    color: palette.outer,
    roughness: 0.78,
    metalness: 0.02,
    sheen: 0.45,
    sheenRoughness: 0.72,
    sheenColor: new THREE.Color('#e6ebf2'),
  })
  const innerMat = new THREE.MeshStandardMaterial({ color: palette.inner, roughness: 0.82 })
  const skinMat = new THREE.MeshPhysicalMaterial({
    color: palette.skin,
    roughness: 0.48,
    metalness: 0.0,
    clearcoat: 0.12,
    clearcoatRoughness: 0.48,
    sheen: 0.18,
    sheenColor: new THREE.Color('#ffdcc8'),
  })

  // Natural structured chest & shoulders
  const chest = new THREE.Mesh(new RoundedBoxGeometry(0.44, 0.52, 0.23, 5, 0.09), outerMat)
  chest.position.y = 0.29
  chest.castShadow = true
  torso.add(chest)

  // Subtle shirt V-neck insert
  const shirtPanel = new THREE.Mesh(new THREE.ConeGeometry(0.095, 0.24, 4), innerMat)
  shirtPanel.rotation.x = Math.PI
  shirtPanel.rotation.y = Math.PI / 4
  shirtPanel.position.set(0, 0.44, 0.088)
  torso.add(shirtPanel)

  // Realistic slender neck
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.056, 0.068, 0.14, 16), skinMat)
  neck.position.y = 0.6
  torso.add(neck)

  // --- Realistic Adult Head (Natural 1:3 Head-to-Shoulder Proportion, Subtle Features) ---
  const head = new THREE.Group()
  head.position.set(0, 0.78, 0.01)
  torso.add(head)

  const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.142, 28, 24), skinMat)
  cranium.scale.set(0.86, 1.08, 0.94)
  cranium.castShadow = true
  head.add(cranium)

  // Defined subtle jawline
  const jaw = new THREE.Mesh(new THREE.SphereGeometry(0.102, 18, 14), skinMat)
  jaw.scale.set(0.84, 0.78, 0.85)
  jaw.position.set(0, -0.075, 0.028)
  head.add(jaw)

  // Realistic ears
  for (const side of [-1, 1]) {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.028, 10, 10), skinMat)
    ear.scale.set(0.45, 1.15, 0.72)
    ear.position.set(side * 0.122, -0.008, -0.01)
    head.add(ear)
  }

  // Sculpted nose bridge
  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.018, 0.052, 8), skinMat)
  nose.rotation.x = Math.PI * 0.16
  nose.position.set(0, -0.014, 0.132)
  head.add(nose)

  // Natural understated realistic eyes with physical corneal gloss
  const eyeMat = new THREE.MeshPhysicalMaterial({
    color: '#1b1614',
    roughness: 0.06,
    clearcoat: 1.0,
    clearcoatRoughness: 0.04,
  })
  function buildRealisticEye(side: number): THREE.Mesh {
    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.015, 12, 10), eyeMat)
    eye.scale.set(1.15, 0.88, 0.55)
    eye.position.set(side * 0.046, 0.016, 0.124)
    head.add(eye)
    return eye
  }
  const leftEye = buildRealisticEye(-1)
  const rightEye = buildRealisticEye(1)

  // Natural eyebrows
  const browMat = new THREE.MeshStandardMaterial({ color: palette.hair, roughness: 0.8 })
  const leftBrow = new THREE.Mesh(new THREE.CapsuleGeometry(0.0055, 0.032, 4, 8), browMat)
  leftBrow.rotation.z = Math.PI / 2 - 0.05
  leftBrow.position.set(-0.046, 0.048, 0.124)
  head.add(leftBrow)

  const rightBrow = new THREE.Mesh(new THREE.CapsuleGeometry(0.0055, 0.032, 4, 8), browMat)
  rightBrow.rotation.z = Math.PI / 2 + 0.05
  rightBrow.position.set(0.046, 0.048, 0.124)
  head.add(rightBrow)

  // Subtle realistic mouth
  const mouth = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.0075, 0.028, 4, 8),
    new THREE.MeshStandardMaterial({ color: '#a86b60', roughness: 0.65 }),
  )
  mouth.rotation.z = Math.PI / 2
  mouth.position.set(0, -0.068, 0.118)
  head.add(mouth)

  // Clean natural sculpted hairstyle
  const hairMat = new THREE.MeshStandardMaterial({ color: palette.hair, roughness: 0.68 })
  const hairTop = new THREE.Mesh(new THREE.SphereGeometry(0.148, 24, 18, 0, Math.PI * 2, 0, Math.PI * 0.46), hairMat)
  hairTop.scale.set(0.88, 1.06, 0.96)
  hairTop.position.set(0, 0.016, -0.014)
  hairTop.rotation.x = -0.24
  hairTop.castShadow = true
  head.add(hairTop)

  const hairBack = new THREE.Mesh(new THREE.SphereGeometry(0.138, 18, 14), hairMat)
  hairBack.scale.set(0.88, 0.92, 0.65)
  hairBack.position.set(0, -0.01, -0.06)
  head.add(hairBack)

  if (palette.hairStyle === 'bob') {
    for (const side of [-1, 1]) {
      const lock = new THREE.Mesh(new THREE.CapsuleGeometry(0.036, 0.18, 8, 12), hairMat)
      lock.position.set(side * 0.118, -0.05, -0.032)
      lock.rotation.z = side * 0.1
      head.add(lock)
    }
  } else if (palette.hairStyle === 'parted') {
    const sweep = new THREE.Mesh(new THREE.SphereGeometry(0.065, 14, 10), hairMat)
    sweep.scale.set(1.4, 0.42, 0.85)
    sweep.position.set(-0.032, 0.128, 0.056)
    sweep.rotation.z = 0.2
    head.add(sweep)
  }

  // Thin realistic metal eyeglasses
  if (palette.glasses) {
    const rimMat = new THREE.MeshStandardMaterial({ color: '#2b2d32', metalness: 0.78, roughness: 0.22 })
    for (const side of [-1, 1]) {
      const lensRim = new THREE.Mesh(new THREE.TorusGeometry(0.032, 0.0035, 8, 24), rimMat)
      lensRim.position.set(side * 0.046, 0.015, 0.138)
      head.add(lensRim)
    }
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.028, 0.004, 0.004), rimMat)
    bridge.position.set(0, 0.02, 0.14)
    head.add(bridge)
  }

  // --- Articulated Realistic Arms + Forearms ---
  function buildArm(side: number) {
    const shoulder = new THREE.Group()
    shoulder.position.set(side * 0.25, 0.49, 0.01)
    torso.add(shoulder)

    const upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.054, 0.24, 8, 12), outerMat)
    upper.position.y = -0.13
    upper.castShadow = true
    shoulder.add(upper)

    const forearm = new THREE.Group()
    forearm.position.set(0, -0.26, 0)
    shoulder.add(forearm)

    const lower = new THREE.Mesh(new THREE.CapsuleGeometry(0.044, 0.23, 8, 12), outerMat)
    lower.position.set(0, -0.11, 0.05)
    lower.rotation.x = -0.68
    lower.castShadow = true
    forearm.add(lower)

    const hand = new THREE.Mesh(new THREE.SphereGeometry(0.038, 12, 10), skinMat)
    hand.scale.set(0.85, 0.65, 1.25)
    hand.position.set(0, -0.19, 0.18)
    forearm.add(hand)

    return { shoulder, forearm }
  }

  const leftLimb = buildArm(-1)
  const rightLimb = buildArm(1)

  // --- Photorealistic Tabletop Props (Brushed Aluminum Laptop / Hardcover Notebook + Real Glass Tumbler) ---
  if (role.type === 'student' || index % 2 === 0) {
    const laptopBase = new THREE.Mesh(
      new RoundedBoxGeometry(0.32, 0.01, 0.22, 2, 0.003),
      new THREE.MeshStandardMaterial({ color: '#c8cdd4', metalness: 0.84, roughness: 0.24 }),
    )
    laptopBase.position.set(-0.04, 0.788, 0.92)
    laptopBase.castShadow = true
    group.add(laptopBase)

    const laptopLid = new THREE.Mesh(
      new RoundedBoxGeometry(0.32, 0.21, 0.008, 2, 0.003),
      new THREE.MeshStandardMaterial({ color: '#bfc5cd', metalness: 0.86, roughness: 0.22 }),
    )
    laptopLid.position.set(-0.04, 0.885, 1.04)
    laptopLid.rotation.x = -0.22
    laptopLid.castShadow = true
    group.add(laptopLid)
  } else {
    const notebook = new THREE.Mesh(
      new RoundedBoxGeometry(0.28, 0.016, 0.2, 2, 0.004),
      new THREE.MeshStandardMaterial({ color: '#f3f1ec', roughness: 0.78 }),
    )
    notebook.position.set(-0.04, 0.792, 0.94)
    notebook.rotation.y = 0.06
    notebook.receiveShadow = true
    group.add(notebook)

    const pen = new THREE.Mesh(
      new THREE.CylinderGeometry(0.006, 0.006, 0.16, 8),
      new THREE.MeshStandardMaterial({ color: '#2b2f36', metalness: 0.78, roughness: 0.2 }),
    )
    pen.rotation.z = Math.PI / 2
    pen.rotation.y = 0.32
    pen.position.set(0.08, 0.805, 0.94)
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
  glassCup.position.set(0.22, 0.828, 0.9)
  group.add(glassCup)

  // Subtle floor focus ring & understated emotion aura
  const ringMaterial = new THREE.MeshBasicMaterial({
    color: '#0071e3',
    transparent: true,
    opacity: 0.14,
  })
  const floorRing = new THREE.Mesh(new THREE.RingGeometry(0.4, 0.45, 36), ringMaterial)
  floorRing.rotation.x = -Math.PI / 2
  floorRing.position.set(0, 0.025, -0.05)
  group.add(floorRing)

  const auraMaterial = new THREE.MeshBasicMaterial({
    color: '#5fb2f2',
    transparent: true,
    opacity: 0,
  })
  const emotionAura = new THREE.Mesh(new THREE.RingGeometry(0.46, 0.56, 36), auraMaterial)
  emotionAura.rotation.x = -Math.PI / 2
  emotionAura.position.set(0, 0.024, -0.05)
  group.add(emotionAura)

  return {
    group,
    seatPos,
    baseRotY,
    torso,
    head,
    leftEye,
    rightEye,
    leftBrow,
    rightBrow,
    mouth,
    leftArm: leftLimb.shoulder,
    rightArm: rightLimb.shoulder,
    leftForearm: leftLimb.forearm,
    rightForearm: rightLimb.forearm,
    ringMaterial,
    auraMaterial,
    phase: index * 1.45,
    enterProgress: 0,
    enteredAt: performance.now(),
    blinkTimer: 2 + (index % 3) * 1.1,
    lookYaw: 0,
  }
}

function disposeObject(root: THREE.Object3D) {
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      obj.geometry.dispose()
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material]
      mats.forEach((m) => m.dispose())
    }
  })
}

function rebuildPeople() {
  if (!peopleGroup) return
  for (const entry of people.values()) {
    disposeObject(entry.group)
    peopleGroup.remove(entry.group)
  }
  people.clear()

  props.roles.forEach((role, index) => {
    const rig = createRealisticPerson(role, index, props.roles.length)
    rig.group.scale.setScalar(0.01)
    peopleGroup.add(rig.group)
    people.set(role.id, rig)
  })
  rebuildCollaborationArc()
}

function currentAzimuth() {
  return Math.atan2(camera.position.x, camera.position.z)
}

function cameraPresetForMode(mode: StageCameraMode) {
  if (mode === 'student-third-person') {
    return { azimuth: 0.14, radius: 5.9, y: 2.85, targetY: 0.96, fov: 42 }
  }
  if (mode === 'setup-invite') {
    return { azimuth: 0.34, radius: 6.6, y: 3.35, targetY: 1.05, fov: 44 }
  }
  const az = props.sceneKey === 'setup'
    ? TABLE_AZIMUTHS[0]
    : TABLE_AZIMUTHS[1 + (hashKey(props.sceneKey) % (TABLE_AZIMUTHS.length - 1))]
  return { azimuth: az, radius: 6.45, y: 3.2, targetY: 1.02, fov: 43 }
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
    anchor.copy(rig.group.position)
    anchor.y = 1.66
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
      const clampedTop = Math.min(height - 230, Math.max(66, speaker.headY - 46))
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

function rebuildCollaborationArc() {
  if (!tableGroup) return
  if (arcMesh) {
    tableGroup.remove(arcMesh)
    arcMesh.geometry.dispose()
    arcMesh = null
  }
  if (arcOrb) {
    tableGroup.remove(arcOrb)
    arcOrb.geometry.dispose()
    arcOrb = null
  }
  arcCurve = null
  if (!props.linkFromRoleId || !props.linkToRoleId || props.linkFromRoleId === props.linkToRoleId) return
  const fromEntry = people.get(props.linkFromRoleId)
  const toEntry = people.get(props.linkToRoleId)
  if (!fromEntry || !toEntry) return

  const start = fromEntry.seatPos.clone().setY(1.32)
  const end = toEntry.seatPos.clone().setY(1.32)
  const mid = start.clone().add(end).multiplyScalar(0.5)
  mid.y = 1.92

  arcCurve = new THREE.QuadraticBezierCurve3(start, mid, end)
  const geom = new THREE.TubeGeometry(arcCurve, 32, 0.014, 8, false)
  if (!arcMaterial) {
    arcMaterial = new THREE.MeshBasicMaterial({
      color: '#4ea3f8',
      transparent: true,
      opacity: 0,
      depthWrite: false,
    })
  }
  arcMesh = new THREE.Mesh(geom, arcMaterial)
  tableGroup.add(arcMesh)

  arcOrb = new THREE.Mesh(
    new THREE.SphereGeometry(0.042, 12, 10),
    new THREE.MeshBasicMaterial({ color: '#9ed6ff', transparent: true, opacity: 0.85 }),
  )
  tableGroup.add(arcOrb)
  arcTriggerTime = performance.now()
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

  if (centerRingMat) {
    const targetEmissive = props.activeRoleId ? 0.48 + Math.sin(time * 0.005) * 0.14 : 0.22
    centerRingMat.emissiveIntensity += (targetEmissive - centerRingMat.emissiveIntensity) * 0.08
  }

  if (arcMesh && arcMaterial && arcOrb && arcCurve) {
    const age = (time - arcTriggerTime) / 1000
    if (age < 0.25) arcMaterial.opacity = (age / 0.25) * 0.55
    else if (age < 2.2) arcMaterial.opacity = Math.max(0, 0.55 * (1 - (age - 0.25) / 1.95))
    else arcMaterial.opacity = 0

    const orbT = Math.min(1, age / 1.35)
    arcCurve.getPoint(orbT, arcOrb.position)
    arcOrb.visible = age < 1.5
  }

  const tSec = time * 0.001
  for (const [roleId, rig] of people) {
    if (rig.enterProgress < 1) {
      rig.enterProgress = Math.min(1, rig.enterProgress + 0.065)
      const s = 1 - Math.pow(1 - rig.enterProgress, 3)
      rig.group.scale.setScalar(0.01 + s * 0.99)
    }

    const action = resolveAction(roleId, rig, time)
    const emotion = props.roleEmotions[roleId] ?? 'neutral'
    const p = tSec + rig.phase

    const blinkCycle = (tSec + rig.blinkTimer) % 4.3
    const blinkScale = blinkCycle > 4.12 ? Math.max(0.12, Math.abs(Math.cos((blinkCycle - 4.12) * 17))) : 0.88
    rig.leftEye.scale.y = blinkScale
    rig.rightEye.scale.y = blinkScale

    // Two-person natural eye contact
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
        targetYaw = Math.max(-0.48, Math.min(0.48, rel))
      }
    }
    rig.lookYaw += (targetYaw - rig.lookYaw) * 0.08

    let torsoPitch = 0.02 + Math.sin(p * 1.3) * 0.012
    let headPitch = Math.sin(p * 1.0) * 0.022
    let headRoll = Math.sin(p * 0.65) * 0.018
    let lArmX = -0.42
    let rArmX = -0.42
    let lArmZ = 0.08
    let rArmZ = -0.08
    let mouthScaleY = 0.55
    let browLift = 0

    if (action === 'speaking') {
      torsoPitch = 0.09 + Math.sin(p * 3.1) * 0.022
      headPitch = Math.sin(p * 4.8) * 0.05
      headRoll = Math.sin(p * 2.4) * 0.038
      lArmX = -0.78 + Math.sin(p * 3.8) * 0.16
      rArmX = -0.82 + Math.cos(p * 3.4) * 0.18
      lArmZ = 0.18 + Math.sin(p * 2.1) * 0.08
      rArmZ = -0.18 - Math.cos(p * 2.1) * 0.08
      mouthScaleY = 0.7 + Math.abs(Math.sin(p * 8.8)) * 1.2
      browLift = 0.008
    } else if (action === 'thinking') {
      torsoPitch = 0.05
      headPitch = -0.07 + Math.sin(p * 1.1) * 0.022
      headRoll = 0.12
      rArmX = -1.28
      rArmZ = 0.2
      lArmX = -0.48
      browLift = -0.008
      mouthScaleY = 0.42
    } else if (action === 'nodding') {
      torsoPitch = 0.05
      headPitch = 0.05 + Math.sin(p * 4.0) * 0.09
      browLift = 0.004
    } else if (action === 'raising_hand') {
      torsoPitch = 0.07
      rArmX = -2.15 + Math.sin(p * 2.8) * 0.06
      rArmZ = -0.14
      browLift = 0.01
    } else if (action === 'writing') {
      torsoPitch = 0.14
      headPitch = 0.2
      rArmX = -0.7 + Math.sin(p * 7.0) * 0.06
      rArmZ = 0.12 + Math.cos(p * 7.0) * 0.05
    } else if (action === 'greeting') {
      torsoPitch = 0.04
      headRoll = -0.06
      rArmX = -1.95
      rArmZ = -0.35 + Math.sin(p * 8.2) * 0.2
      mouthScaleY = 1.0
    } else if (action === 'celebrating') {
      torsoPitch = -0.02
      headPitch = -0.05
      lArmX = -1.55 + Math.sin(p * 4.2) * 0.1
      rArmX = -1.55 + Math.cos(p * 4.2) * 0.1
      mouthScaleY = 1.1
      browLift = 0.012
    }

    rig.torso.rotation.x += (torsoPitch - rig.torso.rotation.x) * 0.12
    rig.torso.rotation.y += (rig.lookYaw * 0.35 - rig.torso.rotation.y) * 0.1
    rig.head.rotation.x += (headPitch - rig.head.rotation.x) * 0.14
    rig.head.rotation.y += (rig.lookYaw * 0.65 - rig.head.rotation.y) * 0.12
    rig.head.rotation.z += (headRoll - rig.head.rotation.z) * 0.12
    rig.leftArm.rotation.x += (lArmX - rig.leftArm.rotation.x) * 0.14
    rig.rightArm.rotation.x += (rArmX - rig.rightArm.rotation.x) * 0.14
    rig.leftArm.rotation.z += (lArmZ - rig.leftArm.rotation.z) * 0.14
    rig.rightArm.rotation.z += (rArmZ - rig.rightArm.rotation.z) * 0.14
    rig.mouth.scale.y += (mouthScaleY - rig.mouth.scale.y) * 0.24
    rig.leftBrow.position.y = 0.048 + browLift
    rig.rightBrow.position.y = 0.048 + browLift

    const isActive = props.activeRoleId === roleId || props.thinkingRoleId === roleId
    const targetRing = isActive ? 0.52 + Math.sin(p * 4.2) * 0.16 : 0.1
    rig.ringMaterial.opacity += (targetRing - rig.ringMaterial.opacity) * 0.12

    const targetAura = emotion === 'inspired' ? 0.26 + Math.sin(p * 3.5) * 0.1 : emotion === 'warm' ? 0.15 : 0
    rig.auraMaterial.opacity += (targetAura - rig.auraMaterial.opacity) * 0.1
  }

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

onMounted(() => {
  if (!host.value) return
  const width = host.value.clientWidth || 390
  const height = host.value.clientHeight || 844

  scene = new THREE.Scene()
  scene.fog = new THREE.FogExp2('#e9edf2', 0.024)
  scene.add(createSkyDome())

  camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 60)
  const preset = cameraPresetForMode(props.cameraMode)
  camera.position.set(Math.sin(preset.azimuth) * preset.radius, preset.y, Math.cos(preset.azimuth) * preset.radius)

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
  renderer.setSize(width, height)
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.06
  host.value.appendChild(renderer.domElement)

  // Photorealistic studio environment reflections (IBL via PMREMGenerator + RoomEnvironment)
  const pmrem = new THREE.PMREMGenerator(renderer)
  const roomEnv = new RoomEnvironment()
  scene.environment = pmrem.fromScene(roomEnv, 0.04).texture
  roomEnv.dispose()
  pmrem.dispose()

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.enablePan = false
  controls.minDistance = 3.4
  controls.maxDistance = 9.2
  controls.minPolarAngle = 0.35
  controls.maxPolarAngle = Math.PI / 2 - 0.1
  controls.target.set(0, preset.targetY, 0)
  controls.update()

  // Natural Architectural Daylight Studio Lighting
  const hemi = new THREE.HemisphereLight('#eef4fc', '#d9d3c9', 1.12)
  scene.add(hemi)

  const windowSun = new THREE.DirectionalLight('#fffaf2', 1.75)
  windowSun.position.set(-5.4, 8.2, 4.4)
  windowSun.castShadow = true
  windowSun.shadow.mapSize.set(2048, 2048)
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

  scene.add(createRealisticStudio())
  tableGroup = createRealisticTable()
  scene.add(tableGroup)

  peopleGroup = new THREE.Group()
  scene.add(peopleGroup)
  rebuildPeople()

  introSettled.value = true

  renderer.domElement.addEventListener('pointerdown', onPointerDown)
  renderer.domElement.addEventListener('pointerup', onPointerUp)
  renderer.domElement.addEventListener('pointermove', onPointerMove)

  resizeObserver = new ResizeObserver(handleResize)
  resizeObserver.observe(host.value)

  frameId = requestAnimationFrame(animate)
})

watch(() => props.roles, () => {
  rebuildPeople()
  nextTick(updateLabels)
}, { deep: true })

watch(() => [props.cameraMode, props.sceneKey], () => {
  startCameraTransition(920, false)
})

watch(() => props.flyInToken, (val, prev) => {
  if (val && val !== prev) {
    startCinematicFlyIn()
  }
})

watch(() => [props.linkFromRoleId, props.linkToRoleId], () => {
  rebuildCollaborationArc()
})

onUnmounted(() => {
  cancelAnimationFrame(frameId)
  resizeObserver?.disconnect()
  controls?.dispose()
  finishCinematicFlyIn()
  if (renderer) {
    renderer.domElement.removeEventListener('pointerdown', onPointerDown)
    renderer.domElement.removeEventListener('pointerup', onPointerUp)
    renderer.domElement.removeEventListener('pointermove', onPointerMove)
    disposeObject(scene)
    renderer.dispose()
    renderer.domElement.remove()
  }
  people.clear()
  labelElements.clear()
  lineElements.clear()
})
</script>

<template>
  <div ref="host" class="roundtable-scene" :class="{ 'is-flyin-active': flyInActive }" role="region" aria-label="写实三维师生圆桌">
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
