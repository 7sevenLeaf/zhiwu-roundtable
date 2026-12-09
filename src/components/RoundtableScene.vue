<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import type {
  CharacterAction,
  CharacterEmotion,
  StageCameraMode,
  StageSpeechBubble,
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
  emotionGroup: THREE.Group
  steamPuffs: THREE.Mesh[]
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

// Warm animated-film character wardrobe palettes (Pixar/Ghibli-inspired soft natural tones)
const STUDENT_WARDROBE = {
  skin: '#f6d2b8',
  blush: '#ee9b8a',
  hair: '#2b2523',
  shirt: '#5b8fd9',
  collar: '#f8fafc',
  pants: '#3a4b63',
  glasses: false,
  hairStyle: 'short' as const,
}

const TEACHER_WARDROBES = [
  {
    skin: '#f4cfb4',
    blush: '#ea9888',
    hair: '#3a3432',
    shirt: '#465e7e',
    collar: '#fdfbf7',
    pants: '#2e3a4a',
    glasses: true,
    hairStyle: 'parted' as const,
  },
  {
    skin: '#f5d4bc',
    blush: '#ec9c8e',
    hair: '#262120',
    shirt: '#5e8677',
    collar: '#f7f5f0',
    pants: '#36413d',
    glasses: false,
    hairStyle: 'short' as const,
  },
  {
    skin: '#f7d8c2',
    blush: '#f0a092',
    hair: '#3e2c24',
    shirt: '#c48d69',
    collar: '#fffaf4',
    pants: '#4c3e35',
    glasses: false,
    hairStyle: 'bob' as const,
  },
  {
    skin: '#f3ccb0',
    blush: '#e89686',
    hair: '#2f2b2a',
    shirt: '#6e658f',
    collar: '#f9f8fc',
    pants: '#383448',
    glasses: true,
    hairStyle: 'parted' as const,
  },
  {
    skin: '#f6d6bf',
    blush: '#ef9e90',
    hair: '#352620',
    shirt: '#4c7c9b',
    collar: '#f6fafd',
    pants: '#2f404d',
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

function createWoodTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 512
  c.height = 512
  const ctx = c.getContext('2d')!
  const grad = ctx.createRadialGradient(256, 256, 18, 256, 256, 260)
  grad.addColorStop(0, '#e3c7a2')
  grad.addColorStop(0.55, '#d5b287')
  grad.addColorStop(1, '#c39c6f')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, 512, 512)

  // Subtle organic wood grain streaks
  ctx.strokeStyle = 'rgba(138, 96, 52, 0.08)'
  for (let i = 0; i < 64; i++) {
    const y = (i / 64) * 512
    ctx.lineWidth = 1 + (i % 3)
    ctx.beginPath()
    ctx.moveTo(0, y)
    for (let x = 0; x <= 512; x += 32) {
      ctx.lineTo(x, y + Math.sin(x * 0.018 + i * 0.45) * 4.5)
    }
    ctx.stroke()
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.wrapS = THREE.RepeatWrapping
  tex.wrapT = THREE.RepeatWrapping
  return tex
}

function createRugTexture(): THREE.CanvasTexture {
  const c = document.createElement('canvas')
  c.width = 256
  c.height = 256
  const ctx = c.getContext('2d')!
  ctx.fillStyle = '#efeae1'
  ctx.fillRect(0, 0, 256, 256)
  ctx.strokeStyle = 'rgba(180, 165, 145, 0.16)'
  ctx.lineWidth = 2
  for (let r = 18; r < 126; r += 14) {
    ctx.beginPath()
    ctx.arc(128, 128, r, 0, Math.PI * 2)
    ctx.stroke()
  }
  const tex = new THREE.CanvasTexture(c)
  tex.colorSpace = THREE.SRGBColorSpace
  return tex
}

function createSkyDome(): THREE.Mesh {
  const geom = new THREE.SphereGeometry(26, 32, 20)
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      topColor: { value: new THREE.Color('#d2e4f8') },
      midColor: { value: new THREE.Color('#edf3fa') },
      bottomColor: { value: new THREE.Color('#f7efe5') },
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
        vec3 col = mix(bottomColor, midColor, smoothstep(-0.25, 0.2, h));
        col = mix(col, topColor, smoothstep(0.18, 0.78, h));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  })
  return new THREE.Mesh(geom, mat)
}

function createStudioEnvironment(): THREE.Group {
  const env = new THREE.Group()

  // Warm wood floor disc
  const floor = new THREE.Mesh(
    new THREE.CylinderGeometry(11.5, 11.5, 0.12, 64),
    new THREE.MeshStandardMaterial({ color: '#ede6dc', roughness: 0.88, metalness: 0.02 }),
  )
  floor.position.y = -0.06
  floor.receiveShadow = true
  env.add(floor)

  // Soft woven rug under the roundtable
  const rug = new THREE.Mesh(
    new THREE.CylinderGeometry(3.55, 3.6, 0.024, 64),
    new THREE.MeshStandardMaterial({ map: createRugTexture(), roughness: 0.96, metalness: 0 }),
  )
  rug.position.y = 0.012
  rug.receiveShadow = true
  env.add(rug)

  // Gentle curved studio backdrop wall (cozy sunlit salon enclosing the roundtable)
  const wallMat = new THREE.MeshStandardMaterial({
    color: '#f6f1e9',
    roughness: 0.92,
    metalness: 0,
    side: THREE.BackSide,
  })
  const wall = new THREE.Mesh(
    new THREE.CylinderGeometry(6.1, 6.1, 5.2, 48, 1, true, Math.PI * 0.45, Math.PI * 1.25),
    wallMat,
  )
  wall.position.y = 2.5
  wall.receiveShadow = true
  env.add(wall)

  // Soft arched window frames + sunbeams on the back-left wall
  const windowLightMat = new THREE.MeshBasicMaterial({ color: '#fffbf2', transparent: true, opacity: 0.92 })
  const frameMat = new THREE.MeshStandardMaterial({ color: '#cfa980', roughness: 0.65 })
  const beamMat = new THREE.MeshBasicMaterial({
    color: '#fff4dc',
    transparent: true,
    opacity: 0.09,
    depthWrite: false,
    side: THREE.DoubleSide,
  })

  for (const ang of [-2.75, -2.18]) {
    const winGroup = new THREE.Group()
    const r = 5.95
    winGroup.position.set(Math.sin(ang) * r, 2.25, Math.cos(ang) * r)
    winGroup.lookAt(0, 2.25, 0)

    const pane = new THREE.Mesh(new THREE.PlaneGeometry(1.38, 2.35), windowLightMat)
    winGroup.add(pane)
    const arch = new THREE.Mesh(new THREE.CircleGeometry(0.69, 24, 0, Math.PI), windowLightMat)
    arch.position.y = 1.17
    winGroup.add(arch)

    const mullionV = new THREE.Mesh(new THREE.BoxGeometry(0.06, 2.95, 0.08), frameMat)
    mullionV.position.y = 0.32
    winGroup.add(mullionV)
    const mullionH = new THREE.Mesh(new THREE.BoxGeometry(1.44, 0.06, 0.08), frameMat)
    mullionH.position.y = 0.16
    winGroup.add(mullionH)

    // Subtle volumetric sunbeam cone slanting into the room
    const beam = new THREE.Mesh(new THREE.ConeGeometry(1.75, 5.6, 16, 1, true), beamMat)
    beam.position.set(0.2, -0.95, 2.35)
    beam.rotation.x = Math.PI * 0.38
    winGroup.add(beam)

    env.add(winGroup)
  }

  // Stylized warm wooden bookshelf on back-right
  const shelfGroup = new THREE.Group()
  const shelfAng = 2.68
  shelfGroup.position.set(Math.sin(shelfAng) * 5.4, 0, Math.cos(shelfAng) * 5.4)
  shelfGroup.lookAt(0, 0, 0)
  const shelfWood = new THREE.MeshStandardMaterial({ color: '#c49b70', roughness: 0.65 })
  const shelfBack = new THREE.Mesh(new RoundedBoxGeometry(2.05, 2.65, 0.36, 3, 0.05), shelfWood)
  shelfBack.position.y = 1.32
  shelfBack.castShadow = true
  shelfGroup.add(shelfBack)

  const bookColors = ['#5b8fd9', '#d98a6c', '#6e9c88', '#e5c07b', '#8e7cc3', '#d4a373']
  for (let row = 0; row < 4; row++) {
    const y = 0.5 + row * 0.58
    const plank = new THREE.Mesh(new THREE.BoxGeometry(1.92, 0.055, 0.4), shelfWood)
    plank.position.set(0, y, 0.05)
    shelfGroup.add(plank)
    for (let b = 0; b < 7; b++) {
      const bh = 0.3 + ((row * 5 + b * 3) % 4) * 0.04
      const book = new THREE.Mesh(
        new RoundedBoxGeometry(0.16, bh, 0.22, 2, 0.02),
        new THREE.MeshStandardMaterial({
          color: bookColors[(row * 3 + b) % bookColors.length],
          roughness: 0.72,
        }),
      )
      book.position.set(-0.72 + b * 0.23, y + 0.03 + bh / 2, 0.08)
      shelfGroup.add(book)
    }
  }
  env.add(shelfGroup)

  // Two cute stylized indoor potted plants (Pixar-style rounded foliage)
  const potMat = new THREE.MeshStandardMaterial({ color: '#e6dfd5', roughness: 0.78 })
  const leafMat = new THREE.MeshStandardMaterial({ color: '#5f9678', roughness: 0.62 })
  const leafLightMat = new THREE.MeshStandardMaterial({ color: '#79b08f', roughness: 0.6 })
  for (const [px, pz, s] of [[-3.85, -3.55, 1.05], [3.65, -3.45, 0.94]] as const) {
    const plant = new THREE.Group()
    plant.position.set(px, 0, pz)
    plant.scale.setScalar(s)
    const pot = new THREE.Mesh(new THREE.CylinderGeometry(0.34, 0.25, 0.52, 20), potMat)
    pot.position.y = 0.26
    pot.castShadow = true
    plant.add(pot)
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.05, 0.9, 10), new THREE.MeshStandardMaterial({ color: '#7e6550', roughness: 0.8 }))
    stem.position.y = 0.85
    plant.add(stem)
    const leafCoords: [number, number, number, number][] = [
      [0, 1.48, 0, 0.34],
      [-0.24, 1.26, 0.14, 0.26],
      [0.24, 1.22, -0.1, 0.27],
      [0.06, 1.12, 0.24, 0.23],
      [-0.16, 1.38, -0.18, 0.24],
    ]
    leafCoords.forEach(([lx, ly, lz, lr], idx) => {
      const foliage = new THREE.Mesh(new THREE.SphereGeometry(lr, 16, 14), idx % 2 === 0 ? leafMat : leafLightMat)
      foliage.scale.set(1.1, 0.82, 1.1)
      foliage.position.set(lx, ly, lz)
      foliage.castShadow = true
      plant.add(foliage)
    })
    env.add(plant)
  }

  return env
}

function createTable(): THREE.Group {
  const group = new THREE.Group()
  const woodTex = createWoodTexture()
  const topMat = new THREE.MeshPhysicalMaterial({
    map: woodTex,
    roughness: 0.38,
    metalness: 0.02,
    clearcoat: 0.28,
    clearcoatRoughness: 0.32,
  })
  const edgeMat = new THREE.MeshStandardMaterial({ color: '#b78c5d', roughness: 0.48 })
  const baseMat = new THREE.MeshStandardMaterial({ color: '#b58d63', roughness: 0.56 })

  // Warm beveled round tabletop (balanced proportion so seated characters sit proudly visible above tabletop)
  const top = new THREE.Mesh(new THREE.CylinderGeometry(1.48, 1.45, 0.1, 64), topMat)
  top.position.y = 0.74
  top.castShadow = true
  top.receiveShadow = true
  group.add(top)

  // Soft chamfered rim ring
  const rim = new THREE.Mesh(new THREE.TorusGeometry(1.46, 0.048, 14, 64), edgeMat)
  rim.rotation.x = Math.PI / 2
  rim.position.y = 0.74
  group.add(rim)

  // Sculpted warm wooden pedestal
  const column = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.38, 0.66, 36), baseMat)
  column.position.y = 0.36
  column.castShadow = true
  group.add(column)

  const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.62, 0.7, 0.08, 40), baseMat)
  foot.position.y = 0.04
  foot.receiveShadow = true
  group.add(foot)

  // Center luminous frosted-glass roundtable hub
  const hubBase = new THREE.Mesh(
    new THREE.CylinderGeometry(0.26, 0.3, 0.026, 36),
    new THREE.MeshStandardMaterial({ color: '#f4f7fb', roughness: 0.25, metalness: 0.12 }),
  )
  hubBase.position.y = 0.804
  group.add(hubBase)

  centerRingMat = new THREE.MeshStandardMaterial({
    color: '#0071e3',
    emissive: '#0071e3',
    emissiveIntensity: 0.32,
    roughness: 0.22,
  })
  const hubRing = new THREE.Mesh(new THREE.TorusGeometry(0.165, 0.02, 14, 36), centerRingMat)
  hubRing.rotation.x = Math.PI / 2
  hubRing.position.y = 0.82
  group.add(hubRing)

  const hubCore = new THREE.Mesh(
    new THREE.CylinderGeometry(0.095, 0.095, 0.024, 28),
    new THREE.MeshPhysicalMaterial({
      color: '#ffffff',
      roughness: 0.15,
      transmission: 0.45,
      thickness: 0.2,
    }),
  )
  hubCore.position.y = 0.818
  group.add(hubCore)

  return group
}

function createEmotionAccessory(emotion: CharacterEmotion): THREE.Group {
  const g = new THREE.Group()
  if (emotion === 'inspired') {
    const starMat = new THREE.MeshStandardMaterial({
      color: '#ffd166',
      emissive: '#ffbe3b',
      emissiveIntensity: 0.65,
      roughness: 0.2,
    })
    const sparkMat = new THREE.MeshStandardMaterial({
      color: '#5fb2f2',
      emissive: '#0071e3',
      emissiveIntensity: 0.55,
      roughness: 0.2,
    })
    for (let i = 0; i < 4; i++) {
      const oct = new THREE.Mesh(new THREE.OctahedronGeometry(i === 0 ? 0.068 : 0.044, 0), i % 2 === 0 ? starMat : sparkMat)
      const a = (i / 4) * Math.PI * 2
      oct.position.set(Math.cos(a) * 0.22, 0.16 + (i % 2) * 0.12, Math.sin(a) * 0.14)
      g.add(oct)
    }
  } else if (emotion === 'curious') {
    const orbMat = new THREE.MeshStandardMaterial({
      color: '#7cc4fa',
      emissive: '#0071e3',
      emissiveIntensity: 0.4,
      roughness: 0.2,
    })
    for (let i = 0; i < 3; i++) {
      const orb = new THREE.Mesh(new THREE.SphereGeometry(0.028 + i * 0.012, 12, 10), orbMat)
      orb.position.set(0.18 + i * 0.05, 0.06 + i * 0.1, 0)
      g.add(orb)
    }
  } else if (emotion === 'warm') {
    const halo = new THREE.Mesh(
      new THREE.TorusGeometry(0.24, 0.015, 10, 28),
      new THREE.MeshBasicMaterial({ color: '#ffd89b', transparent: true, opacity: 0.65 }),
    )
    halo.rotation.x = Math.PI / 2
    halo.position.y = 0.24
    g.add(halo)
  }
  return g
}

function createStylizedCharacter(role: RoleSnapshot, index: number, total: number): CharacterRig {
  const angle = (index / Math.max(total, 1)) * Math.PI * 2
  const seatRadius = 1.98
  const seatPos = new THREE.Vector3(Math.sin(angle) * seatRadius, 0, Math.cos(angle) * seatRadius)
  const baseRotY = Math.atan2(-seatPos.x, -seatPos.z)

  const group = new THREE.Group()
  group.position.copy(seatPos)
  group.rotation.y = baseRotY
  group.userData = { roleId: role.id }

  const palette = role.type === 'student'
    ? STUDENT_WARDROBE
    : TEACHER_WARDROBES[hashKey(role.id) % TEACHER_WARDROBES.length]

  // --- Cozy Rounded Wooden + Upholstered Chair ---
  const chairWood = new THREE.MeshStandardMaterial({ color: '#c49d73', roughness: 0.58 })
  const cushionMat = new THREE.MeshStandardMaterial({ color: '#f3efe9', roughness: 0.85 })
  const chair = new THREE.Group()
  chair.position.z = -0.14
  const seat = new THREE.Mesh(new RoundedBoxGeometry(0.62, 0.1, 0.58, 4, 0.045), cushionMat)
  seat.position.y = 0.44
  seat.castShadow = true
  chair.add(seat)

  const backRest = new THREE.Mesh(new RoundedBoxGeometry(0.6, 0.54, 0.1, 4, 0.045), cushionMat)
  backRest.position.set(0, 0.74, -0.25)
  backRest.rotation.x = -0.08
  backRest.castShadow = true
  chair.add(backRest)

  for (const [lx, lz] of [[-0.23, -0.21], [0.23, -0.21], [-0.23, 0.21], [0.23, 0.21]]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.02, 0.44, 10), chairWood)
    leg.position.set(lx, 0.22, lz)
    leg.castShadow = true
    chair.add(leg)
  }
  group.add(chair)

  // --- Seated Lower Body ---
  const pantsMat = new THREE.MeshStandardMaterial({ color: palette.pants, roughness: 0.78 })
  const shoeMat = new THREE.MeshStandardMaterial({ color: '#e9edf2', roughness: 0.65 })
  for (const side of [-1, 1]) {
    const thigh = new THREE.Mesh(new THREE.CapsuleGeometry(0.085, 0.26, 8, 12), pantsMat)
    thigh.rotation.x = Math.PI / 2
    thigh.position.set(side * 0.125, 0.54, 0.06)
    group.add(thigh)

    const shin = new THREE.Mesh(new THREE.CapsuleGeometry(0.072, 0.3, 8, 12), pantsMat)
    shin.position.set(side * 0.125, 0.28, 0.22)
    group.add(shin)

    const shoe = new THREE.Mesh(new RoundedBoxGeometry(0.11, 0.075, 0.18, 3, 0.03), shoeMat)
    shoe.position.set(side * 0.125, 0.06, 0.27)
    group.add(shoe)
  }

  // --- Articulated Torso (Breathing, Leaning, Turning) ---
  const torso = new THREE.Group()
  torso.position.set(0, 0.7, -0.02)
  torso.scale.setScalar(1.22)
  group.add(torso)

  const shirtMat = new THREE.MeshPhysicalMaterial({
    color: palette.shirt,
    roughness: 0.62,
    sheen: 0.35,
    sheenRoughness: 0.65,
    sheenColor: new THREE.Color('#ffffff'),
  })
  const collarMat = new THREE.MeshStandardMaterial({ color: palette.collar, roughness: 0.7 })
  const skinMat = new THREE.MeshPhysicalMaterial({
    color: palette.skin,
    roughness: 0.46,
    clearcoat: 0.08,
    clearcoatRoughness: 0.55,
  })

  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.21, 0.26, 12, 20), shirtMat)
  body.scale.set(1.06, 1.0, 0.84)
  body.position.y = 0.24
  body.castShadow = true
  torso.add(body)

  // Soft collar / scarf detail
  const collar = new THREE.Mesh(new THREE.TorusGeometry(0.12, 0.036, 10, 22), collarMat)
  collar.rotation.x = Math.PI / 2 + 0.12
  collar.position.set(0, 0.46, 0.02)
  torso.add(collar)

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.076, 0.11, 14), skinMat)
  neck.position.y = 0.5
  torso.add(neck)

  // --- Expressive Animated-Film Head ---
  const head = new THREE.Group()
  head.position.set(0, 0.68, 0.02)
  torso.add(head)

  const cranium = new THREE.Mesh(new THREE.SphereGeometry(0.225, 28, 24), skinMat)
  cranium.scale.set(0.96, 1.04, 0.94)
  cranium.castShadow = true
  head.add(cranium)

  // Cute ears
  for (const side of [-1, 1]) {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.045, 12, 10), skinMat)
    ear.position.set(side * 0.21, -0.01, -0.01)
    ear.scale.set(0.65, 1.0, 0.8)
    head.add(ear)
  }

  // Soft warm cheeks (blush)
  const blushMat = new THREE.MeshBasicMaterial({ color: palette.blush, transparent: true, opacity: 0.34 })
  for (const side of [-1, 1]) {
    const cheek = new THREE.Mesh(new THREE.CircleGeometry(0.04, 16), blushMat)
    cheek.position.set(side * 0.115, -0.038, 0.19)
    cheek.rotation.y = side * 0.42
    head.add(cheek)
  }

  // Small cute nose
  const nose = new THREE.Mesh(new THREE.SphereGeometry(0.024, 12, 10), skinMat)
  nose.position.set(0, -0.012, 0.214)
  head.add(nose)

  // Luminous Pixar-style eyes with white sclera, dark iris, and bright catchlight
  const eyeWhiteMat = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.15 })
  const irisMat = new THREE.MeshStandardMaterial({ color: '#241c1a', roughness: 0.12 })
  const catchlightMat = new THREE.MeshBasicMaterial({ color: '#ffffff' })

  function buildEye(side: number): THREE.Mesh {
    const eyePivot = new THREE.Mesh(new THREE.SphereGeometry(0.036, 14, 12), eyeWhiteMat)
    eyePivot.scale.set(1.0, 1.12, 0.55)
    eyePivot.position.set(side * 0.075, 0.026, 0.192)
    const iris = new THREE.Mesh(new THREE.SphereGeometry(0.023, 12, 10), irisMat)
    iris.position.set(0, -0.002, 0.022)
    eyePivot.add(iris)
    const glint = new THREE.Mesh(new THREE.SphereGeometry(0.0085, 8, 8), catchlightMat)
    glint.position.set(0.009, 0.01, 0.038)
    eyePivot.add(glint)
    head.add(eyePivot)
    return eyePivot
  }
  const leftEye = buildEye(-1)
  const rightEye = buildEye(1)

  // Expressive eyebrows
  const browMat = new THREE.MeshStandardMaterial({ color: palette.hair, roughness: 0.7 })
  const leftBrow = new THREE.Mesh(new THREE.CapsuleGeometry(0.011, 0.045, 6, 8), browMat)
  leftBrow.rotation.z = Math.PI / 2 - 0.06
  leftBrow.position.set(-0.075, 0.088, 0.196)
  head.add(leftBrow)

  const rightBrow = new THREE.Mesh(new THREE.CapsuleGeometry(0.011, 0.045, 6, 8), browMat)
  rightBrow.rotation.z = Math.PI / 2 + 0.06
  rightBrow.position.set(0.075, 0.088, 0.196)
  head.add(rightBrow)

  // Animated smile / speaking mouth
  const mouth = new THREE.Mesh(
    new THREE.CapsuleGeometry(0.014, 0.036, 6, 8),
    new THREE.MeshStandardMaterial({ color: '#c46c64', roughness: 0.55 }),
  )
  mouth.rotation.z = Math.PI / 2
  mouth.position.set(0, -0.078, 0.196)
  head.add(mouth)

  // Stylized sculpted hair (varied per role, tilted back cleanly so forehead, brows & eyes stay expressive)
  const hairMat = new THREE.MeshStandardMaterial({ color: palette.hair, roughness: 0.62 })
  const hairCap = new THREE.Mesh(new THREE.SphereGeometry(0.24, 24, 18, 0, Math.PI * 2, 0, Math.PI * 0.44), hairMat)
  hairCap.position.set(0, 0.03, -0.025)
  hairCap.rotation.x = -0.26
  hairCap.castShadow = true
  head.add(hairCap)

  if (palette.hairStyle === 'bob') {
    for (const side of [-1, 1]) {
      const lock = new THREE.Mesh(new THREE.CapsuleGeometry(0.064, 0.22, 8, 12), hairMat)
      lock.position.set(side * 0.2, -0.06, -0.06)
      lock.rotation.z = side * 0.14
      head.add(lock)
    }
    const backHair = new THREE.Mesh(new THREE.SphereGeometry(0.21, 18, 14), hairMat)
    backHair.scale.set(1.02, 1.12, 0.72)
    backHair.position.set(0, -0.04, -0.115)
    head.add(backHair)
  } else if (palette.hairStyle === 'parted') {
    const wave = new THREE.Mesh(new THREE.SphereGeometry(0.105, 14, 12), hairMat)
    wave.scale.set(1.45, 0.48, 0.85)
    wave.position.set(-0.05, 0.195, 0.08)
    wave.rotation.z = 0.22
    head.add(wave)
  } else {
    // Youthful bangs / tuft above eyebrows
    for (let i = -1; i <= 1; i++) {
      const tuft = new THREE.Mesh(new THREE.SphereGeometry(0.062, 12, 10), hairMat)
      tuft.scale.set(1.1, 0.52, 0.82)
      tuft.position.set(i * 0.072, 0.175, 0.12)
      head.add(tuft)
    }
  }

  // Optional scholarly glasses
  if (palette.glasses) {
    const rimMat = new THREE.MeshStandardMaterial({ color: '#3b3b42', metalness: 0.65, roughness: 0.25 })
    for (const side of [-1, 1]) {
      const lensRim = new THREE.Mesh(new THREE.TorusGeometry(0.052, 0.006, 8, 22), rimMat)
      lensRim.position.set(side * 0.075, 0.025, 0.218)
      head.add(lensRim)
    }
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.046, 0.008, 0.008), rimMat)
    bridge.position.set(0, 0.032, 0.22)
    head.add(bridge)
  }

  // --- Articulated Arms + Forearms + Hands ---
  function buildArm(side: number) {
    const shoulder = new THREE.Group()
    shoulder.position.set(side * 0.245, 0.4, 0.01)
    torso.add(shoulder)

    const upper = new THREE.Mesh(new THREE.CapsuleGeometry(0.064, 0.2, 8, 12), shirtMat)
    upper.position.y = -0.11
    upper.castShadow = true
    shoulder.add(upper)

    const forearm = new THREE.Group()
    forearm.position.set(0, -0.22, 0)
    shoulder.add(forearm)

    const lower = new THREE.Mesh(new THREE.CapsuleGeometry(0.054, 0.19, 8, 12), shirtMat)
    lower.position.set(0, -0.095, 0.04)
    lower.rotation.x = -0.62
    lower.castShadow = true
    forearm.add(lower)

    const hand = new THREE.Mesh(new THREE.SphereGeometry(0.054, 12, 10), skinMat)
    hand.position.set(0, -0.17, 0.14)
    forearm.add(hand)

    return { shoulder, forearm }
  }

  const leftLimb = buildArm(-1)
  const rightLimb = buildArm(1)

  // --- Cozy Tabletop Props per Participant (Open Notebook + Ceramic Coffee Mug + Steam, placed cleanly on tabletop) ---
  const notebook = new THREE.Mesh(
    new RoundedBoxGeometry(0.3, 0.022, 0.21, 2, 0.006),
    new THREE.MeshStandardMaterial({ color: '#fffdf8', roughness: 0.72 }),
  )
  notebook.position.set(-0.04, 0.805, 0.96)
  notebook.rotation.y = 0.08
  notebook.receiveShadow = true
  group.add(notebook)

  const pen = new THREE.Mesh(
    new THREE.CylinderGeometry(0.009, 0.009, 0.18, 8),
    new THREE.MeshStandardMaterial({ color: role.type === 'student' ? '#0071e3' : '#3a4a5e', roughness: 0.32 }),
  )
  pen.rotation.z = Math.PI / 2
  pen.rotation.y = 0.35
  pen.position.set(0.09, 0.822, 0.96)
  group.add(pen)

  const mug = new THREE.Mesh(
    new THREE.CylinderGeometry(0.046, 0.04, 0.095, 16),
    new THREE.MeshStandardMaterial({
      color: role.type === 'student' ? '#dbeafe' : '#f4e7d8',
      roughness: 0.3,
    }),
  )
  mug.position.set(0.22, 0.84, 0.91)
  mug.castShadow = true
  group.add(mug)

  const steamPuffs: THREE.Mesh[] = []
  const steamMat = new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity: 0.32, depthWrite: false })
  for (let i = 0; i < 2; i++) {
    const puff = new THREE.Mesh(new THREE.SphereGeometry(0.018 + i * 0.008, 8, 8), steamMat)
    puff.position.set(0.22, 0.91 + i * 0.06, 0.91)
    group.add(puff)
    steamPuffs.push(puff)
  }

  // Floor focus ring (soft Apple blue glow when active)
  const ringMaterial = new THREE.MeshBasicMaterial({
    color: '#0071e3',
    transparent: true,
    opacity: 0.16,
  })
  const floorRing = new THREE.Mesh(new THREE.RingGeometry(0.42, 0.49, 32), ringMaterial)
  floorRing.rotation.x = -Math.PI / 2
  floorRing.position.set(0, 0.032, -0.05)
  group.add(floorRing)

  // Floating 3D Emotion Container
  const emotionGroup = new THREE.Group()
  emotionGroup.position.set(0, 1.92, 0)
  group.add(emotionGroup)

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
    emotionGroup,
    steamPuffs,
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

function syncEmotions() {
  for (const [roleId, rig] of people) {
    while (rig.emotionGroup.children.length > 0) {
      const child = rig.emotionGroup.children[0]
      disposeObject(child)
      rig.emotionGroup.remove(child)
    }
    const emo = props.roleEmotions[roleId] ?? (props.activeRoleId === roleId ? 'warm' : 'neutral')
    if (emo !== 'neutral') {
      rig.emotionGroup.add(createEmotionAccessory(emo))
    }
  }
}

function rebuildPeople() {
  if (!peopleGroup) return
  for (const entry of people.values()) {
    disposeObject(entry.group)
    peopleGroup.remove(entry.group)
  }
  people.clear()

  props.roles.forEach((role, index) => {
    const rig = createStylizedCharacter(role, index, props.roles.length)
    rig.group.scale.setScalar(0.01)
    peopleGroup.add(rig.group)
    people.set(role.id, rig)
  })
  syncEmotions()
  rebuildCollaborationArc()
}

function currentAzimuth() {
  return Math.atan2(camera.position.x, camera.position.z)
}

function cameraPresetForMode(mode: StageCameraMode) {
  if (mode === 'student-third-person') {
    return { azimuth: 0.14, radius: 6.2, y: 3.05, targetY: 0.9, fov: 44 }
  }
  if (mode === 'setup-invite') {
    return { azimuth: 0.34, radius: 6.8, y: 3.45, targetY: 1.04, fov: 45 }
  }
  const az = props.sceneKey === 'setup'
    ? TABLE_AZIMUTHS[0]
    : TABLE_AZIMUTHS[1 + (hashKey(props.sceneKey) % (TABLE_AZIMUTHS.length - 1))]
  return { azimuth: az, radius: 6.7, y: 3.35, targetY: 1.02, fov: 45 }
}

function startCameraTransition(duration = 1100, isIntro = false) {
  if (!camera || !controls) return
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    camera.position.set(Math.sin(target.azimuth) * target.radius, target.y, Math.cos(target.azimuth) * target.radius)
    controls.target.set(0, target.targetY, 0)
    camera.fov = target.fov
    camera.updateProjectionMatrix()
    controls.update()
    introSettled.value = true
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
    arcLift: isIntro ? 0.45 : 0.16,
    fromTargetY: controls.target.y,
    toTargetY: target.targetY,
    fromFov: camera.fov,
    toFov: target.fov,
    isIntro,
  }
  controls.enabled = false
}

// Bold immersive spiral dive fly-in from high wide-angle into the roundtable!
function startCinematicFlyIn() {
  if (!camera || !controls) return
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    startCameraTransition(300, false)
    return
  }
  introSettled.value = false
  flyInActive.value = true
  const startAz = target.azimuth - 2.05
  camera.position.set(Math.sin(startAz) * 14.2, 8.1, Math.cos(startAz) * 14.2)
  controls.target.set(0, 1.45, 0)
  camera.fov = 74
  camera.updateProjectionMatrix()
  camera.lookAt(controls.target)

  cameraTween = {
    startTime: performance.now(),
    duration: 2150,
    fromAzimuth: startAz,
    toAzimuth: target.azimuth,
    fromRadius: 14.2,
    toRadius: target.radius,
    fromY: 8.1,
    toY: target.y,
    arcLift: -1.15, // Swoops low across the warm table before settling behind student
    fromTargetY: 1.45,
    toTargetY: target.targetY,
    fromFov: 74,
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
    anchor.y = 1.92
    anchor.project(camera)
    const headX = (anchor.x * 0.5 + 0.5) * width
    const headY = (-anchor.y * 0.5 + 0.5) * height
    const hidden = anchor.z > 1 || anchor.z < -1
    const y = Math.max(46, Math.min(height - 96, headY - 34))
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

  const start = fromEntry.seatPos.clone().setY(1.36)
  const end = toEntry.seatPos.clone().setY(1.36)
  const mid = start.clone().add(end).multiplyScalar(0.5)
  mid.y = 2.02

  arcCurve = new THREE.QuadraticBezierCurve3(start, mid, end)
  const geom = new THREE.TubeGeometry(arcCurve, 32, 0.018, 8, false)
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
    new THREE.SphereGeometry(0.055, 12, 10),
    new THREE.MeshBasicMaterial({ color: '#8fd0ff', transparent: true, opacity: 0.9 }),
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
  if (now - rig.enteredAt < 1850) return 'greeting'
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

    if (cameraTween.isIntro && raw >= 0.7 && !introSettled.value) {
      introSettled.value = true
    }
    if (raw >= 1) {
      introSettled.value = true
      flyInActive.value = false
      cameraTween = null
      controls.enabled = true
      controls.update()
    }
  } else {
    controls.update()
  }

  // Pulse center roundtable hub subtly when someone speaks
  if (centerRingMat) {
    const targetEmissive = props.activeRoleId ? 0.52 + Math.sin(time * 0.005) * 0.16 : 0.25
    centerRingMat.emissiveIntensity += (targetEmissive - centerRingMat.emissiveIntensity) * 0.08
  }

  // Two-person interactive light arc + gliding orb
  if (arcMesh && arcMaterial && arcOrb && arcCurve) {
    const age = (time - arcTriggerTime) / 1000
    if (age < 0.25) arcMaterial.opacity = (age / 0.25) * 0.65
    else if (age < 2.2) arcMaterial.opacity = Math.max(0, 0.65 * (1 - (age - 0.25) / 1.95))
    else arcMaterial.opacity = 0

    const orbT = Math.min(1, age / 1.35)
    arcCurve.getPoint(orbT, arcOrb.position)
    arcOrb.visible = age < 1.5
  }

  // Animate each character's preset action, facial expressions, eye blinks, & eye-contact
  const tSec = time * 0.001
  for (const [roleId, rig] of people) {
    if (rig.enterProgress < 1) {
      rig.enterProgress = Math.min(1, rig.enterProgress + 0.065)
      const s = 1 - Math.pow(1 - rig.enterProgress, 3)
      rig.group.scale.setScalar(0.01 + s * 0.99)
    }

    const action = resolveAction(roleId, rig, time)
    const p = tSec + rig.phase

    // Gentle coffee steam rising
    rig.steamPuffs.forEach((puff, idx) => {
      const cycle = (tSec * 0.45 + idx * 0.5 + rig.phase * 0.1) % 1
      puff.position.y = 0.95 + cycle * 0.18
      puff.scale.setScalar(0.7 + cycle * 0.7)
      ;(puff.material as THREE.MeshBasicMaterial).opacity = Math.sin(cycle * Math.PI) * 0.28
    })

    // Natural eye blink every ~3.5-5 seconds
    const blinkCycle = (tSec + rig.blinkTimer) % 4.2
    const blinkScale = blinkCycle > 4.02 ? Math.max(0.12, Math.abs(Math.cos((blinkCycle - 4.02) * 17))) : 1.12
    rig.leftEye.scale.y = blinkScale
    rig.rightEye.scale.y = blinkScale

    // Compute two-person eye-contact yaw target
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
        targetYaw = Math.max(-0.52, Math.min(0.52, rel))
      }
    }
    rig.lookYaw += (targetYaw - rig.lookYaw) * 0.08

    // Reset baseline poses smoothly
    let torsoPitch = 0.02 + Math.sin(p * 1.4) * 0.018
    let headPitch = Math.sin(p * 1.1) * 0.03
    let headRoll = Math.sin(p * 0.7) * 0.025
    let lArmX = -0.35
    let rArmX = -0.35
    let lArmZ = 0.12
    let rArmZ = -0.12
    let mouthScaleY = 0.6
    let browLift = 0

    if (action === 'speaking') {
      torsoPitch = 0.12 + Math.sin(p * 3.4) * 0.03
      headPitch = Math.sin(p * 5.2) * 0.065
      headRoll = Math.sin(p * 2.6) * 0.055
      lArmX = -0.78 + Math.sin(p * 4.2) * 0.22
      rArmX = -0.82 + Math.cos(p * 3.8) * 0.24
      lArmZ = 0.28 + Math.sin(p * 2.4) * 0.1
      rArmZ = -0.28 - Math.cos(p * 2.4) * 0.1
      mouthScaleY = 0.75 + Math.abs(Math.sin(p * 9.5)) * 1.45
      browLift = 0.012
    } else if (action === 'thinking') {
      torsoPitch = 0.05
      headPitch = -0.09 + Math.sin(p * 1.2) * 0.03
      headRoll = 0.16
      rArmX = -1.32
      rArmZ = 0.24
      lArmX = -0.45
      browLift = -0.012
      mouthScaleY = 0.45
    } else if (action === 'nodding') {
      torsoPitch = 0.07
      headPitch = 0.06 + Math.sin(p * 4.4) * 0.11
      lArmX = -0.46
      rArmX = -0.46
      browLift = 0.006
    } else if (action === 'raising_hand') {
      torsoPitch = 0.09
      rArmX = -2.35 + Math.sin(p * 3.2) * 0.08
      rArmZ = -0.18
      browLift = 0.014
    } else if (action === 'writing') {
      torsoPitch = 0.18
      headPitch = 0.24
      rArmX = -0.72 + Math.sin(p * 7.5) * 0.08
      rArmZ = 0.15 + Math.cos(p * 7.5) * 0.06
    } else if (action === 'greeting') {
      torsoPitch = 0.06
      headRoll = -0.08
      rArmX = -2.15
      rArmZ = -0.45 + Math.sin(p * 9.0) * 0.28
      mouthScaleY = 1.15
      browLift = 0.015
    } else if (action === 'celebrating') {
      torsoPitch = -0.04
      headPitch = -0.08
      lArmX = -1.9 + Math.sin(p * 5) * 0.14
      rArmX = -1.9 + Math.cos(p * 5) * 0.14
      lArmZ = 0.38
      rArmZ = -0.38
      mouthScaleY = 1.35
      browLift = 0.018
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
    rig.leftBrow.position.y = 0.088 + browLift
    rig.rightBrow.position.y = 0.088 + browLift

    // Subtle floating emotion accessory animation
    if (rig.emotionGroup.children.length > 0) {
      rig.emotionGroup.rotation.y = tSec * 1.1
      rig.emotionGroup.position.y = 1.92 + Math.sin(p * 2.4) * 0.045
    }

    // Active floor ring glow
    const isActive = props.activeRoleId === roleId || props.thinkingRoleId === roleId
    const targetRing = isActive ? 0.56 + Math.sin(p * 4.5) * 0.18 : 0.12
    rig.ringMaterial.opacity += (targetRing - rig.ringMaterial.opacity) * 0.12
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
  scene.fog = new THREE.FogExp2('#edf3fa', 0.028)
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
  renderer.toneMappingExposure = 1.08
  host.value.appendChild(renderer.domElement)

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

  // Cinema 3-Point Warm Lighting Rig
  const hemi = new THREE.HemisphereLight('#e5f1ff', '#ebd8c3', 1.15)
  scene.add(hemi)

  const sunKey = new THREE.DirectionalLight('#fff5e4', 1.85)
  sunKey.position.set(-5.2, 8.8, 4.6)
  sunKey.castShadow = true
  sunKey.shadow.mapSize.set(2048, 2048)
  sunKey.shadow.camera.near = 1
  sunKey.shadow.camera.far = 24
  sunKey.shadow.camera.left = -6
  sunKey.shadow.camera.right = 6
  sunKey.shadow.camera.top = 6
  sunKey.shadow.camera.bottom = -6
  sunKey.shadow.bias = -0.0005
  scene.add(sunKey)

  const rimBlue = new THREE.DirectionalLight('#cce3ff', 0.72)
  rimBlue.position.set(5.4, 5.2, -5.2)
  scene.add(rimBlue)

  const tableFill = new THREE.PointLight('#fff1da', 0.55, 7.5)
  tableFill.position.set(0, 1.85, 0)
  scene.add(tableFill)

  scene.add(createStudioEnvironment())
  tableGroup = createTable()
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

watch(() => [props.roleEmotions, props.activeRoleId], () => {
  syncEmotions()
}, { deep: true })

onUnmounted(() => {
  cancelAnimationFrame(frameId)
  resizeObserver?.disconnect()
  controls?.dispose()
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
  <div ref="host" class="roundtable-scene" :class="{ 'is-flyin-active': flyInActive }" role="region" aria-label="动画电影级三维师生圆桌">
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
