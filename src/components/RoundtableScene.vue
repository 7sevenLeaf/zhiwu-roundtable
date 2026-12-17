<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { conversationShot, roomView } from './seminar/camera'
import { createSeminarRoom } from './seminar/room'
import { createCampusSkins } from './seminar/campusSkins'
import { perform, type Performer } from './seminar/motion'
import campusURL from '../assets/seminar/hunnan.png'
import { stageState } from '../services/stageState'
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
import SpeechBlocks from './SpeechBlocks.vue'

const props = withDefaults(defineProps<{
  roles: RoleSnapshot[]
  sceneKey?: string
  cameraMode?: StageCameraMode
  studentCallout?: boolean
  inspectedRoleId?: string
  turnId?: string
  paired?: boolean
  waiting?: boolean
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
const bubbleConnectorEl = ref<SVGLineElement>()
const thinkingEl = ref<HTMLElement>()
const labelElements = new Map<string, HTMLElement>()
const lineElements = new Map<string, SVGLineElement>()

interface CharacterRig extends Performer {
  group: THREE.Group
  seatPos: THREE.Vector3
  baseRotY: number
  enteredAt: number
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
const renderCamera = new THREE.PerspectiveCamera()
let renderer: THREE.WebGLRenderer
let controls: OrbitControls
let peopleGroup: THREE.Group
let resizeObserver: ResizeObserver | undefined
let frameId = 0
let lastFrameTime = performance.now()
let lastShadow = 0
let labelDirty = true
let framingOffset = 0
let cameraTween: CameraTween | null = null
let pointerStart = { x: 0, y: 0 }
let isUserDragging = false
let userOrbitCooldownUntil = 0

const shuttleSamplePos = new THREE.Vector3()
const opening = ref<HTMLElement>()
const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
const anchor = new THREE.Vector3()
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

let whitePersonTemplate: WhitePersonTemplate | undefined
let roomPanorama: THREE.Texture
let campus: THREE.Texture
let resumeTimer: number | undefined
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
    ctx.strokeStyle = dark ? 'rgba(28, 16, 8, 0.09)' : 'rgba(168, 128, 92, 0.1)'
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

function contactShade(rx: number, rz: number) {
  const map = createRadialGlowTexture('rgba(0,0,0,.53)', 'rgba(0,0,0,.22)', 'rgba(0,0,0,0)')
  const shade = new THREE.Mesh(new THREE.PlaneGeometry(rx * 2, rz * 2),
    new THREE.MeshBasicMaterial({ map, transparent: true, depthWrite: false }))
  shade.rotation.x = -Math.PI / 2
  shade.position.y = .003
  return shade
}

function createRealisticTable(): THREE.Group {
  const group = new THREE.Group()
  group.add(contactShade(.82, .82))
  const oak = createOakMaps()
  const topMat = new THREE.MeshPhysicalMaterial({
    map: oak.map,
    bumpMap: oak.bumpMap,
    bumpScale: 0.0012,
    roughnessMap: oak.roughnessMap,
    roughness: .64,
    metalness: .055,
    clearcoat: 0.09,
    clearcoatRoughness: 0.22,
    envMapIntensity: 1.15,
  })
  const metalBaseMat = new THREE.MeshPhysicalMaterial({
    color: '#596371',
    roughness: 0.28,
    metalness: 0.42,
    clearcoat: 0.2,
    envMapIntensity: 1.3,
  })

  // Keep the veneer UVs planar and turn the edge separately for a rounded profile.
  const top = new THREE.Mesh(new THREE.CircleGeometry(.733, 96), topMat)
  top.rotation.x = -Math.PI / 2
  top.position.y = .783
  top.castShadow = top.receiveShadow = true
  group.add(top)

  const edge = new THREE.MeshStandardMaterial({ color: '#c89e73', roughness: .52 })
  const trim = new THREE.MeshStandardMaterial({ color: '#bf9965', metalness: .66, roughness: .35 })
  function turned(profile: [number, number][], material: THREE.Material) {
    const geometry = new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), 96)
    const mesh = new THREE.Mesh(geometry, material)
    mesh.castShadow = mesh.receiveShadow = true
    group.add(mesh)
  }
  turned([[0,.745],[.717,.745],[.724,.747],[.738,.762],[.74,.767],
    [.74,.776],[.738,.781],[.733,.783]], edge)
  turned([[0,.704],[.154,.704],[.23,.734],[.23,.745],[0,.745]], metalBaseMat)
  turned([[.108,.691],[.11,.693],[.11,.704],[.108,.705]], trim)
  turned([[.34,.015],[.34,.025],[.334,.032],[.23,.041],[.17,.056],
    [.145,.082],[.134,.12],[.106,.64],[.108,.706]], metalBaseMat)
  turned([[.325,.001],[.325,.015],[.34,.015]], metalBaseMat)

  return group
}

const campusSkins = createCampusSkins()
function createPersonAtSeat(role: RoleSnapshot, index: number, total: number): CharacterRig {
  const span = Math.min(Math.PI * 1.57, Math.max(1.5, (total - 1) * 1.38))
  const angle = Math.PI + (total === 1 ? 0 : (0.5 - index / (total - 1)) * span)
  const seatRadius = total > 4 ? 1.03 : .975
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
  chair.add(contactShade(.58, .53))

  const body = createWhitePerson(whitePersonTemplate!)
  body.object.position.y = .012
  group.add(body.object)
  campusSkins.attach(body, role)

  // --- Photorealistic Tabletop Props (Brushed Aluminum Laptop / Hardcover Notebook + Real Glass Tumbler) ---
  let pen: THREE.Mesh | undefined
  let heldPen: THREE.Mesh | undefined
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

    pen = new THREE.Mesh(
      new THREE.CylinderGeometry(0.006, 0.006, 0.16, 8),
      new THREE.MeshStandardMaterial({ color: '#2b2f36', metalness: 0.78, roughness: 0.2 }),
    )
    pen.rotation.z = Math.PI / 2
    pen.rotation.y = 0.32
    pen.position.set(0.015, 0.805, 0.46)
    group.add(pen)
    heldPen = pen.clone()
    heldPen.rotation.set(.36,0,-.42)
    heldPen.position.set(.006,.042,.115)
    heldPen.visible = false
    body.rightHand.add(heldPen)
    const paper = new THREE.Mesh(new THREE.BoxGeometry(.19,.003,.23),
      new THREE.MeshStandardMaterial({ color: '#d7e1ee' }))
    paper.position.set(.073,.786,.45)
    paper.rotation.y = -.18
    group.add(paper)
  }

  // Physical refractive water glass + ceramic cup
  const glassCup = new THREE.Mesh(
    new THREE.CylinderGeometry(0.036, 0.031, 0.092, 24),
    new THREE.MeshPhysicalMaterial({
      color: '#f4f9ff',
      roughness: 0.06,
      metalness: 0.0,
      transparent: true, opacity: .31, depthWrite: false,
      ior: 1.48,
      thickness: 0.04,
      envMapIntensity: 1.4,
    }),
  )
  glassCup.position.set(0.26, 0.829, 0.54)
  group.add(glassCup)

  return {
    group,
    seatPos,
    baseRotY,
    ...body,
    pen, heldPen, cue: '', since: 0,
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
        if (material instanceof THREE.MeshBasicMaterial && material.map !== roomPanorama) material.map?.dispose()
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
}

function currentAzimuth() {
  return Math.atan2(camera.position.x - controls.target.x, camera.position.z - controls.target.z)
}

function cameraPresetForMode(mode: StageCameraMode): CameraPreset {
  const aspect = camera.aspect
  const width = host.value?.clientWidth || 390
  const portrait = width < 768 || aspect < .9
  const focal = people.get((mode === 'role-inspect' ? props.inspectedRoleId : props.activeRoleId) ?? '')
  const fit = (half: number, fov: number) => half / (Math.tan(THREE.MathUtils.degToRad(fov/2))*aspect)
  if (mode === 'role-inspect' && focal) {
    const {x,z} = focal.seatPos
    const radius = Math.max(1.42,fit(.34,32))
    const azimuth = THREE.MathUtils.clamp(-x*.88,-.95,.95)
    const offset = portrait ? 0 : .16
    return { azimuth, radius, y: 1.24, targetX:x+Math.cos(azimuth)*offset,
      targetY: portrait ? .81 : 1.05, targetZ:z-Math.sin(azimuth)*offset, fov:32 }
  }
  if (mode === 'meeting-focus' && focal) {
    const previous = props.linkFromRoleId && props.linkFromRoleId !== props.activeRoleId
      ? people.get(props.linkFromRoleId)?.seatPos : undefined
    return conversationShot(focal.seatPos, previous, !!props.paired, aspect, portrait, !!props.waiting)
  }
  const single = mode === 'student-third-person'
  const fov = single ? 39 : 42
  const extent = Math.max(.84,...[...people.values()].map(r=>Math.abs(r.seatPos.x)+.32+Math.max(0,r.seatPos.z)*.3))
  const sidebar = !portrait && mode === 'setup-invite'
  const sideWidth = Math.min(width*.4,412)+32
  const fraction = sidebar ? sideWidth / width : 0
  const radius = Math.max(single ? 2.25 : 3.14, fit(single ? .67 : extent/(1-fraction), fov))
  return { azimuth: 0, radius, y: single ? 1.42 : 1.57,
    targetX: sidebar ? fraction*radius*aspect*Math.tan(THREE.MathUtils.degToRad(fov/2)) : single && !portrait ? .48 : 0,
    targetY: single ? (portrait ? .74 : .99) : portrait ? .98 : 1.09, targetZ: single ? -.4 : -.05, fov }
}

function buildShuttleCurve(target: CameraPreset) {
  const endPos = new THREE.Vector3(
    target.targetX + Math.sin(target.azimuth) * target.radius,
    target.y,
    target.targetZ + Math.cos(target.azimuth) * target.radius,
  )
  return new THREE.CatmullRomCurve3([
    new THREE.Vector3(-1.65, 2.14, 9.1),
    new THREE.Vector3(-1.18, 1.94, Math.max(6.5,target.radius+1.6)),
    new THREE.Vector3(.18, 1.69, target.radius+.85),
    endPos,
  ], false, 'catmullrom', 0.45)
}

function startCameraTransition(duration = 1050, isIntro = false) {
  if (!camera || !controls) return
  const target = cameraPresetForMode(props.cameraMode)
  if (reducedMotion.matches) {
    cameraTween = null
    controls.enabled = true
    labelDirty = true
    camera.position.set(
      target.targetX + Math.sin(target.azimuth) * target.radius,
      target.y,
      target.targetZ + Math.cos(target.azimuth) * target.radius,
    )
    controls.target.set(target.targetX, target.targetY, target.targetZ)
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
    arcLift: isIntro ? .12 : .025,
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

// Smooth architectural corridor shuttle fly-in: glass partition & ceiling stay visible with zero pop-in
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
  const shuttleCurve = buildShuttleCurve(target)
  window.clearTimeout(resumeTimer)
  const startPos = shuttleCurve.getPoint(0)
  camera.position.copy(startPos)
  controls.target.set(0.32, 1.24, -0.85)
  camera.fov = 68
  camera.updateProjectionMatrix()
  camera.lookAt(controls.target)

  for (const rig of people.values()) rig.enteredAt = performance.now()+2660
  cameraTween = {
    startTime: performance.now(),
    duration: 3500,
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
  const desktop = width >= 960
  const bubbleHeight = bubbleEl.value?.offsetHeight ?? 0
  const bubbleWidth = bubbleEl.value?.offsetWidth ?? 0
  const headerRight = Math.min(width * .28, 390) + 28
  let bubbleTop = desktop ? 14 : 76
  for (const role of props.roles) {
    const rig = people.get(role.id)
    if (!rig) continue
    // Follow the projected head horizontally, keeping the label steady during nods.
    rig.head.getWorldPosition(anchor)
    anchor.y = 1.32
    anchor.project(renderCamera)
    const headX = Math.round((anchor.x * 0.5 + 0.5) * width)
    const headY = Math.round((-anchor.y * 0.5 + 0.5) * height)
    const hidden = anchor.z > 1 || anchor.z < -1 || Math.abs(anchor.x)>1.05 ||
      (props.cameraMode === 'role-inspect' && props.inspectedRoleId !== role.id)

    anchor.set(rig.seatPos.x, 1.19, rig.seatPos.z)
    anchor.project(renderCamera)
    const templeX = Math.round((anchor.x * 0.5 + 0.5) * width)
    const templeY = Math.round((-anchor.y * 0.5 + 0.5) * height)

    const el = labelElements.get(role.id)
    const halfW = Math.max(46, Math.min(82, (el?.offsetWidth || 108) * 0.5))
    if (desktop && role.id === props.speechBubble?.roleId && !hidden && headX < headerRight + 22) {
      bubbleTop = 76
    }
    const y = Math.round(Math.min(height - 96, headY - 24))
    const x = Math.round(Math.max(halfW + 10, Math.min(width - halfW - 10, headX)))
    placed.push({ roleId: role.id, headX, headY, templeX, templeY, x, y, halfW, hidden })
  }

  // Stack overlapping labels above the nearest head without moving an already placed label.
  const reserved = props.speechBubble ? bubbleTop + bubbleHeight + 52 : 66
  for (const person of placed) person.y = Math.max(person.y, reserved)
  placed.sort((a, b) => b.y - a.y)
  for (let i = 1; i < placed.length; i++) {
    const curr = placed[i]
    if (curr.hidden) continue
    const overlaps = placed.slice(0, i).filter(prev =>
      !prev.hidden && Math.abs(curr.x - prev.x) < prev.halfW + curr.halfW + 6)
    const start = curr.y
    const minY = reserved
    while (overlaps.some(prev => Math.abs(curr.y - prev.y) < 38)) {
      curr.y -= 40
      if (curr.y < minY) {
        curr.y = Math.max(start, ...overlaps.map(prev => prev.y)) + 40
        break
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
    if (speaker && props.labelsVisible) {
      bubbleEl.value.classList.toggle('is-detached', speaker.hidden)
      const targetX = speaker.hidden ? width / 2 : speaker.headX
      const minLeft = desktop ? Math.max(12, Math.min(headerRight, targetX - 22)) : 12
      const clampedLeft = Math.round(THREE.MathUtils.clamp(targetX - bubbleWidth / 2, minLeft, width - bubbleWidth - 12))
      const bubbleCenter = clampedLeft + bubbleWidth * 0.5
      const overlappingPills = placed.filter(
        (person) => !person.hidden && (
          person.roleId === speaker.roleId ||
          Math.abs(person.x - bubbleCenter) < bubbleWidth * 0.5 + person.halfW - 4
        ),
      )
      const highestPillTop = overlappingPills.length
        ? Math.min(...overlappingPills.map((person) => person.y - 34))
        : speaker.y - 34
      const clampedTop = speaker.hidden ? bubbleTop : Math.round(Math.max(bubbleTop, highestPillTop - bubbleHeight - 16))
      const tailX = THREE.MathUtils.clamp(targetX - clampedLeft, 22, bubbleWidth - 22)

      bubbleEl.value.style.left = `${clampedLeft}px`
      bubbleEl.value.style.top = `${clampedTop}px`
      bubbleEl.value.style.setProperty('--tail-x', `${tailX}px`)
      bubbleEl.value.style.visibility = 'visible'

      if (bubbleConnectorEl.value) {
        const tailTipY = clampedTop + bubbleHeight + 7
        const pillTopY = speaker.y - (labelElements.get(speaker.roleId)?.offsetHeight ?? 32)
        if (!speaker.hidden && pillTopY > tailTipY) {
          bubbleConnectorEl.value.setAttribute('x1', `${clampedLeft + tailX}`)
          bubbleConnectorEl.value.setAttribute('y1', `${tailTipY}`)
          bubbleConnectorEl.value.setAttribute('x2', `${speaker.headX}`)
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
      const clampedY = Math.round(Math.max(92, thinker.y - 36))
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
  const explicit = props.roleActions[roleId]
  if (explicit) return explicit
  if (props.thinkingRoleId === roleId) return 'thinking'
  if (props.turnId && props.activeRoleId === roleId) return 'speaking'
  if (now >= rig.enteredAt && now - rig.enteredAt < 1700) return 'greeting'
  return 'idle'
}

function renderRoom() {
  const view = roomView(camera.position, controls.target, people.values())
  renderCamera.copy(camera, false)
  renderCamera.position.set(view.x, view.y, view.z)
  if (view.y !== camera.position.y || view.scale !== 1) {
    renderCamera.lookAt(controls.target)
    renderCamera.zoom *= view.scale
    renderCamera.updateProjectionMatrix()
  }
  renderer.render(scene, renderCamera)
}

function animate(time: number) {
  frameId = requestAnimationFrame(animate)

  if (!host.value?.offsetWidth || !whitePersonTemplate || document.hidden) return
  const delta = Math.min(0.05, Math.max(0.001, (time - lastFrameTime) * 0.001))
  lastFrameTime = time

  if (cameraTween) {
    labelDirty = true
    const raw = Math.max(0, Math.min(1, (time - cameraTween.startTime) / cameraTween.duration))
    const eased = cameraTween.isCinematicDive
      ? 1 - Math.pow(1 - THREE.MathUtils.smoothstep(raw,.32,1),1.35)
      : THREE.MathUtils.smootherstep(raw,0,1)
    if (cameraTween.isCinematicDive && opening.value) {
      opening.value.style.opacity = String(1-THREE.MathUtils.smoothstep(raw,.35,.47))
    }

    const targetX = cameraTween.fromTargetX + (cameraTween.toTargetX - cameraTween.fromTargetX) * eased
    const targetY = cameraTween.fromTargetY + (cameraTween.toTargetY - cameraTween.fromTargetY) * eased
    const targetZ = cameraTween.fromTargetZ + (cameraTween.toTargetZ - cameraTween.fromTargetZ) * eased
    const fov = cameraTween.fromFov + (cameraTween.toFov - cameraTween.fromFov) * eased

    controls.target.set(targetX, targetY, targetZ)

    if (cameraTween.shuttleCurve) {
      cameraTween.shuttleCurve.getPoint(eased, shuttleSamplePos)
      camera.position.copy(shuttleSamplePos)
      camera.lookAt(controls.target)
      // Subtle banking roll through the S-curve corridor, leveling smoothly to 0 on arrival
      const bank = Math.sin(raw * Math.PI) * Math.sin(raw * Math.PI * 2) * 0.026
      camera.rotateZ(bank)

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
    if (cameraTween.isCinematicDive && raw >= 0.8 && stageState.flyInInProgress) {
      finishCinematicFlyIn()
    }
    if (raw >= 1) {
      introSettled.value = true
      flyInActive.value = false

      if (cameraTween.isCinematicDive) finishCinematicFlyIn()
      cameraTween = null
      controls.enabled = true
      controls.update()
    }
  } else {
    controls.update()
  }

  // Move the composition without tilting the horizon or changing perspective.
  const { clientWidth: width, clientHeight: height } = host.value
  const shift = width > 480 ? 0
    : props.sceneKey === 'setup:question' ? height * .218
    : props.sceneKey === 'setup:student' ? Math.max(0, 790 - height) * .37
    : props.sceneKey === 'setup:teachers' ? -Math.max(0, 795 - height) * .31
    : 0
  const offset = reducedMotion.matches ? shift : THREE.MathUtils.damp(framingOffset, shift, 8, delta)
  if (shift !== framingOffset) {
    framingOffset = Math.abs(offset - shift) < .5 ? shift : offset
    camera.setViewOffset(width, height, 0, framingOffset, width, height)
    labelDirty = true
  }

  for (const [roleId, rig] of people) {
    const action = resolveAction(roleId, rig, time)
    const emotion = props.roleEmotions[roleId] ?? 'neutral'

    // Gentle seating entrance animation when a character first joins the table
    const entryProgress = reducedMotion.matches || flyInActive.value ? 1 : Math.min(1, Math.max(0, (time - rig.enteredAt) / 560))
    const entryEase = 1 - Math.pow(1 - entryProgress, 3)
    rig.group.position.y = (1 - entryEase) * -0.055
    const entryScale = 0.955 + entryEase * 0.045
    rig.group.scale.setScalar(entryScale)

    // Natural two-way conversational eye contact:
    // Speaker looks at the person they are replying to (linkFromRoleId); listeners look at the speaker.
    let targetYaw = 0
    const partnerId = props.activeRoleId && props.activeRoleId !== roleId
      ? props.activeRoleId
      : (props.activeRoleId === roleId && props.linkFromRoleId && props.linkFromRoleId !== roleId
          ? props.linkFromRoleId
          : (props.thinkingRoleId && props.thinkingRoleId !== roleId ? props.thinkingRoleId : undefined))
    if (partnerId) {
      const partner = people.get(partnerId)
      if (partner) {
        const worldAngle = Math.atan2(partner.seatPos.x - rig.seatPos.x, partner.seatPos.z - rig.seatPos.z)
        let rel = worldAngle - rig.baseRotY
        while (rel > Math.PI) rel -= Math.PI * 2
        while (rel < -Math.PI) rel += Math.PI * 2
        targetYaw = THREE.MathUtils.clamp(rel, -.88, .88)
      }
    } else if (action === 'speaking') {
      // Addressing the whole table when no specific prior speaker is targeted
      targetYaw = Math.sin(time * .00055 + rig.phase) * 0.16
    }


    perform(rig, action, emotion, props.turnId ?? props.sceneKey, targetYaw, time, delta, reducedMotion.matches)
  }

  if (time-lastShadow > 42) {
    renderer.shadowMap.needsUpdate = true
    lastShadow = time
  }
  renderRoom()
  if (labelDirty) {
    updateLabels()
    labelDirty = false
  }
}

function scaleForViewport(width: number, height: number) {
  const budget = width < 768 ? 780000 : 1100000
  return Math.min(window.devicePixelRatio || 1, 1.65, Math.sqrt(budget/(width*height)))
}

function handleResize() {
  if (!host.value || !renderer || !camera) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  if (!width || !height) return
  camera.aspect = width / height
  camera.setViewOffset(width, height, 0, framingOffset, width, height)
  renderer.setDrawingBufferSize(width,height,scaleForViewport(width,height))
  labelDirty = true
  if (whitePersonTemplate && !flyInActive.value && !isUserDragging) startCameraTransition(320)
}

function onPointerDown(event: PointerEvent) {
  pointerStart = { x: event.clientX, y: event.clientY }
}

function onPointerMove(event: PointerEvent) {
  if (!host.value || !renderer || !camera) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, renderCamera)
  const hits = raycaster.intersectObjects(peopleGroup.children, true)
  renderer.domElement.style.cursor = hits.length > 0 ? 'pointer' : 'grab'
}

function onPointerUp(event: PointerEvent) {
  if (flyInActive.value) return
  if (Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 8) return
  if (!renderer || !camera) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, renderCamera)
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
  window.clearTimeout(resumeTimer)
  if (cameraTween && !cameraTween.isCinematicDive) {
    introSettled.value = true
    cameraTween = null
  }
}

function onControlsEnd() {
  isUserDragging = false
  userOrbitCooldownUntil = performance.now()+7000
  resumeTimer = window.setTimeout(() => {
    if (!isUserDragging && !flyInActive.value && props.turnId && props.cameraMode !== 'role-inspect') startCameraTransition(800)
  },7000)
}

onMounted(async () => {
  if (!host.value) return
  const width = host.value.clientWidth || 390
  const height = host.value.clientHeight || 844

  scene = new THREE.Scene()
  const manager = new THREE.LoadingManager()
  const texturesReady = new Promise<void>(resolve => { manager.onLoad = resolve })
  const loader = new THREE.TextureLoader(manager)
  roomPanorama = loader.load(roomURL)
  campus = loader.load(campusURL)
  campus.colorSpace = THREE.SRGBColorSpace
  campus.wrapS = THREE.MirroredRepeatWrapping
  roomPanorama.colorSpace = THREE.SRGBColorSpace
  roomPanorama.mapping = THREE.EquirectangularReflectionMapping
  scene.background = new THREE.Color(0xcddfeb)
  scene.environment = roomPanorama
  scene.environmentRotation.y = .77
  scene.environmentIntensity = .42

  camera = new THREE.PerspectiveCamera(46, width / height, 0.04, 60)
  const preset = cameraPresetForMode(props.cameraMode)
  camera.position.set(Math.sin(preset.azimuth) * preset.radius, preset.y, Math.cos(preset.azimuth) * preset.radius)

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' })
  renderer.setDrawingBufferSize(width,height,scaleForViewport(width,height))
  renderer.domElement.className = 'roundtable-canvas'
  renderer.shadowMap.enabled = true
  renderer.shadowMap.autoUpdate = false
  renderer.shadowMap.needsUpdate = true
  renderer.shadowMap.type = THREE.PCFShadowMap
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 0.99
  host.value.appendChild(renderer.domElement)

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.enablePan = false
  controls.zoomSpeed = 0.65
  controls.minDistance = 1.28
  controls.maxDistance = 12
  controls.minPolarAngle = 1.18
  controls.maxPolarAngle = Math.PI / 2 - .012
  controls.minAzimuthAngle = -1.15
  controls.maxAzimuthAngle = 1.15
  controls.target.set(preset.targetX, preset.targetY, preset.targetZ)
  controls.addEventListener('change', () => { labelDirty = true })
  controls.addEventListener('start', onControlsStart)
  controls.addEventListener('end', onControlsEnd)
  controls.update()

  // Natural Architectural Daylight Studio Lighting
  const hemi = new THREE.HemisphereLight('#eef4fc', '#c6b9a8', 0.85)
  scene.add(hemi)

  const windowSun = new THREE.DirectionalLight('#fff8ee', 1.94)
  windowSun.position.set(-4.2, 6.5, 2.3)
  windowSun.castShadow = true
  windowSun.shadow.mapSize.setScalar(width < 768 ? 512 : 1024)
  windowSun.shadow.radius = 4
  windowSun.shadow.normalBias = .008
  windowSun.shadow.camera.near = 1
  windowSun.shadow.camera.far = 24
  windowSun.shadow.camera.left = -2.6
  windowSun.shadow.camera.right = 2.6
  windowSun.shadow.camera.top = 2.6
  windowSun.shadow.camera.bottom = -2.6
  windowSun.shadow.bias = -0.00018
  windowSun.shadow.intensity = .66
  scene.add(windowSun)

  const coolFill = new THREE.DirectionalLight('#d7e6f7', 1.12)
  coolFill.position.set(5.2, 4.8, -5.0)
  scene.add(coolFill)

  const tableBounce = new THREE.PointLight('#fff8ee', 0.19, 7.0)
  tableBounce.position.set(0, 1.8, 0)
  scene.add(tableBounce)

  const architecture = createSeminarRoom(campus)
  scene.add(architecture.room)
  // The entrance lies between the portrait camera and the table on wide two-shots.
  watch(flyInActive, visible => { architecture.entrance.visible = visible }, { immediate: true, flush: 'sync' })
  scene.add(createRealisticTable())

  peopleGroup = new THREE.Group()
  scene.add(peopleGroup)


  renderer.domElement.addEventListener('pointerdown', onPointerDown)
  renderer.domElement.addEventListener('pointerup', onPointerUp)
  renderer.domElement.addEventListener('pointermove', onPointerMove)

  resizeObserver = new ResizeObserver(handleResize)
  resizeObserver.observe(host.value)

  frameId = requestAnimationFrame(animate)
  try {
    const [template] = await Promise.all([loadWhitePerson(), texturesReady])
    if (disposed) return
    whitePersonTemplate = template
    rebuildPeople()
    if (stageState.flyInInProgress) startCinematicFlyIn()
    else startCameraTransition(1)
    renderRoom()
    stageState.ready = true
  } catch (error) {
    if (!disposed) {
      modelLoadError.value = true
      stageState.ready = true
      finishCinematicFlyIn()
      console.error('统一白色人物模型加载失败', error)
    }
  }
})

watch(() => [props.speechBubble,props.labelsVisible,props.thinkingRoleId,props.activeRoleId,
  props.inspectedRoleId,props.roles,props.cameraMode], () => { labelDirty = true }, {flush:'post'})

watch(() => props.roles.map(r => r.id).join('|'), () => {
  rebuildPeople()
  nextTick(updateLabels)
})

watch(() => [props.cameraMode, props.sceneKey, props.inspectedRoleId, props.activeRoleId,
  props.linkFromRoleId, props.paired, props.roles.length, props.waiting], ([mode,key,selected], [oldMode,oldKey,oldSelected]) => {
  if (!whitePersonTemplate) return
  if (flyInActive.value) {
    if (oldKey === key) return
    flyInActive.value = false
    finishCinematicFlyIn()
  }
  const direct = oldMode !== mode || oldKey !== key || oldSelected !== selected
  if (key === oldKey && selected === oldSelected && mode !== 'role-inspect' &&
      (isUserDragging || performance.now() < userOrbitCooldownUntil)) return
  if (direct) {
    window.clearTimeout(resumeTimer)
    userOrbitCooldownUntil = 0
  } else if (mode === 'role-inspect') return
  startCameraTransition(mode === 'overview' ? 1250 : mode === 'meeting-focus' ? 880 : 780)
})

watch(() => props.flyInToken, async token => {
  await nextTick()
  if (modelLoadError.value) return finishCinematicFlyIn()
  if (token && whitePersonTemplate) {
    handleResize()
    startCinematicFlyIn()
  }
})

onUnmounted(() => {
  disposed = true
  campusSkins.dispose()
  cancelAnimationFrame(frameId)
  resizeObserver?.disconnect()
  if (controls) {
    controls.removeEventListener('start', onControlsStart)
    controls.removeEventListener('end', onControlsEnd)
    controls.dispose()
  }
  finishCinematicFlyIn()
  window.clearTimeout(resumeTimer)
  stageState.ready = false
  if (renderer) {
    renderer.domElement.removeEventListener('pointerdown', onPointerDown)
    renderer.domElement.removeEventListener('pointerup', onPointerUp)
    renderer.domElement.removeEventListener('pointermove', onPointerMove)
    disposeObject(scene)
    if (whitePersonTemplate) disposeObject(whitePersonTemplate.object, false)
    campus.dispose()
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
    <div v-if="flyInActive" ref="opening" class="campus-opening" aria-hidden="true">
      <div class="intro-showcase-glow" />
      <img :src="campusURL" alt="" />
    </div>
    <svg class="roundtable-connectors" :class="{ 'is-settled': introSettled }" aria-hidden="true">
      <line v-for="role in roles" :key="role.id" :ref="(element) => setLineElement(role.id, element)" />
      <line ref="bubbleConnectorEl" class="rt-bubble-connector" />
    </svg>
    <div v-show="labelsVisible" class="roundtable-labels" :class="{ 'is-settled': introSettled }" :inert="!labelsVisible">
      <button
        v-for="role in roles"
        :key="role.id"
        :ref="(element) => setLabelElement(role.id, element)"
        type="button"
        class="roundtable-person-label liquid-glass-pill"
        :class="{
          'is-speaking': activeRoleId === role.id,
          'is-thinking': thinkingRoleId === role.id && activeRoleId !== role.id,
          'is-addressed': linkFromRoleId === role.id && activeRoleId && activeRoleId !== role.id && linkToRoleId === activeRoleId,
        }"
        :aria-label="`查看或编辑${role.name}`"
        @click="emit('select', role)"
      >
        <img v-if="avatarImage(role)" class="avatar-img avatar-xs" :src="avatarImage(role)" :alt="role.name" />
        <span v-else class="avatar-circle avatar-xs avatar-teacher-a" aria-hidden="true">{{ role.name.slice(0, 1) }}</span>
        <span class="roundtable-person-name">{{ shortRoleName(role.name) }}</span>
        <span v-if="activeRoleId === role.id && speechBubble" class="rt-speaking-wave" aria-hidden="true">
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

      <Transition name="bubble-pop" appear>
        <button
          v-if="speechBubble"
          :key="speechBubble.turnId"
          ref="bubbleEl"
          type="button"
          class="roundtable-speech-bubble"
          @click="emit('bubbleClick', speechBubble)"
        >
          <SpeechBlocks preview="stage" :student="speechBubble.student" :text="speechBubble.text" :highlights="speechBubble.highlights">
            <span class="rt-bubble-head">
              <span class="rt-bubble-name">{{ shortRoleName(speechBubble.roleName) }}</span>
              <span class="rt-bubble-seq">第 {{ speechBubble.seq }} 轮</span>
            </span>
          </SpeechBlocks>
        </button>
      </Transition>
    </div>
  </div>
</template>
