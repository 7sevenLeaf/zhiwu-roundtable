<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'
import type { StageCameraMode, StageSpeechBubble } from '../services/stageState'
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
  speechBubble?: StageSpeechBubble | null
  labelsVisible?: boolean
}>(), {
  sceneKey: 'setup',
  cameraMode: 'overview',
  studentCallout: false,
  speechBubble: null,
  labelsVisible: true,
})

const emit = defineEmits<{
  select: [role: RoleSnapshot]
  bubbleClick: [bubble: StageSpeechBubble]
}>()

const host = ref<HTMLElement>()
const introSettled = ref(false)
const bubbleEl = ref<HTMLElement>()
const thinkingEl = ref<HTMLElement>()
const labelElements = new Map<string, HTMLElement>()
const lineElements = new Map<string, SVGLineElement>()
const people = new Map<string, {
  group: THREE.Group
  bodyMaterial: THREE.MeshPhysicalMaterial
  ringMaterial: THREE.MeshBasicMaterial
  phase: number
  enterProgress: number
}>()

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
}

let scene: THREE.Scene
let camera: THREE.PerspectiveCamera
let renderer: THREE.WebGLRenderer
let controls: OrbitControls
let tableGroup: THREE.Group
let tableTopMat: THREE.MeshStandardMaterial
let centerTokenMat: THREE.MeshStandardMaterial
let peopleGroup: THREE.Group
let arcMesh: THREE.Mesh | null = null
let arcMaterial: THREE.MeshBasicMaterial | null = null
let arcTriggerTime = 0
let resizeObserver: ResizeObserver | undefined
let frameId = 0
let cameraTween: CameraTween | null = null
let pointerStart = { x: 0, y: 0 }

const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
const anchor = new THREE.Vector3()
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

const TABLE_PALETTES = [
  { top: '#dbe1e8', token: '#0071e3', azimuth: 0.72 },
  { top: '#dfe4ea', token: '#0062c4', azimuth: 1.38 },
  { top: '#d6dee6', token: '#0071e3', azimuth: 2.08 },
  { top: '#dde2e7', token: '#1b6fd8', azimuth: -0.68 },
  { top: '#d8e0e7', token: '#0071e3', azimuth: -1.32 },
]

function hashSceneKey(key: string) {
  let h = 0
  for (let i = 0; i < key.length; i++) h = (h * 31 + key.charCodeAt(i)) >>> 0
  return h
}

function paletteForKey(key: string) {
  if (key === 'setup') return TABLE_PALETTES[0]
  return TABLE_PALETTES[1 + (hashSceneKey(key) % (TABLE_PALETTES.length - 1))]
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

function material(color: string, roughness: number, name: string) {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness: 0.04, name })
}

function addMesh(
  parent: THREE.Object3D,
  geometry: THREE.BufferGeometry,
  meshMaterial: THREE.Material,
  position: [number, number, number],
  roleId?: string,
) {
  const mesh = new THREE.Mesh(geometry, meshMaterial)
  mesh.position.set(...position)
  mesh.castShadow = true
  mesh.receiveShadow = true
  if (roleId) mesh.userData.roleId = roleId
  parent.add(mesh)
  return mesh
}

function limb(
  parent: THREE.Group,
  from: [number, number, number],
  to: [number, number, number],
  radius: number,
  meshMaterial: THREE.Material,
  roleId: string,
) {
  const start = new THREE.Vector3(...from)
  const end = new THREE.Vector3(...to)
  const direction = end.clone().sub(start)
  const mesh = addMesh(parent, new THREE.CapsuleGeometry(radius, Math.max(0.01, direction.length() - radius * 2), 4, 8), meshMaterial, [0, 0, 0], roleId)
  mesh.position.copy(start).add(end).multiplyScalar(0.5)
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), direction.normalize())
  return mesh
}

function disposeObject(object: THREE.Object3D) {
  object.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return
    child.geometry.dispose()
    const materials = Array.isArray(child.material) ? child.material : [child.material]
    materials.forEach((item) => item.dispose())
  })
}

function seatPerson(group: THREE.Group, index: number, count: number) {
  const angle = -Math.PI / 2 + (index / Math.max(1, count)) * Math.PI * 2
  const radius = count > 4 ? 2.74 : 2.52
  group.position.set(Math.cos(angle) * radius, group.position.y, Math.sin(angle) * radius)
  group.lookAt(0, group.position.y, 0)
}

function buildPerson(role: RoleSnapshot, index: number, count: number) {
  const group = new THREE.Group()
  seatPerson(group, index, count)
  group.userData.roleId = role.id

  const teacherColors = ['#71808e', '#7d8b96', '#687d88', '#85868f']
  const bodyMaterial = new THREE.MeshPhysicalMaterial({
    color: role.type === 'student' ? '#4d82a4' : teacherColors[Math.abs(index - 1) % teacherColors.length],
    roughness: 0.3,
    metalness: 0.16,
    clearcoat: 0.4,
    clearcoatRoughness: 0.32,
    name: `${role.name} · 数字躯壳`,
  })
  const headMaterial = new THREE.MeshPhysicalMaterial({
    color: '#bccbd5',
    roughness: 0.36,
    metalness: 0.1,
    clearcoat: 0.36,
    clearcoatRoughness: 0.38,
    name: `${role.name} · 头部`,
  })
  const chairMaterial = material('#b9c2cb', 0.78, `${role.name} · 座椅`)

  addMesh(group, new RoundedBoxGeometry(0.64, 0.12, 0.58, 4, 0.06), chairMaterial, [0, 0.62, -0.08], role.id)
  addMesh(group, new RoundedBoxGeometry(0.62, 0.58, 0.1, 4, 0.05), chairMaterial, [0, 0.94, -0.34], role.id)
  for (const x of [-0.23, 0.23]) {
    for (const z of [-0.26, 0.13]) {
      limb(group, [x, 0.08, z], [x, 0.58, z], 0.028, chairMaterial, role.id)
    }
  }

  const torso = addMesh(group, new THREE.CapsuleGeometry(0.205, 0.42, 6, 18), bodyMaterial, [0, 1.16, 0], role.id)
  torso.scale.z = 0.8
  addMesh(group, new THREE.CylinderGeometry(0.055, 0.06, 0.13, 16), headMaterial, [0, 1.61, 0], role.id)
  const head = addMesh(group, new THREE.SphereGeometry(0.19, 28, 20), headMaterial, [0, 1.81, 0], role.id)
  head.scale.set(0.94, 1.04, 0.94)

  for (const side of [-1, 1]) {
    limb(group, [side * 0.17, 1.4, 0], [side * 0.25, 1.18, 0.17], 0.047, bodyMaterial, role.id)
    limb(group, [side * 0.25, 1.18, 0.17], [side * 0.21, 1.15, 0.36], 0.042, bodyMaterial, role.id)
    addMesh(group, new THREE.SphereGeometry(0.045, 14, 10), headMaterial, [side * 0.21, 1.15, 0.4], role.id)
    limb(group, [side * 0.1, 0.79, 0.02], [side * 0.14, 0.47, 0.27], 0.066, bodyMaterial, role.id)
    limb(group, [side * 0.14, 0.47, 0.27], [side * 0.14, 0.14, 0.3], 0.055, bodyMaterial, role.id)
    addMesh(group, new RoundedBoxGeometry(0.13, 0.075, 0.23, 3, 0.035), bodyMaterial, [side * 0.14, 0.08, 0.38], role.id)
  }

  const ringMaterial = new THREE.MeshBasicMaterial({ color: '#0071e3', transparent: true, opacity: 0, side: THREE.DoubleSide })
  const ring = addMesh(group, new THREE.RingGeometry(0.48, 0.54, 40), ringMaterial, [0, 0.025, 0], role.id)
  ring.rotation.x = -Math.PI / 2
  ring.castShadow = false
  ring.receiveShadow = false

  const enterProgress = reducedMotion.matches ? 1 : 0
  group.scale.setScalar(enterProgress || 0.01)
  peopleGroup.add(group)
  people.set(role.id, { group, bodyMaterial, ringMaterial, phase: index * 1.7, enterProgress })
}

function syncPeople(replayEntrance = false) {
  if (!peopleGroup) return
  const nextIds = new Set(props.roles.map((role) => role.id))
  for (const [roleId, entry] of people) {
    if (nextIds.has(roleId)) continue
    disposeObject(entry.group)
    peopleGroup.remove(entry.group)
    people.delete(roleId)
  }
  props.roles.forEach((role, index) => {
    const existing = people.get(role.id)
    if (existing) {
      seatPerson(existing.group, index, props.roles.length)
      if (replayEntrance && !reducedMotion.matches) {
        existing.enterProgress = 0.22
      }
    } else {
      buildPerson(role, index, props.roles.length)
    }
  })
  if (camera) resize()
  updateLabels()
}

function startIntroCamera(targetAzimuth: number) {
  if (reducedMotion.matches) {
    const radius = 9.4
    camera.position.set(Math.sin(targetAzimuth) * radius, 5.05, Math.cos(targetAzimuth) * radius)
    controls.target.set(0, 0.96, 0)
    controls.update()
    introSettled.value = true
    return
  }
  introSettled.value = false
  controls.enabled = false
  cameraTween = {
    startTime: performance.now(),
    duration: 1480,
    fromAzimuth: targetAzimuth - 1.15,
    toAzimuth: targetAzimuth,
    fromRadius: 15.6,
    toRadius: 9.4,
    fromY: 12.4,
    toY: 5.05,
    arcLift: 0,
    fromTargetY: 1.95,
    toTargetY: 0.96,
    fromFov: 44,
    toFov: 36,
    isIntro: true,
  }
}

function cameraPoseFor(mode: StageCameraMode, sceneKey: string) {
  const palette = paletteForKey(sceneKey)
  if (mode === 'student-third-person') {
    return { azimuth: Math.PI + 0.16, radius: 7.6, y: 3.25, targetY: 1.02, fov: 40 }
  }
  if (mode === 'setup-invite') {
    return { azimuth: Math.PI + 0.24, radius: 9.2, y: 4.15, targetY: 0.96, fov: 38 }
  }
  return { azimuth: palette.azimuth, radius: 9.8, y: 5.15, targetY: 0.96, fov: 36 }
}

function tweenToCameraPose(mode: StageCameraMode, sceneKey: string, duration = 920) {
  if (!camera || !controls) return
  const palette = paletteForKey(sceneKey)
  if (tableTopMat) tableTopMat.color.set(palette.top)
  if (centerTokenMat) centerTokenMat.color.set(palette.token)
  const pose = cameraPoseFor(mode, sceneKey)

  if (reducedMotion.matches) {
    camera.position.set(Math.sin(pose.azimuth) * pose.radius, pose.y, Math.cos(pose.azimuth) * pose.radius)
    controls.target.set(0, pose.targetY, 0)
    camera.fov = pose.fov
    camera.updateProjectionMatrix()
    controls.update()
    introSettled.value = true
    return
  }

  const dx = camera.position.x - controls.target.x
  const dz = camera.position.z - controls.target.z
  const currentRadius = Math.max(5.2, Math.hypot(dx, dz))
  const currentAzimuth = Math.atan2(dx, dz)
  let delta = pose.azimuth - currentAzimuth
  while (delta > Math.PI) delta -= Math.PI * 2
  while (delta < -Math.PI) delta += Math.PI * 2

  controls.enabled = false
  cameraTween = {
    startTime: performance.now(),
    duration,
    fromAzimuth: currentAzimuth,
    toAzimuth: currentAzimuth + delta,
    fromRadius: currentRadius,
    toRadius: pose.radius,
    fromY: camera.position.y,
    toY: pose.y,
    arcLift: mode === 'overview' ? 0.85 : 0.35,
    fromTargetY: controls.target.y,
    toTargetY: pose.targetY,
    fromFov: camera.fov,
    toFov: pose.fov,
    isIntro: false,
  }
}

function startProjectSwitchCamera(nextKey: string) {
  if (tableGroup) tableGroup.scale.setScalar(0.95)
  tweenToCameraPose(props.cameraMode, nextKey, 880)
}

function buildScene() {
  const width = host.value?.clientWidth ?? 0
  const height = host.value?.clientHeight ?? 0
  if (!host.value || width === 0 || height === 0) return false

  const palette = paletteForKey(props.sceneKey)
  scene = new THREE.Scene()
  camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 60)
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
  renderer.setSize(width, height, false)
  renderer.setClearColor(0xffffff, 0)
  renderer.outputColorSpace = THREE.SRGBColorSpace
  renderer.toneMapping = THREE.ACESFilmicToneMapping
  renderer.toneMappingExposure = 1.06
  renderer.shadowMap.enabled = true
  renderer.shadowMap.type = THREE.PCFSoftShadowMap
  renderer.domElement.setAttribute('aria-hidden', 'true')
  renderer.domElement.className = 'roundtable-canvas'
  host.value.prepend(renderer.domElement)

  controls = new OrbitControls(camera, renderer.domElement)
  controls.target.set(0, 0.96, 0)
  controls.enableDamping = true
  controls.dampingFactor = 0.07
  controls.enablePan = false
  controls.enableZoom = false
  controls.minDistance = 7.4
  controls.maxDistance = 12.5
  controls.minPolarAngle = Math.PI * 0.2
  controls.maxPolarAngle = Math.PI * 0.46

  scene.add(new THREE.HemisphereLight(0xf8fafc, 0x8d939b, 1.48))
  const keyLight = new THREE.DirectionalLight(0xfff9f0, 3.05)
  keyLight.position.set(-3.5, 7.2, 4.5)
  keyLight.castShadow = true
  keyLight.shadow.mapSize.set(1024, 1024)
  keyLight.shadow.camera.left = -5
  keyLight.shadow.camera.right = 5
  keyLight.shadow.camera.top = 5
  keyLight.shadow.camera.bottom = -5
  keyLight.shadow.normalBias = 0.035
  scene.add(keyLight)
  const fillLight = new THREE.DirectionalLight(0xe5f0ff, 0.7)
  fillLight.position.set(5, 3.2, -4)
  scene.add(fillLight)

  tableGroup = new THREE.Group()
  scene.add(tableGroup)

  const floorMaterial = material('#f3f4f6', 0.96, '地面')
  const floor = addMesh(tableGroup, new THREE.CircleGeometry(4.15, 72), floorMaterial, [0, 0, 0])
  floor.rotation.x = -Math.PI / 2
  floor.castShadow = false
  const stageRing = addMesh(tableGroup, new THREE.RingGeometry(4.11, 4.15, 72), new THREE.MeshBasicMaterial({ color: '#e2e5e9', side: THREE.DoubleSide }), [0, 0.004, 0])
  stageRing.rotation.x = -Math.PI / 2
  stageRing.castShadow = false

  tableTopMat = material(palette.top, 0.5, '圆桌桌面')
  const tableEdgeMaterial = material('#aeb8c3', 0.42, '圆桌金属包边')
  const tableBaseMaterial = material('#7d8792', 0.38, '圆桌底座')
  addMesh(tableGroup, new THREE.CylinderGeometry(1.76, 1.76, 0.18, 64), tableTopMat, [0, 1.12, 0])
  const rim = addMesh(tableGroup, new THREE.TorusGeometry(1.75, 0.035, 12, 64), tableEdgeMaterial, [0, 1.2, 0])
  rim.rotation.x = Math.PI / 2
  addMesh(tableGroup, new THREE.CylinderGeometry(0.24, 0.38, 1.04, 32), tableBaseMaterial, [0, 0.56, 0])
  addMesh(tableGroup, new THREE.CylinderGeometry(0.74, 0.82, 0.09, 48), tableBaseMaterial, [0, 0.055, 0])

  const paperMaterial = material('#f7f6f2', 0.9, '记录纸')
  centerTokenMat = material(palette.token, 0.45, '圆桌核心信标')
  for (let index = 0; index < 3; index += 1) {
    const angle = (index / 3) * Math.PI * 2
    const paper = addMesh(tableGroup, new RoundedBoxGeometry(0.48, 0.018, 0.32, 2, 0.018), paperMaterial, [Math.cos(angle) * 1.05, 1.222, Math.sin(angle) * 1.05])
    paper.rotation.y = -angle
    const pen = addMesh(tableGroup, new THREE.CylinderGeometry(0.015, 0.015, 0.4, 8), centerTokenMat, [Math.cos(angle) * 0.85, 1.245, Math.sin(angle) * 0.85])
    pen.rotation.z = Math.PI / 2
    pen.rotation.y = -angle
  }
  addMesh(tableGroup, new THREE.CylinderGeometry(0.23, 0.23, 0.045, 32), tableEdgeMaterial, [0, 1.235, 0])
  addMesh(tableGroup, new THREE.CylinderGeometry(0.09, 0.09, 0.056, 24), centerTokenMat, [0, 1.244, 0])

  peopleGroup = new THREE.Group()
  tableGroup.add(peopleGroup)
  syncPeople()
  resize()
  if (props.cameraMode === 'overview') {
    startIntroCamera(palette.azimuth)
  } else {
    const pose = cameraPoseFor(props.cameraMode, props.sceneKey)
    camera.position.set(Math.sin(pose.azimuth) * (pose.radius + 3.2), pose.y + 1.8, Math.cos(pose.azimuth) * (pose.radius + 3.2))
    controls.target.set(0, pose.targetY + 0.35, 0)
    camera.lookAt(controls.target)
    tweenToCameraPose(props.cameraMode, props.sceneKey, 960)
  }

  resizeObserver = new ResizeObserver(() => resize())
  resizeObserver.observe(host.value)
  renderer.domElement.addEventListener('pointerdown', onPointerDown)
  renderer.domElement.addEventListener('pointerup', onPointerUp)
  renderer.domElement.addEventListener('pointermove', onPointerMove)
  return true
}

function resize() {
  if (!host.value || !renderer || !camera) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  if (!width || !height) return
  renderer.setSize(width, height, false)
  camera.aspect = width / height
  const crowdZoom = props.roles.length > 4 ? 0.78 : 0.86
  camera.zoom = Math.min(1.02, Math.max(0.64, (camera.aspect / 0.62))) * crowdZoom
  // Shift optical center upward on tall fullscreen portrait canvas so the roundtable
  // sits cleanly in the upper focal zone above floating liquid-glass panels.
  const yShift = height > width * 1.25 ? Math.round(height * 0.12) : 0
  camera.setViewOffset(width, height, 0, yShift, width, height)
  camera.updateProjectionMatrix()
  updateLabels()
}

function updateLabels() {
  if (!renderer || !camera || !host.value) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  const placed: { roleId: string; headX: number; headY: number; x: number; y: number; hidden: boolean }[] = []

  people.forEach((entry, roleId) => {
    entry.group.updateWorldMatrix(true, false)
    anchor.set(0, 2.12, 0)
    entry.group.localToWorld(anchor)
    anchor.project(camera)
    const headX = (anchor.x * 0.5 + 0.5) * width
    const headY = (-anchor.y * 0.5 + 0.5) * height
    const sidePush = (headX - width * 0.5) * 0.14
    const x = Math.min(width - 64, Math.max(64, headX + sidePush))
    const y = Math.max(38, headY - 26)
    const hidden = anchor.z > 1 || !introSettled.value
    placed.push({ roleId, headX, headY, x, y, hidden })
  })

  for (let pass = 0; pass < 3; pass++) {
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i]
        const b = placed[j]
        if (a.hidden || b.hidden) continue
        const dx = b.x - a.x
        const dy = b.y - a.y
        if (Math.abs(dx) < 116 && Math.abs(dy) < 36) {
          const pushY = (36 - Math.abs(dy)) * 0.55
          if (a.y <= b.y) {
            a.y = Math.max(36, a.y - pushY)
            b.y = Math.min(height - 16, b.y + pushY)
          } else {
            b.y = Math.max(36, b.y - pushY)
            a.y = Math.min(height - 16, a.y + pushY)
          }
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
    line.setAttribute('y1', `${item.headY - 2}`)
    line.setAttribute('x2', `${item.x}`)
    line.setAttribute('y2', `${item.y + 2}`)
    line.style.visibility = item.hidden ? 'hidden' : 'visible'
  }

  // Position live 1-round speech bubble next to active speaking character's head
  if (bubbleEl.value && props.speechBubble) {
    const speaker = placed.find((p) => p.roleId === props.speechBubble?.roleId)
    if (speaker && !speaker.hidden && props.labelsVisible) {
      const bubbleWidth = Math.min(228, width - 28)
      const preferRight = speaker.headX < width * 0.56
      const rawLeft = preferRight ? speaker.headX + 16 : speaker.headX - bubbleWidth - 16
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

  // Position 3 rising thought bubbles beside thinking character's head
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
  if (!props.linkFromRoleId || !props.linkToRoleId || props.linkFromRoleId === props.linkToRoleId) return
  const fromEntry = people.get(props.linkFromRoleId)
  const toEntry = people.get(props.linkToRoleId)
  if (!fromEntry || !toEntry) return

  const start = fromEntry.group.position.clone().setY(1.38)
  const end = toEntry.group.position.clone().setY(1.38)
  const mid = start.clone().add(end).multiplyScalar(0.5)
  mid.y = 2.08

  const curve = new THREE.QuadraticBezierCurve3(start, mid, end)
  const geom = new THREE.TubeGeometry(curve, 28, 0.022, 8, false)
  if (!arcMaterial) {
    arcMaterial = new THREE.MeshBasicMaterial({
      color: '#0071e3',
      transparent: true,
      opacity: 0,
      depthWrite: false,
    })
  }
  arcMesh = new THREE.Mesh(geom, arcMaterial)
  tableGroup.add(arcMesh)
  arcTriggerTime = performance.now()
}

function animate(time: number) {
  frameId = requestAnimationFrame(animate)

  if (cameraTween) {
    const raw = Math.min(1, (time - cameraTween.startTime) / cameraTween.duration)
    const eased = 1 - Math.pow(1 - raw, 4.2)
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

    if (cameraTween.isIntro && raw >= 0.66 && !introSettled.value) {
      introSettled.value = true
    }
    if (raw >= 1) {
      introSettled.value = true
      cameraTween = null
      controls.enabled = true
      controls.update()
    }
  } else {
    controls.update()
  }

  if (tableGroup && Math.abs(tableGroup.scale.x - 1) > 0.001) {
    tableGroup.scale.lerp(new THREE.Vector3(1, 1, 1), 0.1)
  }

  if (arcMesh && arcMaterial) {
    const age = (time - arcTriggerTime) / 1000
    if (age < 0.25) arcMaterial.opacity = (age / 0.25) * 0.72
    else if (age < 1.9) arcMaterial.opacity = Math.max(0, 0.72 * (1 - (age - 0.25) / 1.65))
    else arcMaterial.opacity = 0
  }

  people.forEach((entry, roleId) => {
    const active = roleId === props.activeRoleId
    entry.enterProgress = Math.min(1, entry.enterProgress + 0.065)
    const entrance = 1 - Math.pow(1 - entry.enterProgress, 3)
    const targetScale = entrance * (active ? 1.04 : 1)
    entry.group.scale.lerp(new THREE.Vector3(targetScale, targetScale, targetScale), 0.12)
    const bob = reducedMotion.matches ? 0 : Math.sin(time * 0.0016 + entry.phase) * 0.012
    entry.group.position.y += (bob - entry.group.position.y) * 0.06
    const targetOpacity = active ? 0.62 + (reducedMotion.matches ? 0 : Math.sin(time * 0.004) * 0.12) : 0
    entry.ringMaterial.opacity += (targetOpacity - entry.ringMaterial.opacity) * 0.1
    entry.bodyMaterial.emissive.set(active ? '#0071e3' : '#000000')
    entry.bodyMaterial.emissiveIntensity += ((active ? 0.16 : 0) - entry.bodyMaterial.emissiveIntensity) * 0.08
  })

  renderer.render(scene, camera)
  updateLabels()
}

function roleAt(event: PointerEvent) {
  if (!renderer || !peopleGroup) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1)
  raycaster.setFromCamera(pointer, camera)
  const hits = raycaster.intersectObjects(peopleGroup.children, true)
  for (const hit of hits) {
    let object: THREE.Object3D | null = hit.object
    while (object && object !== peopleGroup) {
      const roleId = object.userData.roleId as string | undefined
      if (roleId) return props.roles.find((role) => role.id === roleId)
      object = object.parent
    }
  }
}

function onPointerDown(event: PointerEvent) {
  if (cameraTween) return
  pointerStart = { x: event.clientX, y: event.clientY }
}

function onPointerUp(event: PointerEvent) {
  if (cameraTween) return
  if (Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 6) return
  const role = roleAt(event)
  if (role) emit('select', role)
}

function onPointerMove(event: PointerEvent) {
  if (event.buttons !== 0 || !renderer) return
  renderer.domElement.style.cursor = roleAt(event) ? 'pointer' : 'grab'
}

watch(() => props.roles.map((role) => role.id).join('|'), () => {
  syncPeople()
  rebuildCollaborationArc()
})
watch(() => props.roles.length, () => nextTick(updateLabels))
watch(() => [props.linkFromRoleId, props.linkToRoleId], () => rebuildCollaborationArc())
watch(() => props.cameraMode, (nextMode, prevMode) => {
  if (!nextMode || nextMode === prevMode) return
  tweenToCameraPose(nextMode, props.sceneKey, 860)
})
watch(() => props.sceneKey, (nextKey, prevKey) => {
  if (!nextKey || nextKey === prevKey) return
  syncPeople(true)
  startProjectSwitchCamera(nextKey)
})

onMounted(() => {
  if (buildScene()) frameId = requestAnimationFrame(animate)
})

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
  <div ref="host" class="roundtable-scene" role="region" aria-label="三维师生圆桌">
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
        :aria-label="`编辑${role.name}`"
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
