<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'

const props = withDefaults(defineProps<{
  roles: RoleSnapshot[]
  activeRoleId?: string
  labelsVisible?: boolean
}>(), {
  labelsVisible: true,
})

const emit = defineEmits<{
  select: [role: RoleSnapshot]
}>()

const host = ref<HTMLElement>()
const labelElements = new Map<string, HTMLElement>()
const lineElements = new Map<string, SVGLineElement>()
const people = new Map<string, {
  group: THREE.Group
  bodyMaterial: THREE.MeshStandardMaterial
  ringMaterial: THREE.MeshBasicMaterial
  phase: number
  enterProgress: number
}>()

let scene: THREE.Scene
let camera: THREE.PerspectiveCamera
let renderer: THREE.WebGLRenderer
let controls: OrbitControls
let peopleGroup: THREE.Group
let resizeObserver: ResizeObserver | undefined
let frameId = 0
let pointerStart = { x: 0, y: 0 }
const raycaster = new THREE.Raycaster()
const pointer = new THREE.Vector2()
const anchor = new THREE.Vector3()
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

function setLabelElement(id: string, element: unknown) {
  if (element instanceof HTMLElement) labelElements.set(id, element)
  else labelElements.delete(id)
}

function setLineElement(id: string, element: unknown) {
  if (element instanceof SVGLineElement) lineElements.set(id, element)
  else lineElements.delete(id)
}

function material(color: string, roughness: number, name: string) {
  return new THREE.MeshStandardMaterial({ color, roughness, metalness: 0.03, name })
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
  const angle = -Math.PI / 2 + (index / count) * Math.PI * 2
  const radius = count > 4 ? 2.72 : 2.5
  group.position.set(Math.cos(angle) * radius, group.position.y, Math.sin(angle) * radius)
  group.lookAt(0, group.position.y, 0)
}

function buildPerson(role: RoleSnapshot, index: number, count: number) {
  const group = new THREE.Group()
  seatPerson(group, index, count)
  group.userData.roleId = role.id

  const teacherColors = ['#71808e', '#7d8b96', '#687d88', '#85868f']
  const bodyMaterial = new THREE.MeshPhysicalMaterial({
    color: role.type === 'student' ? '#628fa6' : teacherColors[Math.abs(index - 1) % teacherColors.length],
    roughness: 0.3,
    metalness: 0.18,
    clearcoat: 0.42,
    clearcoatRoughness: 0.32,
    name: `${role.name} · 数字躯壳`,
  })
  const headMaterial = new THREE.MeshPhysicalMaterial({
    color: '#b7c7d1',
    roughness: 0.36,
    metalness: 0.1,
    clearcoat: 0.36,
    clearcoatRoughness: 0.38,
    name: `${role.name} · 极简头部`,
  })
  const chairMaterial = material('#b8c1ca', 0.78, `${role.name} · 座椅`)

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

  const ringMaterial = new THREE.MeshBasicMaterial({ color: '#38bdf8', transparent: true, opacity: 0, side: THREE.DoubleSide, name: `${role.name} · 发言光圈` })
  const ring = addMesh(group, new THREE.RingGeometry(0.48, 0.53, 40), ringMaterial, [0, 0.025, 0], role.id)
  ring.rotation.x = -Math.PI / 2
  ring.castShadow = false
  ring.receiveShadow = false

  const enterProgress = reducedMotion.matches ? 1 : 0
  group.scale.setScalar(enterProgress || 0.01)
  peopleGroup.add(group)
  people.set(role.id, { group, bodyMaterial, ringMaterial, phase: index * 1.7, enterProgress })
}

function syncPeople() {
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
    if (existing) seatPerson(existing.group, index, props.roles.length)
    else buildPerson(role, index, props.roles.length)
  })
  if (camera) resize()
  updateLabels()
}

function buildScene() {
  const width = host.value?.clientWidth ?? 0
  const height = host.value?.clientHeight ?? 0
  if (!host.value || width === 0 || height === 0) return false

  scene = new THREE.Scene()
  camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 60)
  camera.position.set(6.4, 5.1, 7.2)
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
  controls.target.set(0, 0.95, 0)
  controls.enableDamping = true
  controls.dampingFactor = 0.07
  controls.enablePan = false
  controls.minDistance = 7.2
  controls.maxDistance = 12
  controls.minPolarAngle = Math.PI * 0.2
  controls.maxPolarAngle = Math.PI * 0.46
  controls.update()

  scene.add(new THREE.HemisphereLight(0xf8fafc, 0x8d939b, 1.45))
  const keyLight = new THREE.DirectionalLight(0xfff8ef, 3.1)
  keyLight.position.set(-3.5, 7, 4.5)
  keyLight.castShadow = true
  keyLight.shadow.mapSize.set(1024, 1024)
  keyLight.shadow.camera.left = -5
  keyLight.shadow.camera.right = 5
  keyLight.shadow.camera.top = 5
  keyLight.shadow.camera.bottom = -5
  keyLight.shadow.normalBias = 0.035
  scene.add(keyLight)
  const fillLight = new THREE.DirectionalLight(0xe5efff, 0.65)
  fillLight.position.set(5, 3, -4)
  scene.add(fillLight)

  const floorMaterial = material('#f2f3f5', 0.96, '访谈场景 · 地面')
  const floor = addMesh(scene, new THREE.CircleGeometry(4.15, 72), floorMaterial, [0, 0, 0])
  floor.rotation.x = -Math.PI / 2
  floor.castShadow = false
  const stageRing = addMesh(scene, new THREE.RingGeometry(4.12, 4.15, 72), new THREE.MeshBasicMaterial({ color: '#dfe2e6', side: THREE.DoubleSide, name: '访谈场景 · 地面边线' }), [0, 0.004, 0])
  stageRing.rotation.x = -Math.PI / 2
  stageRing.castShadow = false

  const tableMaterial = material('#d9dee4', 0.52, '圆桌 · 哑光桌面')
  const tableEdgeMaterial = material('#aeb8c3', 0.42, '圆桌 · 金属包边')
  const tableBaseMaterial = material('#7d8792', 0.38, '圆桌 · 金属底座')
  addMesh(scene, new THREE.CylinderGeometry(1.76, 1.76, 0.18, 64), tableMaterial, [0, 1.12, 0])
  const rim = addMesh(scene, new THREE.TorusGeometry(1.75, 0.035, 12, 64), tableEdgeMaterial, [0, 1.2, 0])
  rim.rotation.x = Math.PI / 2
  addMesh(scene, new THREE.CylinderGeometry(0.24, 0.38, 1.04, 32), tableBaseMaterial, [0, 0.56, 0])
  addMesh(scene, new THREE.CylinderGeometry(0.74, 0.82, 0.09, 48), tableBaseMaterial, [0, 0.055, 0])

  const paperMaterial = material('#f4f3ef', 0.9, '圆桌 · 访谈记录纸')
  const penMaterial = material('#0071e3', 0.5, '圆桌 · 记录笔')
  for (let index = 0; index < 3; index += 1) {
    const angle = (index / 3) * Math.PI * 2
    const paper = addMesh(scene, new RoundedBoxGeometry(0.5, 0.018, 0.34, 2, 0.018), paperMaterial, [Math.cos(angle) * 1.05, 1.222, Math.sin(angle) * 1.05])
    paper.rotation.y = -angle
    const pen = addMesh(scene, new THREE.CylinderGeometry(0.015, 0.015, 0.42, 8), penMaterial, [Math.cos(angle) * 0.85, 1.245, Math.sin(angle) * 0.85])
    pen.rotation.z = Math.PI / 2
    pen.rotation.y = -angle
  }
  addMesh(scene, new THREE.CylinderGeometry(0.22, 0.22, 0.045, 32), tableEdgeMaterial, [0, 1.235, 0])
  addMesh(scene, new THREE.CylinderGeometry(0.08, 0.08, 0.052, 24), penMaterial, [0, 1.242, 0])

  peopleGroup = new THREE.Group()
  scene.add(peopleGroup)
  syncPeople()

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
  const crowdZoom = props.roles.length > 4 ? 0.9 : 1
  camera.zoom = Math.min(1, Math.max(0.52, camera.aspect / 0.95)) * crowdZoom
  camera.updateProjectionMatrix()
  updateLabels()
}

function updateLabels() {
  if (!renderer || !camera || !host.value) return
  const width = host.value.clientWidth
  const height = host.value.clientHeight
  people.forEach((entry, roleId) => {
    const label = labelElements.get(roleId)
    const line = lineElements.get(roleId)
    if (!label || !line) return
    entry.group.updateWorldMatrix(true, false)
    anchor.set(0, 2.16, 0)
    entry.group.localToWorld(anchor)
    anchor.project(camera)
    const headX = (anchor.x * 0.5 + 0.5) * width
    const headY = (-anchor.y * 0.5 + 0.5) * height
    const labelX = Math.min(width - 64, Math.max(64, headX))
    const labelY = Math.max(58, headY - 34)
    label.style.left = `${labelX}px`
    label.style.top = `${labelY}px`
    label.style.visibility = anchor.z > 1 ? 'hidden' : 'visible'
    line.setAttribute('x1', `${headX}`)
    line.setAttribute('y1', `${headY - 3}`)
    line.setAttribute('x2', `${labelX}`)
    line.setAttribute('y2', `${labelY + 2}`)
    line.style.visibility = anchor.z > 1 ? 'hidden' : 'visible'
  })
}

function animate(time: number) {
  frameId = requestAnimationFrame(animate)
  controls.update()
  people.forEach((entry, roleId) => {
    const active = roleId === props.activeRoleId
    entry.enterProgress = Math.min(1, entry.enterProgress + 0.075)
    const entrance = 1 - Math.pow(1 - entry.enterProgress, 3)
    const targetScale = entrance * (active ? 1.035 : 1)
    entry.group.scale.lerp(new THREE.Vector3(targetScale, targetScale, targetScale), 0.12)
    const bob = reducedMotion.matches ? 0 : Math.sin(time * 0.0015 + entry.phase) * 0.012
    entry.group.position.y += (bob - entry.group.position.y) * 0.06
    const targetOpacity = active ? 0.56 + (reducedMotion.matches ? 0 : Math.sin(time * 0.004) * 0.12) : 0
    entry.ringMaterial.opacity += (targetOpacity - entry.ringMaterial.opacity) * 0.1
    entry.bodyMaterial.emissive.set(active ? '#22d3ee' : '#000000')
    entry.bodyMaterial.emissiveIntensity += ((active ? 0.14 : 0) - entry.bodyMaterial.emissiveIntensity) * 0.08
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
  pointerStart = { x: event.clientX, y: event.clientY }
}

function onPointerUp(event: PointerEvent) {
  if (Math.hypot(event.clientX - pointerStart.x, event.clientY - pointerStart.y) > 6) return
  const role = roleAt(event)
  if (role) emit('select', role)
}

function onPointerMove(event: PointerEvent) {
  if (event.buttons !== 0 || !renderer) return
  renderer.domElement.style.cursor = roleAt(event) ? 'pointer' : 'grab'
}

watch(() => props.roles.map((role) => role.id).join('|'), () => syncPeople())
watch(() => props.roles.length, () => nextTick(updateLabels))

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
  <div ref="host" class="roundtable-scene" role="region" aria-label="立体圆桌：拖动旋转，点击人物编辑">
    <svg class="roundtable-connectors" aria-hidden="true">
      <line v-for="role in roles" :key="role.id" :ref="(element) => setLineElement(role.id, element)" />
    </svg>
    <div v-show="labelsVisible" class="roundtable-labels" :inert="!labelsVisible">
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
        <img v-if="avatarImage(role)" class="avatar-img avatar-sm" :src="avatarImage(role)" :alt="role.name" />
        <span v-else class="avatar-circle avatar-sm avatar-teacher-a" aria-hidden="true">{{ role.name.slice(0, 1) }}</span>
        <span class="roundtable-person-meta">
          <span>{{ role.name }}</span>
          <small>{{ role.expertise }}</small>
        </span>
      </button>
    </div>
  </div>
</template>
