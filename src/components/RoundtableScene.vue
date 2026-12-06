<script setup lang="ts">
import { nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import type { RoleSnapshot } from '../domain/interview'
import { avatarImage } from '../services/avatars'

const props = defineProps<{
  roles: RoleSnapshot[]
  activeRoleId?: string
}>()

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
  object.traverse((child: THREE.Object3D) => {
    if (!(child instanceof THREE.Mesh)) return
    child.geometry.dispose()
    const materials = Array.isArray(child.material) ? child.material : [child.material]
    materials.forEach((item: THREE.Material) => item.dispose())
  })
}

function buildPerson(role: RoleSnapshot, index: number, count: number) {
  const group = new THREE.Group()
  const angle = -Math.PI / 2 + (index / count) * Math.PI * 2
  group.position.set(Math.cos(angle) * 2.5, 0, Math.sin(angle) * 2.5)
  group.lookAt(0, 0, 0)
  group.userData.roleId = role.id

  const bodyMaterial = material(role.type === 'student' ? '#0071e3' : index % 2 ? '#5b6470' : '#353b44', 0.68, `${role.name} · 服装`)
  const skinMaterial = material('#d8c2b1', 0.82, `${role.name} · 面部`)
  const hairMaterial = material('#292d33', 0.88, `${role.name} · 头发`)
  const chairMaterial = material('#bcc4cd', 0.74, `${role.name} · 座椅`)
  const shoeMaterial = material('#363b42', 0.8, `${role.name} · 鞋履`)
  const eyeMaterial = material('#26292e', 0.7, `${role.name} · 眼睛`)

  addMesh(group, new RoundedBoxGeometry(0.68, 0.12, 0.62, 3, 0.06), chairMaterial, [0, 0.62, -0.08], role.id)
  addMesh(group, new RoundedBoxGeometry(0.68, 0.64, 0.12, 3, 0.06), chairMaterial, [0, 0.96, -0.36], role.id)
  for (const x of [-0.25, 0.25]) {
    for (const z of [-0.28, 0.15]) {
      limb(group, [x, 0.08, z], [x, 0.58, z], 0.035, chairMaterial, role.id)
    }
  }

  addMesh(group, new THREE.CapsuleGeometry(0.27, 0.48, 6, 12), bodyMaterial, [0, 1.16, 0], role.id)
  addMesh(group, new THREE.CylinderGeometry(0.085, 0.09, 0.18, 12), skinMaterial, [0, 1.62, 0], role.id)
  addMesh(group, new THREE.SphereGeometry(0.22, 24, 18), skinMaterial, [0, 1.84, 0], role.id)
  const hair = addMesh(group, new THREE.SphereGeometry(0.225, 24, 16), hairMaterial, [0, 1.92, -0.01], role.id)
  hair.scale.set(1, 0.55, 1)
  addMesh(group, new THREE.SphereGeometry(0.025, 10, 8), skinMaterial, [0, 1.83, 0.218], role.id)
  for (const x of [-0.07, 0.07]) {
    addMesh(group, new THREE.SphereGeometry(0.016, 8, 6), eyeMaterial, [x, 1.88, 0.207], role.id)
  }

  for (const side of [-1, 1]) {
    limb(group, [side * 0.24, 1.43, 0], [side * 0.28, 1.17, 0.4], 0.065, bodyMaterial, role.id)
    addMesh(group, new THREE.SphereGeometry(0.07, 12, 8), skinMaterial, [side * 0.28, 1.17, 0.4], role.id)
    limb(group, [side * 0.14, 0.73, 0], [side * 0.17, 0.47, 0.31], 0.085, bodyMaterial, role.id)
    limb(group, [side * 0.17, 0.47, 0.31], [side * 0.17, 0.14, 0.31], 0.07, bodyMaterial, role.id)
    addMesh(group, new RoundedBoxGeometry(0.18, 0.1, 0.3, 2, 0.04), shoeMaterial, [side * 0.17, 0.09, 0.43], role.id)
  }

  const ringMaterial = new THREE.MeshBasicMaterial({ color: '#0071e3', transparent: true, opacity: 0, side: THREE.DoubleSide, name: `${role.name} · 发言光圈` })
  const ring = addMesh(group, new THREE.RingGeometry(0.48, 0.53, 40), ringMaterial, [0, 0.025, 0], role.id)
  ring.rotation.x = -Math.PI / 2
  ring.castShadow = false
  ring.receiveShadow = false

  peopleGroup.add(group)
  people.set(role.id, { group, bodyMaterial, ringMaterial, phase: index * 1.7 })
}

function syncPeople() {
  if (!peopleGroup) return
  for (const child of [...peopleGroup.children]) {
    disposeObject(child)
    peopleGroup.remove(child)
  }
  people.clear()
  props.roles.forEach((role, index) => buildPerson(role, index, props.roles.length))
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
    const targetScale = active ? 1.035 : 1
    entry.group.scale.lerp(new THREE.Vector3(targetScale, targetScale, targetScale), 0.08)
    const bob = reducedMotion.matches ? 0 : Math.sin(time * 0.0015 + entry.phase) * 0.012
    entry.group.position.y += (bob - entry.group.position.y) * 0.06
    const targetOpacity = active ? 0.56 + (reducedMotion.matches ? 0 : Math.sin(time * 0.004) * 0.12) : 0
    entry.ringMaterial.opacity += (targetOpacity - entry.ringMaterial.opacity) * 0.1
    entry.bodyMaterial.emissive.set(active ? '#0071e3' : '#000000')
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
    <div class="roundtable-labels">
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
    <span class="roundtable-hint">拖动旋转 · 点击人物编辑</span>
  </div>
</template>
