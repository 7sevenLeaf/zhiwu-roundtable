import { type BufferGeometry, MeshStandardMaterial, SkinnedMesh, Sphere } from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import type { RoleSnapshot } from '../../domain/interview'
import { campusModel } from '../../services/campusAppearance'
import type { WhitePersonRig } from './participant'

type Skin = SkinnedMesh<BufferGeometry, MeshStandardMaterial>

// Keep each seat's existing skeleton and animation references. Only the
// geometry and material are shared between instances of the same avatar.
function applySkin(target: SkinnedMesh, skin: Skin) {
  const rig = target.skeleton
  if (rig.bones.length !== skin.skeleton.bones.length ||
    rig.bones.some((bone, i) => bone.name !== skin.skeleton.bones[i].name ||
      !rig.boneInverses[i].equals(skin.skeleton.boneInverses[i]))) return

  if (!skin.geometry.boundingBox) skin.geometry.computeBoundingBox()
  if (!skin.geometry.boundingBox) return
  target.geometry = skin.geometry
  target.material = skin.material
  // Include the small head and hand gestures in the picking/culling bounds.
  target.boundingBox = skin.geometry.boundingBox.clone().expandByScalar(0.12)
  target.boundingSphere = target.boundingBox.getBoundingSphere(new Sphere())
}

export function createCampusSkins() {
  const loader = new GLTFLoader()
  const ready = new Map<string, Skin>()
  const pending = new Map<string, Promise<Skin | undefined>>()
  let closed = false

  function release(skin: Skin) {
    skin.geometry.dispose()
    const { map, normalMap, roughnessMap, metalnessMap } = skin.material
    for (const texture of new Set([map, normalMap, roughnessMap, metalnessMap])) {
      texture?.dispose()
    }
    skin.material.dispose()
    skin.skeleton.dispose()
  }

  async function load(key: string) {
    try {
      const { scene } = await loader.loadAsync(`${import.meta.env.BASE_URL}models/${key}.glb`)
      const mesh = scene.getObjectByProperty('isSkinnedMesh', true)
      if (!(mesh instanceof SkinnedMesh) || !(mesh.material instanceof MeshStandardMaterial) ||
        !mesh.geometry.hasAttribute('skinWeight') || !mesh.geometry.hasAttribute('skinIndex')) {
        throw new Error('缺少蒙皮数据')
      }
      const skin = mesh as Skin
      if (closed) {
        release(skin)
        return
      }
      ready.set(key, skin)
      return skin
    } catch (error) {
      console.warn(`圆桌形象 ${key} 加载失败，保留白模`, error)
    } finally {
      pending.delete(key)
    }
  }

  function attach(body: WhitePersonRig, role: RoleSnapshot) {
    if (closed || import.meta.env.VITE_CAMPUS_MODELS === 'false') return
    const target = body.object.getObjectByProperty('isSkinnedMesh', true)
    if (!(target instanceof SkinnedMesh)) return
    const key = campusModel(role)
    const cached = ready.get(key)
    if (cached) return applySkin(target, cached)
    const promise = pending.get(key) ?? load(key)
    pending.set(key, promise)
    void promise.then(skin => {
      if (skin && !closed && body.object.parent?.parent) applySkin(target, skin)
    })
  }

  function dispose() {
    closed = true
    ready.forEach(release)
    ready.clear()
    pending.clear()
  }

  return { attach, dispose }
}
