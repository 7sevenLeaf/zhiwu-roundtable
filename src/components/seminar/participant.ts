import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js'
import { clone } from 'three/addons/utils/SkeletonUtils.js'

export interface WhitePersonTemplate {
  object: THREE.Group
}

export interface WhitePersonRig {
  object: THREE.Group
  rightHand: THREE.Object3D
  neck: THREE.Object3D
  torso: THREE.Object3D
  head: THREE.Object3D
  leftArm: THREE.Object3D
  rightArm: THREE.Object3D
  leftForearm: THREE.Object3D
  rightForearm: THREE.Object3D
  roleMaterials: THREE.MeshStandardMaterial[]
}

let templatePromise: Promise<WhitePersonTemplate> | undefined

export function loadWhitePerson() {
  if (!templatePromise) {
    const draco = new DRACOLoader()
    draco.setDecoderPath(`${import.meta.env.BASE_URL}draco/`)
    const loader = new GLTFLoader()
    loader.setDRACOLoader(draco)
    templatePromise = loader.loadAsync(`${import.meta.env.BASE_URL}models/white-person.glb`)
      .then((model) => ({ object: model.scene }))
      .finally(() => draco.dispose())
  }
  return templatePromise
}

function requiredPart(root: THREE.Object3D, name: string) {
  const part = root.getObjectByName(name)
  if (!part) throw new Error(`统一白色人物缺少部件：${name}`)
  return part
}

function isHeadDescendant(node: THREE.Object3D, headRoot: THREE.Object3D): boolean {
  let cur: THREE.Object3D | null = node
  while (cur) {
    if (cur === headRoot) return true
    cur = cur.parent
  }
  return false
}

export function createWhitePerson(
  template: WhitePersonTemplate,
  accentHex?: string,
  isStudent = false,
): WhitePersonRig {
  const object = clone(template.object) as THREE.Group
  const head = requiredPart(object, 'head')
  const roleMaterials: THREE.MeshStandardMaterial[] = []
  const accentColor = accentHex ? new THREE.Color(accentHex) : null

  object.traverse((part) => {
    if (!(part instanceof THREE.Mesh)) return
    part.castShadow = true
    part.receiveShadow = true
    part.userData.sharedWhitePerson = true

    const isHead = isHeadDescendant(part, head)
    const rawMaterials = Array.isArray(part.material) ? part.material : [part.material]

    if (accentColor) {
      const cloned = rawMaterials.map((material) => {
        if (!(material instanceof THREE.MeshStandardMaterial)) return material
        const copy = material.clone()
        copy.roughness = Math.max(copy.roughness, 0.52)
        copy.envMapIntensity = 0.78

        if (isHead) {
          // Keep sculptural ceramic head bright with only a whisper of accent warmth
          copy.color.set('#f7f9fc').lerp(accentColor, 0.05)
        } else {
          // Give torso & limbs a refined architectural porcelain tint per persona
          const mixWeight = isStudent ? 0.16 : 0.24
          copy.color.set('#f1f4f8').lerp(accentColor, mixWeight)
          copy.emissive.copy(accentColor)
          copy.emissiveIntensity = 0.04
        }
        roleMaterials.push(copy)
        return copy
      })
      part.material = Array.isArray(part.material) ? cloned : cloned[0]
      part.userData.clonedRoleMaterial = true
    } else {
      for (const material of rawMaterials) {
        if (material instanceof THREE.MeshStandardMaterial) {
          material.roughness = Math.max(material.roughness, 0.55)
          material.envMapIntensity = 0.72
        }
      }
    }
  })

  return {
    object,
    rightHand: requiredPart(object, 'hand_R'),
    neck: requiredPart(object, 'neck'),
    torso: requiredPart(object, 'chest'),
    head,
    leftArm: requiredPart(object, 'arm_L'),
    rightArm: requiredPart(object, 'arm_R'),
    leftForearm: requiredPart(object, 'forearm_L'),
    rightForearm: requiredPart(object, 'forearm_R'),
    roleMaterials,
  }
}
