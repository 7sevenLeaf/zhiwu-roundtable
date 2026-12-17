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

export function createWhitePerson(template: WhitePersonTemplate): WhitePersonRig {
  const object = clone(template.object) as THREE.Group
  object.traverse((part) => {
    if (!(part instanceof THREE.Mesh)) return
    part.castShadow = true
    part.receiveShadow = true
    part.userData.sharedWhitePerson = true
    const materials = Array.isArray(part.material) ? part.material : [part.material]
    for (const material of materials) {
      if (material instanceof THREE.MeshStandardMaterial) {
        material.roughness = Math.max(material.roughness, 0.55)
        material.envMapIntensity = 0.72
      }
    }
  })
  return {
    object,
    rightHand: requiredPart(object, 'hand_R'),
    neck: requiredPart(object, 'neck'),
    torso: requiredPart(object, 'chest'),
    head: requiredPart(object, 'head'),
    leftArm: requiredPart(object, 'arm_L'),
    rightArm: requiredPart(object, 'arm_R'),
    leftForearm: requiredPart(object, 'forearm_L'),
    rightForearm: requiredPart(object, 'forearm_R'),
  }
}
