import { addFace } from './anatomy'
import { type BufferGeometry, EquirectangularReflectionMapping, LinearFilter, MathUtils, MeshStandardMaterial, SkinnedMesh, Sphere, type Texture } from 'three'
import { Vector4 } from 'three'
import { portraitMaterial } from './portrait'
import { EXRLoader } from 'three/addons/loaders/EXRLoader.js'
import forestURL from './forest.exr?url'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import type { RoleSnapshot } from '../../domain/interview'
import { campusModel } from '../../services/campusAppearance'
import type { WhitePersonRig } from './participant'

type Skin = SkinnedMesh<BufferGeometry, MeshStandardMaterial>

// Work on the cached, unposed mesh once. Fade the correction along the
// forearm so the fingers stay together and the elbow keeps its pivot.
function fitSeatedArms(skin: Skin, student: boolean) {
  const position = skin.geometry.getAttribute('position')
  const normal = skin.geometry.getAttribute('normal')
  for (let i = 0; i < position.count; i++) {
    const y = position.getY(i), z = position.getZ(i)
    if (y < 0.69 || y > 0.89 || z < 0.12) continue
    const t = MathUtils.clamp((z - 0.12) / 0.25, 0, 1)
    const lift = student ? 0.045 : 0.024
    position.setY(i, y + lift * t * t * (3 - 2 * t))
    const slope = lift * 6 * t * (1 - t) / 0.25
    const nx = normal.getX(i), ny = normal.getY(i), nz = normal.getZ(i) - slope * ny
    const length = Math.hypot(nx, ny, nz) || 1
    normal.setXYZ(i, nx / length, ny / length, nz / length)
  }
}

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
  let dark = false
  let studio: Texture | undefined
  let lighting: Promise<void> | undefined

  // Blender Material Preview: Forest (Greg Zaal, Poly Haven, CC0).
  // Share one environment across all seats. Three prefilters it for PBR.
  function setStudio(material: MeshStandardMaterial, key: string) {
    if (!studio) return
    material.envMap = studio
    if (material.map) {
      // The small UV islands in the face atlas bleed into the white padding
      // at distant mip levels. Keep bilinear filtering inside the islands.
      material.map.minFilter = LinearFilter
      material.map.generateMipmaps = false
      material.map.needsUpdate = true
    }
    material.envMapIntensity = dark ? 0.45 : 1
    const student = key === 'student-f'
    const warmSkin = key === 'teacher-f' || student
    material.customProgramCacheKey = () => student ? 'campus-student-hair-v1'
      : warmSkin ? 'campus-forest-rose-' + key : 'campus-forest-agx-v1'
    material.onBeforeCompile = shader => {
      if (warmSkin) {
        // Bind-space coordinates keep the blush attached during head gestures.
        const varying = 'varying vec3 portraitPosition;\n'
        shader.vertexShader = varying + shader.vertexShader.replace(
          '#include <begin_vertex>', '#include <begin_vertex>\nportraitPosition = position;')
        shader.fragmentShader = varying + shader.fragmentShader.replace('#include <color_fragment>', `
          #include <color_fragment>
          vec3 base = diffuseColor.rgb;
          float skin = smoothstep(0.035, 0.14, base.r - max(base.g, base.b))
                     * smoothstep(0.12, 0.4, base.r);
          vec2 face = vec2(abs(portraitPosition.x), portraitPosition.y);
          vec2 cheek = (face - vec2(${student ? '0.034, 1.113' : '0.036, 1.111'})) / vec2(0.026, 0.019);
          vec2 lip = (face - vec2(0.0, 1.085)) / vec2(0.023, 0.008);
          ${student ? `
            skin *= smoothstep(1.025, 1.065, portraitPosition.y)
                  * smoothstep(0.045, 0.08, portraitPosition.z) * 0.62;
          ` : ''}
          float front = smoothstep(0.0, 0.03, portraitPosition.z);
          float rose = front * (0.22 * exp(-dot(cheek, cheek)) + 0.24 * exp(-dot(lip, lip)));
          vec3 tint = vec3(1.0, 0.83, 0.76) + rose * vec3(0.16, -1.0, -0.56);
          diffuseColor.rgb *= mix(vec3(1.0), tint, skin);
        `)
      }
      if (student) {
        // Offset the ponytail before skinning, fading to zero at the tie and shirt.
        shader.vertexShader = shader.vertexShader.replace('#include <skinning_vertex>', `
          float tail = smoothstep(0.102, 0.131, -position.z)
                     * (1.0 - smoothstep(0.042, 0.062, abs(position.x)))
                     * smoothstep(0.75, 0.85, position.y)
                     * (1.0 - smoothstep(0.99, 1.12, position.y));
          transformed.z -= 0.012 * tail;
          #include <skinning_vertex>
        `)
      }
      if (warmSkin) {
        shader.fragmentShader = shader.fragmentShader
          .replace('#include <roughnessmap_fragment>', `
            #include <roughnessmap_fragment>
            float cap = smoothstep(1.145, 1.17, portraitPosition.y);
            float back = smoothstep(0.06, 0.104, -portraitPosition.z)
                       * smoothstep(0.76, 0.81, portraitPosition.y)
                       * (1.0 - smoothstep(${student ? '0.046, 0.066' : '0.078, 0.10'}, face.x));
            float darkStrand = 1.0 - smoothstep(0.06, 0.22, max(base.r, max(base.g, base.b)));
            float hair = max(cap, back) * darkStrand * ${student ? '1.0' : '0.65'};
            diffuseColor.rgb = mix(diffuseColor.rgb, base * vec3(0.48, 0.52, 0.59), hair);
            roughnessFactor = mix(roughnessFactor, max(roughnessFactor, 0.64), hair);
          `)
          .replace('#include <opaque_fragment>', `
            outgoingLight -= totalSpecular * (0.6 * hair);
            #include <opaque_fragment>
          `)
      }
      // Keep a little room lighting for shadows and the night-time colour cast.
      shader.fragmentShader = shader.fragmentShader
        .replace('#include <lights_fragment_begin>', `
          #include <lights_fragment_begin>
          reflectedLight.directDiffuse *= 0.18;
          reflectedLight.directSpecular *= 0.18;
          #ifdef RE_IndirectDiffuse
            irradiance *= 0.18;
          #endif
        `)
        .replace('#include <tonemapping_fragment>', `
          #ifdef TONE_MAPPING
            gl_FragColor.rgb = AgXToneMapping(gl_FragColor.rgb);
          #endif
        `)
    }
    material.needsUpdate = true
  }

  function setDark(value: boolean) {
    dark = value
    portraits.forEach(m => { m.envMapIntensity = dark ? 0.45 : 1 })
    if (studio) ready.forEach(({ material }) => { material.envMapIntensity = dark ? 0.45 : 1 })
  }

  const portraits = new Set<MeshStandardMaterial>()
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
      lighting ??= new EXRLoader().loadAsync(forestURL).then(texture => {
        if (closed) return texture.dispose()
        texture.mapping = EquirectangularReflectionMapping
        studio = texture
        ready.forEach(({ material }, model) => setStudio(material, model))
      }).catch(error => console.warn('角色环境光加载失败，沿用圆桌灯光', error))
      const folder = (key === 'student-f' || key === 'teacher-f') ? 'sculpt/' : ''
      const { scene } = await loader.loadAsync(`${import.meta.env.BASE_URL}models/${folder}${key}.glb`)
      const mesh = scene.getObjectByProperty('isSkinnedMesh', true)
      if (!(mesh instanceof SkinnedMesh) || !(mesh.material instanceof MeshStandardMaterial) ||
        !mesh.geometry.hasAttribute('skinWeight') || !mesh.geometry.hasAttribute('skinIndex')) {
        throw new Error('缺少蒙皮数据')
      }
      const skin = mesh as Skin
      await lighting
      if (closed) {
        release(skin)
        return
      }
      if (key === 'teacher-f' || key === 'student-f') fitSeatedArms(skin, key === 'student-f')
      setStudio(skin.material, key)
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
    const key = import.meta.env.DEV && role.type === 'student' && new URLSearchParams(location.search).has('portraitPair')
      ? 'student-f' : campusModel(role)
    body.object.userData.campusModel = key
    function bind(mesh: SkinnedMesh, skin: Skin) {
      applySkin(mesh, skin)
      if (!studio || mesh.geometry !== skin.geometry ||
          (key !== 'student-f' && key !== 'teacher-f')) return
      const face = new Vector4(0,0,0,0)
      body.object.userData.expression = face
      const material = portraitMaterial(skin.material, key === 'student-f', face)
      addFace(mesh, key === "student-f", face, material)
      portraits.add(material)
      material.addEventListener('dispose', () => portraits.delete(material))
      mesh.material = material
      mesh.userData.clonedRoleMaterial = true
    }
    const cached = ready.get(key)
    if (cached) return bind(target, cached)
    const promise = pending.get(key) ?? load(key)
    pending.set(key, promise)
    void promise.then(skin => {
      if (skin && !closed && body.object.parent?.parent) bind(target, skin)
    })
  }

  function dispose() {
    closed = true
    portraits.forEach(material => material.dispose())
    ready.forEach(release)
    ready.clear()
    studio?.dispose()
    pending.clear()
  }

  return { attach, dispose, setDark }
}
