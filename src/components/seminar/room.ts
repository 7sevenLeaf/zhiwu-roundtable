import * as THREE from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'

function acousticTexture(repeat: number) {
  const size = 64
  const data = new Uint8Array(size * size * 4)
  for (let i = 0; i < size * size; i++) {
    const value = 116 + ((i * 37 + Math.floor(i / size) * 19) % 27)
    data[i * 4] = value
    data[i * 4 + 1] = value
    data[i * 4 + 2] = value
    data[i * 4 + 3] = 255
  }
  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat)
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping
  texture.repeat.set(repeat, repeat)
  texture.magFilter = THREE.LinearFilter
  texture.minFilter = THREE.LinearMipmapLinearFilter
  texture.needsUpdate = true
  return texture
}

export function createSeminarRoom(panorama: THREE.Texture) {
  const room = new THREE.Group()
  const partition = new THREE.Group()
  const ceiling = new THREE.Group()
  room.add(partition, ceiling)
  let section = room
  const frames = new THREE.MeshStandardMaterial({ color: '#424d54', metalness: .58, roughness: .38 })
  const gasket = new THREE.MeshStandardMaterial({ color: '#333b40', roughness: .82 })
  const oak = new THREE.MeshStandardMaterial({ color: '#b29a7c', roughness: .72 })
  const glass = new THREE.MeshPhysicalMaterial({
    color: '#cadce2', roughness: .12, transparent: true, opacity: .11, depthWrite: false,
  })
  function panel(w: number, h: number, d: number, x: number, y: number, z: number, mat: THREE.Material) {
    const part = new THREE.Mesh(new THREE.BoxGeometry(w,h,d),mat)
    part.position.set(x,y,z)
    section.add(part)
    return part
  }
  const carpet = acousticTexture(30)
  const floor = panel(30,.06,30,0,-.031,0,
    new THREE.MeshStandardMaterial({ color: '#aaa9a3', roughness: .96, bumpMap: carpet, bumpScale: .0008 }))
  floor.receiveShadow = true
  const seam = new THREE.MeshStandardMaterial({ color: '#a1a19b', roughness: .97 })
  for (let i = -5; i <= 5; i++) {
    panel(.004,.001,12,i * 1.2,0,0,seam)
    panel(12,.001,.004,0,0,i * 1.2,seam)
  }
  // Full-height glazing and a pivot door behind the group. The window view remains visible through it.
  section = partition
  const z = -2.65
  for (let i = -4; i <= 4; i++) {
    const x = i * 1.22 + .42
    panel(.035,2.88,.057,x,1.44,z,frames)
    panel(1.185,2.76,.009,x + .61,1.44,z,glass)
    panel(1.185,.017,.013,x + .61,1.06,z + .006,glass)
  }
  panel(11,.062,.07,0,2.85,z,frames)
  panel(11,.052,.064,0,.026,z,frames)
  const manifestation = new THREE.MeshStandardMaterial({ color: '#d7e0e1', roughness: .8, transparent: true, opacity: .32, depthWrite: false })
  panel(10.9,.16,.005,0,1.05,z + .008,manifestation)
  panel(.016,.46,.055,.32,1.04,z + .045,frames)
  for (const y of [.83,1.25]) panel(.016,.025,.075,.32,y,z + .028,gasket)
  section = room
  const wall = new THREE.MeshStandardMaterial({ color: '#adb8bf', roughness: .98 })
  for (const x of [-10,10]) {
    panel(.11,2.86,5.3,x,1.43,.04,wall)
    panel(.13,.082,5.32,x,.041,.04,frames)
    for (let j = 0; j < 5; j++) panel(.115,2.8,.009,x,1.44,-2.2 + j,frames)
  }
  section = ceiling
  const ceilingSurface = new THREE.MeshStandardMaterial({ color: '#d7d4cc', roughness: .95 })
  panel(12,.06,7.4,0,2.98,0,ceilingSurface)
  for (let i = -11; i <= 11; i++) panel(.06,.028,3.8,i * .24,2.938,-.55,oak)
  const luminaire = new THREE.MeshStandardMaterial({ color: '#fff7e8', emissive: '#fff3d9', emissiveIntensity: 1.4, roughness: .5 })
  for (const x of [-2.4, 0, 2.4]) {
    panel(.075,.018,1.7,x,2.9,.72,frames)
    panel(.045,.006,1.62,x,2.888,.72,luminaire)
  }
  for (const group of [room, partition, ceiling]) {
    const batches = new Map<THREE.Material, THREE.BufferGeometry[]>()
    for (const piece of [...group.children]) {
      if (!(piece instanceof THREE.Mesh)) continue
      piece.updateMatrix()
      piece.geometry.applyMatrix4(piece.matrix)
      const geometries = batches.get(piece.material) ?? []
      geometries.push(piece.geometry)
      batches.set(piece.material, geometries)
      group.remove(piece)
    }
    for (const [material, parts] of batches) {
      const geometry = mergeGeometries(parts)
      const mesh = new THREE.Mesh(geometry, material)
      mesh.receiveShadow = group === room
      group.add(mesh)
      for (const part of parts) part.dispose()
    }
  }
  // Place the far wall beyond the partition, so that the campus view has parallax
  // and its sill stays level with the room when the viewer moves around the table.
  const view = new THREE.PlaneGeometry(12,3.7)
  const uv = view.getAttribute('uv')
  for (let i = 0; i < uv.count; i++) {
    uv.setXY(i, .17 + uv.getX(i) * .66, .384 + uv.getY(i) * .31)
  }
  const windows = new THREE.Mesh(view, new THREE.MeshBasicMaterial({ map: panorama, toneMapped: false }))
  windows.position.set(0,1.85,-4.7)
  partition.add(windows)
  return { room, partition, ceiling }
}
