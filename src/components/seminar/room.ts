import * as THREE from 'three'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'

export function createSeminarRoom(panorama: THREE.Texture) {
  const room = new THREE.Group()
  const partition = new THREE.Group()
  const ceiling = new THREE.Group()
  room.add(partition, ceiling)
  let section = room
  const frames = new THREE.MeshStandardMaterial({ color: '#697782', metalness: .45, roughness: .46 })
  const gasket = new THREE.MeshStandardMaterial({ color: '#47505a', roughness: .82 })
  const oak = new THREE.MeshStandardMaterial({ color: '#baa386', roughness: .83 })
  const glass = new THREE.MeshPhysicalMaterial({
    color: '#cadce2', roughness: .12, transparent: true, opacity: .11, depthWrite: false,
  })
  function panel(w: number, h: number, d: number, x: number, y: number, z: number, mat: THREE.Material) {
    const part = new THREE.Mesh(new THREE.BoxGeometry(w,h,d),mat)
    part.position.set(x,y,z)
    section.add(part)
    return part
  }
  const floor = panel(30,.06,30,0,-.031,0,
    new THREE.MeshStandardMaterial({ color: '#b5b2ad', roughness: .84 }))
  floor.receiveShadow = true
  const seam = new THREE.MeshStandardMaterial({ color: '#a5a29c', roughness: .97 })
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
  panel(11,.074,.076,0,2.85,z,frames)
  panel(11,.052,.064,0,.026,z,frames)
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
  const ceilingSurface = new THREE.MeshStandardMaterial({ color: '#d3d0c7', roughness: .95 })
  panel(12,.06,7.4,0,2.98,0,ceilingSurface)
  for (let i = -28; i <= 28; i++) panel(.045,.025,7.4,i * .14,2.94,0,oak)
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
