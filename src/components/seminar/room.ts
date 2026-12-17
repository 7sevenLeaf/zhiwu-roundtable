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

export function createSeminarRoom(campus: THREE.Texture) {
  const room = new THREE.Group()
  const partition = new THREE.Group()
  const ceiling = new THREE.Group()
  const entrance = new THREE.Group()
  room.add(partition, ceiling, entrance)
  let section = room
  const frames = new THREE.MeshStandardMaterial({ color: '#494948', metalness: .58, roughness: .38 })
  const gasket = new THREE.MeshStandardMaterial({ color: '#333b40', roughness: .82 })
  const oak = new THREE.MeshStandardMaterial({ color: '#c89e72', roughness: .72 })
  const glass = new THREE.MeshPhysicalMaterial({
    color: '#cadce2', roughness: .12, transparent: true, opacity: .055, depthWrite: false,
  })
  function panel(w: number, h: number, d: number, x: number, y: number, z: number, mat: THREE.Material) {
    const part = new THREE.Mesh(new THREE.BoxGeometry(w,h,d),mat)
    part.position.set(x,y,z)
    section.add(part)
    return part
  }
  const carpet = acousticTexture(30)
  const floor = panel(16,.06,14,0,-.031,4.3,
    new THREE.MeshStandardMaterial({ color: '#c1b7a8', roughness: .96, bumpMap: carpet, bumpScale: .0008 }))
  floor.receiveShadow = true
  const sunPatch = new THREE.MeshBasicMaterial({color:'#ffebb6',opacity:.14,transparent:true,depthWrite:false})
  for (let i=-3;i<=2;i++) {
    const patch = new THREE.Mesh(new THREE.PlaneGeometry(1.1,4.65),sunPatch)
    patch.geometry.rotateX(-Math.PI/2)
    patch.geometry.applyMatrix4(new THREE.Matrix4().makeShear(0,0,0,0,.52,0))
    patch.position.set(i*1.22,.002,-.29)
    room.add(patch)
  }
  const seam = new THREE.MeshStandardMaterial({ color: '#b1b1ab', roughness: .97 })
  for (let i = -5; i <= 5; i++) {
    panel(.004,.001,12,i * 1.2,0,0,seam)
    panel(12,.001,.004,0,0,i * 1.2,seam)
  }
  // Full-height glazing and a pivot door behind the group. The window view remains visible through it.
  section = partition
  const z = -2.65
  for (let i = -4; i <= 4; i++) {
    const x = (i + .5) * 1.22
    panel(.023,2.88,.057,x,1.44,z,frames)
    panel(1.185,2.76,.009,x + .61,1.44,z,glass)
    panel(1.185,.017,.013,x + .61,1.06,z + .006,glass)
  }
  panel(11,.062,.07,0,2.85,z,frames)
  panel(11,.052,.064,0,.026,z,frames)
  const manifestation = new THREE.MeshStandardMaterial({ color: '#d7e0e1', roughness: .8, transparent: true, opacity: .17, depthWrite: false })
  panel(10.9,.078,.005,0,1.05,z + .008,manifestation)
  panel(.016,.46,.055,.51,1.04,z + .045,frames)
  for (const y of [.83,1.25]) panel(.016,.025,.075,.51,y,z + .028,gasket)
  section = room
  const wall = new THREE.MeshStandardMaterial({ color: '#adb8bf', roughness: .98 })
  for (const x of [-5.5,5.5]) {
    panel(.11,2.86,12,x,1.43,3.25,wall)
    panel(.13,.082,5.32,x,.041,.04,frames)
    for (let j = 0; j < 5; j++) panel(.115,2.8,.009,x,1.44,-2.2 + j,frames)
  }
  section = ceiling
  const ceilingSurface = new THREE.MeshStandardMaterial({ color: '#594235', roughness: .95 })
  panel(12,.06,12,0,2.98,3.25,ceilingSurface)
  for (let i = -28; i <= 28; i++) panel(.11,.07,11.8,i * .19,2.941,3.3,oak)
  const luminaire = new THREE.MeshStandardMaterial({ color: '#fff7e8', emissive: '#fff3d9', emissiveIntensity: 1.4, roughness: .5 })
  for (const x of [-2.4, 0, 2.4]) {
    panel(.075,.018,7,x,2.9,1.1,frames)
    panel(.045,.006,6.95,x,2.888,1.1,luminaire)
  }
  section = room
  const walnut = new THREE.MeshStandardMaterial({ color: '#886348', roughness: .82 })
  const books = ['#315373','#e6d7c3','#a86144','#8a9692','#d5ad77','#494643'].map(color =>
    new THREE.MeshStandardMaterial({ color }))
  for (const side of [-1, 1]) {
    const x = side * 3.55
    panel(1.8,2.91,.17,x,1.45,-2.42,walnut)
    panel(1.8,.68,.44,x,.34,-2.18,walnut)
    for (let i=0; i<4; i++) {
      panel(.442,.59,.035,x+(i-1.5)*.45,.375,-1.95,oak)
      panel(.075,.012,.025,x+(i-1.5)*.45,.61,-1.93,frames)
    }
    for (const offset of [-.88,0,.88]) panel(.035,2.26,.38,x+offset,1.79,-2.17,oak)
    for (let row = 0; row < 5; row++) {
      const y = .7 + row * .44
      panel(1.8,.035,.43,x,y,-2.16,oak)
      panel(1.75,.009,.012,x,y-.022,-1.97,luminaire)
      for (let i = 0; i < 34; i++) {
        const n = (i * 47 + row * 17 + side * 7 + 200) % 73
        if (i === 17 || (i + row * 4) % 17 < 4) continue
        const h = .22 + n * .0017
        panel(.042,h,.19,x+(i-17)*.049,y+.018+h/2,-2.11,books[n % books.length])
      }
    }
    for (let i = 0; i < 10; i++) panel(.045,2.9,.16,side*(1.98+i*.065),1.45,-2.19,oak)
    // Open passage with glass side lights at the camera entrance.
    section = entrance
    panel(2.5,2.86,.025,side*3.65,1.43,4.45,glass)
    panel(.055,2.9,.055,side*2.4,1.45,4.45,frames)
    section = room
    panel(.42,2.9,8,side*5.23,1.45,1.43,oak)
    for (let i=0;i<26;i++) panel(.06,2.85,.045,side*5,1.43,-2.1+i*.11,walnut)
  }
  // A wall print and a blue enamel inscription on the acoustic panels.
  const sign = document.createElement('canvas')
  sign.width = 1024
  sign.height = 256
  const ink = sign.getContext('2d')!
  ink.fillStyle = '#153b61'
  ink.fillRect(0,0,1024,256)
  ink.fillStyle = '#fff6e5'
  ink.font = '64px serif'
  ink.textAlign = 'center'
  ink.fillText('自强不息　知行合一',512,150)
  const inscription = new THREE.CanvasTexture(sign)
  inscription.colorSpace = THREE.SRGBColorSpace
  for (const side of [-1,1]) {
    const picture = new THREE.Mesh(new THREE.PlaneGeometry(2,side > 0 ? 1 : .5),
      new THREE.MeshBasicMaterial({ map: side > 0 ? campus : inscription, toneMapped: false }))
    picture.position.set(side*4.94,1.62,-.6)
    picture.rotation.y = -side*Math.PI/2
    room.add(picture)
  }
  for (const group of [room, partition, ceiling, entrance]) {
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

  // Recess the atrium and project the near paving onto the ground, sharing
  // UV seams so the wings and forecourt separate in perspective on orbit.
  const exterior = new THREE.Group()
  const haze = new THREE.Mesh(new THREE.PlaneGeometry(32,12),
    new THREE.MeshBasicMaterial({color:'#e0ecf6',transparent:true,opacity:.25,depthWrite:false}))
  haze.position.set(0,2,-5)
  exterior.add(haze)
  const facade = new THREE.MeshBasicMaterial({ map: campus, toneMapped: false })
  const xs = [-1,0,.40,.42,.58,.60,1,2]
  const depths = [4,0,0,-1,-1,0,0,4]
  const ys = [0,.26,1,1.6]
  for (let i=0;i<xs.length-1;i++) {
    for (let j=0;j<ys.length-1;j++) {
      const patch = new THREE.PlaneGeometry()
      const {position,uv} = patch.attributes
      for (let k=0;k<4;k++) {
        const col = i+k%2
        const u = xs[col], v = ys[j+(k<2 ? 1 : 0)]
        const z = v === 0 ? -3 : -14+depths[col]
        const scale = (3-z)/17
        position.setXYZ(k,(u-.5)*13*scale,v === 0 ? -.15 : 1.5+(v-.41)*6.5*scale,z)
        uv.setXY(k,u,Math.min(1,v))
      }
      exterior.add(new THREE.Mesh(patch,facade))
    }
  }
  // Static architecture shares a single draw call for every facade patch.
  const patches = exterior.children.filter((o): o is THREE.Mesh => o instanceof THREE.Mesh && o !== haze)
  exterior.add(new THREE.Mesh(mergeGeometries(patches.map(o=>o.geometry)),facade))
  for (const patch of patches) {
    exterior.remove(patch)
    patch.geometry.dispose()
  }
  room.add(exterior)
  return { room, partition, ceiling, entrance }
}
