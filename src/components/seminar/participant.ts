import * as THREE from 'three'
import topology from '../../assets/seminar/face-topology.json'

export type Portrait = 0 | 1 | 2

// Coordinates in a single 512px atlas tile, registered to the chin, lips, nose, eyes and hairline.
const registration = [
  { center: 259, scale: 20.5, rows: [485, 395, 342, 251, 112], skin: '#c7987f', sleeve: '#d3c6b1' },
  { center: 258, scale: 20.1, rows: [484, 395, 340, 249, 107], skin: '#c4967f', sleeve: '#383b45' },
  { center: 260, scale: 21.4, rows: [487, 396, 333, 241, 96], skin: '#b58671', sleeve: '#807266' },
]
const heights = [-9.4, -4.3, -1.12, 2.6, 8.26]

function imageRow(y: number, rows: number[]) {
  let hi = 1
  while (hi < heights.length - 1 && y > heights[hi]) hi++
  return THREE.MathUtils.mapLinear(y, heights[hi - 1], heights[hi], rows[hi - 1], rows[hi])
}

function atlasUV(tile: Portrait, x: number, y: number, clothing = false) {
  return [(tile * 512 + x) / 1536, 1 - ((clothing ? 512 : 0) + y) / 1536]
}

function surface(points: number[], uv: number[], indices: number[]) {
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(points, 3))
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
  geo.setIndex(indices)
  geo.computeVertexNormals()
  return geo
}

// The open boundary of the canonical face, running from the right temple over the forehead.
const rim = [356,389,251,284,332,297,338,10,109,67,103,54,21,162,127,234,93,132,
  58,172,136,150,149,176,148,152,377,400,378,379,365,397,288,361,323,454]

function sculptHead(tile: Portrait, atlas: THREE.Texture) {
  const { center, scale, rows } = registration[tile]
  const uv: number[] = []
  const positions: number[] = []
  const indices = [...topology.indices]
  const blink: number[] = [], speech: number[] = [], brow: number[] = []
  const width = tile === 2 ? 0.0118 : 0.0109
  const gaussian = (v: number) => Math.exp(-v * v)
  for (let i = 0; i < topology.positions.length; i += 3) {
    const [x,y,z] = topology.positions.slice(i, i + 3)
    positions.push(x * width, y * 0.0112, z * 0.0115)
    uv.push(...atlasUV(tile, center + x * scale, imageRow(y, rows)))
    const eye = gaussian((Math.abs(x) - 3.15) / 1.5) * gaussian((y - 2.6) / 0.9)
    blink.push(0, (2.58 - y) * 0.011 * eye, 0)
    const jaw = THREE.MathUtils.smoothstep(-y, 4.15, 5.3) * gaussian(x / 4)
    speech.push(0, -0.008 * jaw, -0.002 * jaw)
    brow.push(0, 0.0035 * gaussian((y - 4.1) / 0.7) * gaussian((Math.abs(x) - 3.1) / 1.8), 0)
  }

  // Continue the temples, jaw and forehead into one closed cranium. The crown and nape
  // have different profiles so the head also reads in three-quarter and over-shoulder views.
  let last = [...rim]
  for (let row = 0; row <= 16; row++) {
    const angle = row * Math.PI / 32
    const back = Math.sin(angle), radius = Math.cos(angle)
    const current: number[] = []
    for (let j = 0; j < rim.length; j++) {
      const index = rim[j] * 3
      const [x, y, z] = topology.positions.slice(index, index + 3)
      const upper = THREE.MathUtils.smoothstep(y, -4, 7)
      current.push(positions.length / 3)
      positions.push(x * width * radius * (1 + 0.16 * back),
        (y * radius + 1.6 * back + 4.7 * Math.sin(2 * angle) * upper) * 0.0112,
        (z * (1 - back) - 11.1 * back) * 0.0115)
      const zSide = positions[positions.length - 1] / .0115
      const ySide = positions[positions.length - 2] / .0112
      const sideX = THREE.MathUtils.clamp(238 - zSide * 20, 41, tile === 0 ? 419 : 450)
      const sideY = THREE.MathUtils.clamp(285 - ySide * 20.1, 24, 448)
      uv.push((tile * 512 + sideX) / 1536, 1 - (1024 + sideY) / 1536)
      blink.push(0,0,0); speech.push(0,0,0); brow.push(0,0,0)
    }
    for (let j = 0; row > 0 && j < rim.length; j++) {
      const n = (j + 1) % rim.length
      indices.push(last[j], current[j], last[n], last[n], current[j], current[n])
    }
    last = current
  }
  const geo = surface(positions, uv, indices)
  geo.morphTargetsRelative = true
  geo.morphAttributes.position = [blink, speech, brow].map(values => new THREE.Float32BufferAttribute(values, 3))
  const material = new THREE.MeshStandardMaterial({ map: atlas, roughness: 0.84, side: THREE.DoubleSide })
  const mesh = new THREE.Mesh(geo, material)
  mesh.castShadow = true
  return mesh
}

function garment(tile: Portrait, atlas: THREE.Texture) {
  // Cross sections from seated hem to collar. Width and depth vary independently.
  const sections = [[0,.16,.106,492],[.09,.172,.11,430],[.23,.164,.102,310],
    [.35,.187,.12,195],[.445,.212,.108,105],[.485,.19,.088,76],[.515,.095,.066,57],[.53,.059,.055,50]]
  const positions: number[] = [], uv: number[] = [], indices: number[] = []
  const segments = 40
  for (const [row, [y,w,d,pixelY]] of sections.entries()) {
    for (let i = 0; i <= segments; i++) {
      const angle = i / segments * Math.PI * 2 - Math.PI
      const side = Math.sin(angle), front = Math.cos(angle)
      positions.push(w * side, y, d * front + (row < 2 ? 0.015 : 0))
      const x = front >= 0 ? 256 + 368 * w * side * 2 : 78 + 19 * side
      uv.push(...atlasUV(tile, x, pixelY, true))
      if (i < segments && row < sections.length - 1) {
        const a = row * (segments + 1) + i, b = a + segments + 1
        indices.push(a,a+1,b, a+1,b+1,b)
      }
    }
  }
  const mesh = new THREE.Mesh(surface(positions,uv,indices),
    new THREE.MeshStandardMaterial({ map: atlas, roughness: .93, side: THREE.DoubleSide }))
  mesh.castShadow = true
  return mesh
}

export function createUpperBody(tile: Portrait, atlas: THREE.Texture) {
  const torso = new THREE.Group()
  torso.position.set(0, .535, -.045)
  torso.add(garment(tile,atlas))
  const { skin, sleeve } = registration[tile]
  const skinMat = new THREE.MeshStandardMaterial({ color: skin, roughness: .86 })
  const cloth = new THREE.MeshStandardMaterial({ color: sleeve, roughness: .95 })
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(.047,.057,.107,20), skinMat)
  neck.position.set(0,.553,.006)
  torso.add(neck)
  const head = new THREE.Group()
  head.position.set(0,.674,.015)
  torso.add(head)
  const face = sculptHead(tile,atlas)
  head.add(face)

  function arm(side: number) {
    const shoulder = new THREE.Group()
    shoulder.position.set(.178 * side,.444,0)
    const sleeveMesh = new THREE.Mesh(new THREE.LatheGeometry([
      new THREE.Vector2(.037,-.248),new THREE.Vector2(.049,-.20),new THREE.Vector2(.055,-.12),
      new THREE.Vector2(.065,-.04),new THREE.Vector2(.058,.017),new THREE.Vector2(.02,.047)
    ],20),cloth)
    sleeveMesh.castShadow = true
    shoulder.add(sleeveMesh)
    const elbow = new THREE.Group()
    elbow.position.y = -.233
    elbow.rotation.x = -1.08
    shoulder.add(elbow)
    const forearm = new THREE.Mesh(new THREE.CylinderGeometry(.047,.032,.205,18),cloth)
    forearm.position.y = -.097
    forearm.castShadow = true
    elbow.add(forearm)
    const hand = new THREE.Group()
    hand.position.y = -.215
    elbow.add(hand)
    const palm = new THREE.Mesh(new THREE.SphereGeometry(1,16,12),skinMat)
    palm.scale.set(.031,.046,.014)
    hand.add(palm)
    for (let i=0;i<4;i++) {
      const finger = new THREE.Mesh(new THREE.CapsuleGeometry(.0065,.034 - .005 * Math.abs(i-1),3,8),skinMat)
      finger.position.set(side * (i - 1.5) * .014,-.049 + .003 * Math.abs(i-1),.004)
      finger.rotation.x = -.16
      hand.add(finger)
    }
    const thumb = new THREE.Mesh(new THREE.CapsuleGeometry(.009,.031,3,8),skinMat)
    thumb.position.set(-side * .029,-.019,.007)
    thumb.rotation.z = -side * .41
    hand.add(thumb)
    torso.add(shoulder)
    return shoulder
  }
  return {torso,head,face,leftArm:arm(-1),rightArm:arm(1)}
}

export function createSeatedLeg(side: number, student: boolean) {
  const leg = new THREE.Group()
  leg.position.x = side * .107
  const denim = new THREE.MeshStandardMaterial({ color: student ? '#536578' : '#444851', roughness: .96 })
  // Continuous trouser panels, measured along the hip, thigh, bent knee, calf and ankle.
  const profile = [[.555,-.15,.087,.085],[.555,-.06,.096,.088],[.55,.07,.092,.082],
    [.54,.18,.085,.077],[.515,.245,.078,.075],[.475,.264,.074,.072],
    [.424,.263,.07,.066],[.339,.256,.064,.063],[.214,.248,.055,.053],
    [.124,.251,.052,.046],[.112,.251,.056,.049],[.082,.252,.051,.046]]
  const vertices: number[] = [], uv: number[] = [], indices: number[] = []
  const sides = 18
  for (const [row, [y,z,width,depth]] of profile.entries()) {
    const before = profile[Math.max(0,row-1)], after = profile[Math.min(profile.length-1,row+1)]
    const tilt = Math.atan2(after[0]-before[0],after[1]-before[1])
    for (let i = 0; i <= sides; i++) {
      const a = i / sides * 2 * Math.PI
      const fold = Math.sin(a * 3 + row * .75) * .0025
      vertices.push(Math.cos(a) * (width + fold), y + Math.sin(a) * depth * Math.cos(tilt),
        z - Math.sin(a) * depth * Math.sin(tilt))
      uv.push(i/sides,row/(profile.length-1))
      if (i < sides && row < profile.length-1) {
        const n = row * (sides+1) + i, m = n + sides + 1
        indices.push(n,n+1,m, n+1,m+1,m)
      }
    }
  }
  const trouser = new THREE.Mesh(surface(vertices,uv,indices),denim)
  trouser.castShadow = true
  leg.add(trouser)
  const shoe = new THREE.Mesh(new THREE.SphereGeometry(1,20,12),
    new THREE.MeshStandardMaterial({color: student ? '#d8d3c9' : '#493d38',roughness:.66}))
  shoe.scale.set(.055,.052,.129)
  shoe.position.set(0,.056,.306)
  shoe.castShadow = true
  leg.add(shoe)
  const sole = new THREE.Mesh(new THREE.CylinderGeometry(1,1,.013,26),
    new THREE.MeshStandardMaterial({color: student ? '#a9a49b' : '#37312d',roughness:.9}))
  sole.scale.set(.056,1,.129)
  sole.position.set(0,.007,.306)
  leg.add(sole)
  return leg
}
