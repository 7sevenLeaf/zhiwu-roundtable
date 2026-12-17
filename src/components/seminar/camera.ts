interface Seat {
  x: number
  z: number
}

export function conversationShot(speaker: Seat, previous: Seat | undefined, paired: boolean,
  aspect: number, portrait: boolean, waiting: boolean) {
  const partner = paired ? previous : undefined
  const azimuth = Math.max(-.58, Math.min(.58,
    -speaker.x * .53 + (previous?.x ?? 0) * .12))
  const sin = Math.sin(azimuth)
  const cos = Math.cos(azimuth)
  // Leave space in front of the speaker. Two-person shots favour the new speaker
  // so exchanging roles also moves the camera when the seats stay the same.
  const weight = partner ? .43 : 0
  const lead = partner ? 0 : speaker.x * (portrait ? .13 : .27)
  const targetX = speaker.x + ((partner?.x ?? speaker.x) - speaker.x) * weight - lead * cos
  const targetZ = speaker.z + ((partner?.z ?? speaker.z) - speaker.z) * weight + lead * sin
  const fov = waiting ? 33 : 34
  const slope = Math.tan(fov * Math.PI / 360) * aspect
  function fit(seat: Seat) {
    const x = seat.x - targetX
    const z = seat.z - targetZ
    const side = x * cos - z * sin
    const depth = x * sin + z * cos
    return depth + (Math.abs(side) + .32) / slope
  }
  const radius = Math.max(partner ? 2.92 : 2.48, (portrait ? .68 : .84) / slope,
    fit(speaker), partner ? fit(partner) : 0)
  return { azimuth, radius, y: partner ? 1.52 : 1.39, targetX, targetZ,
    targetY: portrait ? .97 : 1.05, fov }
}

interface Point extends Seat { y: number }

// Interior clearances include the acoustic panels, glazing and suspended lights.
// Constrain the rendered view only so dragging back from a boundary stays smooth.
export function roomView(eye: Point, target: Point, seats: Iterable<{seatPos: Seat}>) {
  const dx = eye.x - target.x
  const dz = eye.z - target.z
  const requested = Math.hypot(dx, dz)
  if (requested < 1e-6) return { x: target.x, y: 1.4, z: target.z + 1, scale: 1 }
  const ux = dx / requested
  const uz = dz / requested
  const xLimit = Math.abs(ux) < 1e-6 ? Infinity : (Math.sign(ux)*4.55-target.x)/ux
  const zLimit = Math.abs(uz) < 1e-6 ? Infinity : uz > 0 ? (10.4-target.z)/uz : (-1.55-target.z)/uz
  let distance = Math.min(requested,xLimit,zLimit)
  // Keep close orbits out of chair backs and the seated participants.
  for (const {seatPos} of seats) {
    const x = seatPos.x - target.x
    const z = seatPos.z - target.z
    const across = x*uz-z*ux
    if (Math.abs(across) >= .58) continue
    const along = x*ux+z*uz
    const half = Math.sqrt(.58**2-across**2)
    if (Math.abs(distance-along) < half) distance = along+half
  }
  const scale = distance/requested
  return {
    x: target.x + ux*distance,
    y: Math.max(1.13, Math.min(2.58, target.y+(eye.y-target.y)*scale)),
    z: target.z + uz*distance,
    scale,
  }
}
