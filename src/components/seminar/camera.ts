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
