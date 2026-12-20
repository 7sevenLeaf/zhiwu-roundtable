import { animatePortrait } from './portrait'
import { MathUtils, type Object3D, Vector3 } from 'three'
import type { CharacterAction, CharacterEmotion } from '../../services/stageState'
import type { WhitePersonRig } from './participant'

// Angles are offsets from the seated rest pose, in radians.
interface Pose {
  lean: number
  pitch: number
  tilt: number
  left: number
  right: number
  spread: number
  wrist: number
  reach: number
}
type Key = [seconds: number, pose: Partial<Pose>]
const neutral: Pose = { lean: 0, pitch: 0, tilt: 0, left: 0, right: 0, spread: 0, wrist: 0, reach: 0 }
const penTip = new Vector3()
const nod: Key[] = [[0,{}],[.24,{pitch:.14,lean:.04}],[.53,{pitch:-.026}],[.8,{}]]
const explain: Key[] = [[0,{}],[.36,{lean:.075,right:.44,wrist:.46}],[.63,{lean:.06,right:.3,pitch:.08}],
  [.95,{lean:.05,right:.48,wrist:.55,spread:.11}],[1.55,{}]]
export const clips: Record<CharacterAction, Key[][]> = {
  idle: [[[0,{}],[2.5,{tilt:.03,lean:.016}],[5,{}]]],
  greeting: [[[0,{pitch:.17}],[.38,{pitch:-.07,lean:.02}],[.74,{pitch:.1,lean:.05}],[1.2,{}]]],
  listening: [[[0,{}],[.55,{lean:.062,tilt:.055}],[1.65,{lean:.04,tilt:.034}],[2.5,{}]]],
  thinking: [
    [[0,{}],[.5,{pitch:.21,tilt:.08}],[1.12,{pitch:.14,tilt:.05}],[1.55,{pitch:-.1}],[2,{}]],
    [[0,{}],[.45,{right:.84,lean:.08}],[.88,{lean:.14,right:1.31,reach:.48,pitch:.19,tilt:-.07}],
      [1.38,{lean:.14,right:1.31,reach:.48,pitch:.19,tilt:-.07}],[1.68,{right:.8}],[2.12,{}]],
  ],
  speaking: [explain, [[0,{}],[.43,{lean:.06,left:.31,right:.38,spread:.17,wrist:.42}],
    [.81,{lean:.06,left:.24,right:.24,spread:.26,pitch:.06}],[1.36,{}]],
    [[0,{}],[.26,{right:.51,lean:.05}],[.51,{right:.21,lean:.09,pitch:.1}],[1,{}]]],
  raising_hand: [[[0,{}],[.44,{right:.93,wrist:.9,lean:.11,pitch:-.04}],
    [.84,{right:.74,wrist:1,lean:.08}],[1.23,{right:.42,wrist:.68,pitch:.05}],[1.65,{}]]],
  nodding: [nod,[...nod,[1.01,{pitch:.09}],[1.3,{}]]],
  writing: [[[0,{}],[.36,{lean:.12,pitch:.33,right:.09,reach:.25}],
    [.6,{lean:.12,pitch:.36,reach:.25}],[1.45,{lean:.12,pitch:.34,reach:.27}],
    [1.67,{lean:.08,pitch:.14,right:.09,reach:.23}],[2,{}]]],
  celebrating: [[[0,{}],[.36,{lean:-.05,pitch:-.05}],[.82,{lean:.076,pitch:.14}],[1.5,{}]]],
}

export function samplePose(keys: Key[], time: number) {
  const pose = { ...neutral }
  for (let i=1; i<keys.length; i++) {
    const [end, to] = keys[i]
    if (time > end) continue
    const [start, from] = keys[i-1]
    const mix = MathUtils.smoothstep(time, start, end)
    for (const field of Object.keys(neutral) as (keyof Pose)[]) {
      pose[field] = MathUtils.lerp(from[field] ?? 0, to[field] ?? 0, mix)
    }
    break
  }
  return pose
}

export interface Performer extends WhitePersonRig {
  cue: string
  since: number
  phase: number
  lookYaw: number
  pen?: Object3D
  heldPen?: Object3D
}

export function perform(rig: Performer, action: CharacterAction, emotion: CharacterEmotion,
  turn: string, yaw: number, now: number, dt: number, reduced: boolean, text = '') {
  const cue = turn + '/' + action
  if (cue !== rig.cue) {
    const responding = ['thinking','nodding','listening','writing','celebrating'].includes(action)
    rig.cue = cue
    rig.since = now + (responding ? 100 + (rig.phase * 145) % 275 : 0)
  }
  const age = Math.max(0,now-rig.since) / 1000
  const p = reduced ? 0 : now / 1000 + rig.phase
  const variant = Math.floor(rig.phase + (turn.charCodeAt(turn.length-1) || 0))
  const model = rig.object.userData.campusModel
  const student = model === 'student-f'
  const refined = student || model === 'teacher-f'
  let cycle = action === 'idle' ? 5 : action === 'speaking' && age < 5.2 ? 2.6 : Infinity
  if (refined && action === 'speaking') cycle = student ? 3.65 : 3.1
  if (refined && action === 'listening') cycle = student ? 5.4 : 6.3
  const keys = clips[action]
  const phase = age % cycle
  const pose = reduced ? neutral : samplePose(keys[(variant + Math.floor(age/cycle)) % keys.length],phase)
  if (refined && !reduced) {
    const emphasis = action === 'speaking' ? 0.85 + 0.15 * Math.cos(Math.floor(age/cycle) * 2.4) : 1
    const amplitude = action === 'raising_hand' ? 0.88 : (student ? 0.58 : 0.74) * emphasis
    pose.left *= amplitude
    pose.right *= amplitude
    pose.wrist *= student ? 0.48 : 0.62
    pose.spread *= 0.55
    pose.reach *= 0.68
    pose.lean *= student ? 0.72 : 0.6
    pose.tilt *= student ? 0.85 : 0.55
    if (action === 'listening') pose.pitch += samplePose(nod, phase - 0.68).pitch * (student ? 0.6 : 0.42)
  }
  const writing = action === 'writing' && phase > .38 && phase < 1.66 && !reduced
  if (rig.pen) rig.pen.visible = !writing
  if (rig.heldPen) rig.heldPen.visible = writing
  const smooth = (value: number, goal: number) => reduced ? goal : MathUtils.damp(value,goal,12,dt)
  const gaze = now < rig.since && !reduced ? rig.lookYaw : yaw * (1 - pose.pitch * 2.6)
  rig.lookYaw = refined && !reduced ? MathUtils.damp(rig.lookYaw, gaze, student ? 6.8 : 5.6, dt) : smooth(rig.lookYaw, gaze)
  const lean = pose.lean + Math.sin(p*1.7)*.008
  const pitch = pose.pitch + Math.sin(p*.91)*.015 - (emotion === 'curious' ? .025 : 0)
  rig.torso.rotation.x = smooth(rig.torso.rotation.x,lean)
  rig.torso.rotation.y = rig.lookYaw * (refined ? 0.09 : 0.19)
  rig.neck.rotation.y = rig.lookYaw*.32
  rig.head.rotation.y = rig.lookYaw*.49 + Math.sin(p*.72)*.036
  rig.head.rotation.x = smooth(rig.head.rotation.x,pitch)
  rig.head.rotation.z = smooth(rig.head.rotation.z,pose.tilt + Math.sin(p*.63)*.013)
  // Counter-rotate the shoulders when leaning, keeping wrists above the table.
  const rest = refined ? 0.025 : 0.032
  rig.leftArm.rotation.x = smooth(rig.leftArm.rotation.x,-lean-rest-pose.left*.21)
  rig.rightArm.rotation.x = smooth(rig.rightArm.rotation.x,-lean-rest-pose.right*.21)
  rig.leftArm.rotation.z = smooth(rig.leftArm.rotation.z,pose.spread)
  rig.rightArm.rotation.z = smooth(rig.rightArm.rotation.z,-pose.spread)
  rig.leftForearm.rotation.x = smooth(rig.leftForearm.rotation.x,-pose.left)
  rig.rightForearm.rotation.x = smooth(rig.rightForearm.rotation.x,-pose.right)
  rig.rightForearm.rotation.y = smooth(rig.rightForearm.rotation.y,pose.reach + (writing ? Math.sin(p*17)*.035 : 0))
  rig.rightHand.rotation.z = smooth(rig.rightHand.rotation.z,pose.wrist)
  if (refined) {
    const face = rig.object.userData.expression
    if (face) animatePortrait(face, p, age, gaze - rig.lookYaw*.9, action === 'writing',
      action === 'speaking', text, dt, reduced)
    const stroke = writing ? Math.sin(p * 12) * 0.045 : 0
    rig.rightHand.rotation.x = smooth(rig.rightHand.rotation.x, stroke + pose.right * 0.14)
    if (writing && rig.heldPen && rig.object.parent) {
      // Keep the lower end of the 16 cm pen on the notebook in seat space.
      const pen = rig.heldPen
      pen.position.set(0.006, 0.042, 0.115)
      pen.localToWorld(penTip.set(0, -0.08, 0))
      rig.object.parent.worldToLocal(penTip)
      const correction = MathUtils.clamp(0.799 - penTip.y, -0.018, 0.018)
      pen.position.y += correction
    }
  }
}
