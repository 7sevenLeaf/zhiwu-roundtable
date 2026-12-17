import assert from 'node:assert/strict'
import test from 'node:test'
import { Object3D } from 'three'
import { clips, perform, samplePose } from '../src/components/seminar/motion.ts'

function performer(phase = 0) {
  const parts = ['torso','head','neck','leftArm','rightArm','leftForearm','rightForearm','rightHand','pen','heldPen']
  return { ...Object.fromEntries(parts.map(name => [name,new Object3D()])), cue:'', since:0, phase, lookYaw:0 }
}

test('所有动作按时间顺序播放并回到坐姿', () => {
  for (const variants of Object.values(clips)) {
    for (const keys of variants) {
      assert.equal(keys[0][0],0)
      for (let i=1; i<keys.length; i++) assert.ok(keys[i][0]>keys[i-1][0])
      assert.ok(Object.values(samplePose(keys,keys.at(-1)[0])).every(v=>v===0))
    }
  }
})

test('听众错开动作，同一轮状态刷新不重播，新一轮重新触发', () => {
  const a = performer(), b = performer(1.45)
  const nod = (rig,turn,time) => perform(rig,'nodding','neutral',turn,.4,time,1/60,false)
  nod(a,'1',0)
  nod(b,'1',0)
  assert.notEqual(a.since,b.since)
  const start = a.since
  nod(a,'1',450)
  assert.equal(a.since,start)
  nod(a,'2',500)
  assert.ok(a.since>500)
})

test('写字时只有一支笔，打断或减少动态效果时收回', () => {
  const rig = performer()
  const write = (time,reduced=false) => perform(rig,'writing','focused','1',0,time,1/60,reduced)
  write(0)
  write(1050)
  assert.ok(rig.heldPen.visible && !rig.pen.visible)
  write(1060,true)
  assert.ok(!rig.heldPen.visible && rig.pen.visible)
  write(1080)
  perform(rig,'speaking','warm','2',0,1100,1/60,false)
  assert.ok(!rig.heldPen.visible && rig.pen.visible)
})
