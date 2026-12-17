import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { conversationShot, roomView } from '../src/components/seminar/camera.ts'
import { speechParts } from '../src/domain/speech.ts'

test('气泡和记录按问题、讨论、结论分层展示，同类内容保留先后顺序', () => {
  assert.deepEqual(speechParts('建议先复现。每周只有两小时。可以拆开吗？时间有限。', false), [
    { kind: '问题', text: '可以拆开吗？' },
    { kind: '讨论', text: '每周只有两小时。\n时间有限。' },
    { kind: '结论', text: '建议先复现。' },
  ])
  assert.deepEqual(speechParts('时间有限。如何选？', true).map(part => part.kind), ['问题', '讨论'])
  assert.deepEqual(speechParts('建议先做实验。实验需要两小时。', false).map(part => part.kind), ['讨论', '结论'])
})

const left = { x: -0.96, z: -0.18 }
const middle = { x: 0, z: -0.975 }
const right = { x: 0.96, z: -0.18 }

for (const [name, aspect] of [['竖屏', 390 / 844], ['投屏', 16 / 9]]) {
  test(name + '发言换人时镜头转向新发言人，追问和回应都保留双方', () => {
    const shot = (who, previous, paired = false) =>
      conversationShot(who, previous, paired, aspect, aspect < 1, false)
    const opening = shot(left)
    const reply = shot(middle, left)
    assert.ok(Math.abs(opening.azimuth - reply.azimuth) > 0.25, '转镜幅度太小')
    assert.ok(Math.abs(opening.targetX - reply.targetX) > 0.5, '镜头仍固定在全桌中心')
    const question = shot(left, right, true)
    const answer = shot(right, left, true)
    assert.ok(question.targetX < 0 && answer.targetX > 0, '互换发言人后仍在使用同一构图')
  })
}

test('手动旋转和缩放的极限位置始终留在墙面和吊灯内侧，避开椅背', () => {
  const seats = [left, middle, right].map(seatPos => ({ seatPos }))
  for (const center of [{ x: 0, z: 0 }, left, middle, right]) {
    const target = { ...center, y: 1 }
    for (let angle = -1.15; angle <= 1.15; angle += 0.05) {
      for (const radius of [1.2, 1.6, 3, 6, 9, 12]) {
        for (const tilt of [0.012, 0.39]) {
          const eye = {
            x: target.x + radius * Math.sin(angle),
            z: target.z + radius * Math.cos(angle),
            y: target.y + radius * Math.tan(tilt),
          }
          const view = roomView(eye, target, seats)
          assert.ok(Math.abs(view.x) <= 4.551 && view.z >= -1.551 && view.z <= 10.401)
          assert.ok(view.y >= 1.13 && view.y <= 2.58)
          assert.ok(view.scale > 0 && Number.isFinite(view.scale))
          for (const { seatPos } of seats) assert.ok(Math.hypot(view.x - seatPos.x, view.z - seatPos.z) >= 0.579)
        }
      }
    }
  }
})

test('4 套校园 3D 人物模型与浑南实景图资产完整存在', () => {
  for (const rel of [
    '../public/models/student-f.glb',
    '../public/models/student-m.glb',
    '../public/models/teacher-f.glb',
    '../public/models/teacher-m.glb',
    '../src/assets/seminar/hunnan.png',
  ]) {
    assert.ok(existsSync(new URL(rel, import.meta.url)), `缺少融合资产：${rel}`)
  }
})

test('精选案例告别简单句并具备多导师分歧与 RAG 官方证据', () => {
  const plan = JSON.parse(readFileSync(new URL('../src/services/replay/cases/plan-01.json', import.meta.url), 'utf8'))
  const last = plan.snapshots.at(-1)
  const teachers = last.roles.filter(r => r.type === 'teacher')
  assert.ok(teachers.length >= 4, '应具备 4 位以上差异化导师')
  assert.ok(last.turns.length >= 10, '应具备多轮深度交锋')
  const teacherTurns = last.turns.filter(t => t.roleId !== 'stu')
  const avgLen = teacherTurns.reduce((acc, t) => acc + t.text.length, 0) / teacherTurns.length
  assert.ok(avgLen >= 180, `导师均长偏短：${avgLen}`)
  assert.ok(plan.evidence.filter(e => e.status === 'available' && e.sourceUrl?.startsWith('https://')).length >= 3)
  const kinds = new Set(plan.result.recommendations.map(r => r.kind))
  assert.ok(kinds.has('fact') && kinds.has('role_opinion') && kinds.has('model_inference'))
})
