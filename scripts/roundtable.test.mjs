import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { conversationShot } from '../src/components/seminar/camera.ts'

const left = { x: -.96, z: -.18 }
const middle = { x: 0, z: -.975 }
const right = { x: .96, z: -.18 }

for (const [name, aspect] of [['竖屏',390/844], ['投屏',16/9]]) {
  test(name + '发言换人时镜头转向新发言人，追问和回应都保留双方', () => {
    const shot = (who, previous, paired = false) =>
      conversationShot(who,previous,paired,aspect,aspect<1,false)
    const opening = shot(left)
    const reply = shot(middle,left)
    assert.ok(Math.abs(opening.azimuth - reply.azimuth) > .25, '转镜幅度太小')
    assert.ok(Math.abs(opening.targetX - reply.targetX) > .5, '镜头仍固定在全桌中心')
    const question = shot(left,right,true)
    const answer = shot(right,left,true)
    assert.ok(question.targetX < 0 && answer.targetX > 0, '互换发言人后仍在使用同一构图')
    for (const view of [question,answer]) {
      for (const seat of [left,right]) {
        const x = seat.x - view.targetX
        const z = seat.z - view.targetZ
        const depth = view.radius - x*Math.sin(view.azimuth) - z*Math.cos(view.azimuth)
        const offset = x*Math.cos(view.azimuth) - z*Math.sin(view.azimuth)
        assert.ok(Math.abs(offset)+.25 < depth*aspect*Math.tan(view.fov*Math.PI/360), '双人镜头裁掉了对话者')
      }
    }
  })
}

test('圆桌卡片沿用液态玻璃的背景和折射效果', () => {
  const css = readFileSync(new URL('../src/style.css',import.meta.url),'utf8')
  assert.match(css,/filter:\s*url\(#glass-distortion\)/)
  for (const [,selectors,body] of css.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (!/\.(?:meeting-bottom-dock|role-inspector-drawer|setup-guided-sheet|mobile-bottom-nav|workspace-topbar)\b/.test(selectors)) continue
    if (!selectors.includes('.liquid-glass-') && !selectors.includes('::before')) continue
    if (selectors.includes('::before')) assert.doesNotMatch(body,/content:\s*none/,selectors)
    assert.doesNotMatch(body,/backdrop-filter:\s*none|background(?:-color)?:\s*(?:white|#fff\b|rgba\([^)]*,\s*0?\.[89]\d*\))/,selectors)
  }
})
