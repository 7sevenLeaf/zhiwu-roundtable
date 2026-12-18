import test from 'node:test'
import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import { conversationShot, roomView } from '../src/components/seminar/camera.ts'
import { speechParts } from '../src/domain/speech.ts'
import { configSchema, evidenceSchema, resultSchema, sessionSchema } from '../src/domain/interview.ts'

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

test('Live 7 大联调契约：深度/思考摘要/highlightSpans/暂停追问与扩展预算校验通过', () => {
  const cfg = configSchema.parse({
    major: '软件工程',
    grade: 2,
    goal: '每周 8 小时在科研与工程之间做决策',
    weeklyHours: 8,
    maxTurns: 6,
    depth: 'standard',
    adaptiveConvergence: true,
    modelProvider: 'qwen_local_small',
    enableThinking: true,
  })
  assert.equal(cfg.depth, 'standard')
  assert.equal(cfg.enableThinking, true)

  const roles = [
    { id: 'stu-default', type: 'student', name: '本科生', expertise: '软工大二', knowledgeBoundary: '本人条件' },
    { id: 'AcademicPositioningAgent', type: 'teacher', name: '院校与专业定位导师', expertise: '择校定位', knowledgeBoundary: '不编造分数线' },
    { id: 'CompetencyCoachingAgent', type: 'teacher', name: '能力教练导师', expertise: '科研复现', knowledgeBoundary: '聚焦基线验证' },
  ]
  const baseSnap = sessionSchema.parse({
    schemaVersion: '1.0',
    id: 'rt-fusion-test',
    mode: 'live',
    status: 'running',
    paused: true,
    pausedAt: '2026-12-17T12:00:00Z',
    version: 2,
    stage: 'turn',
    config: { major: '软件工程', grade: 2, goal: '科研与工程权衡', weeklyHours: 8, maxTurns: 4 },
    roles,
    progress: { currentTopic: '明确诉求', coveredTopics: ['明确诉求'], openQuestions: ['时间占比？'], remainingTurns: 3 },
    turns: [{
      id: 't1',
      seq: 1,
      roleId: 'stu-default',
      topic: '明确诉求',
      text: '每周 8 小时，想在科研和工程之间选。',
      highlightSpans: [{ text: '每周 8 小时', start: 0, end: 7, kind: 'metric' }],
      thinkingSummary: '学生陈述约束条件。',
      decision: { action: 'open', reason: '开场陈述', evidenceIds: [] },
      progressAfter: { currentTopic: '明确诉求', coveredTopics: ['明确诉求'], openQuestions: ['时间占比？'], remainingTurns: 3 },
      stateChanges: [],
    }],
    endReason: null,
    failure: null,
  })
  assert.equal(baseSnap.paused, true)
  assert.equal(baseSnap.turns[0].highlightSpans?.[0].text, '每周 8 小时')

  const afterFollowup = sessionSchema.parse({
    ...baseSnap,
    paused: false,
    pausedAt: null,
    version: 4,
    status: 'completed',
    stage: 'done',
    endReason: 'topics_resolved',
    convergenceNote: '导师已结合最新追问约束给出可执行清单。',
    config: { ...baseSnap.config, maxTurns: 6 },
    progress: { currentTopic: '行动收敛', coveredTopics: ['明确诉求', '行动收敛'], openQuestions: ['核对最新官网'], remainingTurns: 4 },
    turns: [
      { ...baseSnap.turns[0], progressAfter: { ...baseSnap.turns[0].progressAfter, remainingTurns: 5 } },
      {
        id: 't2',
        seq: 2,
        roleId: 'CompetencyCoachingAgent',
        topic: '行动收敛',
        text: '建议先完成 2 周基线复现并记录日志。',
        highlightSpans: [{ text: '先完成 2 周基线复现', kind: 'action' }],
        thinkingSummary: '结合每周 8 小时约束评估科研入门路径。',
        decision: { action: 'supplement', reason: '指定导师回应追问', evidenceIds: ['ev-1'] },
        progressAfter: { currentTopic: '行动收敛', coveredTopics: ['明确诉求', '行动收敛'], openQuestions: ['核对最新官网'], remainingTurns: 4 },
        stateChanges: [],
      },
    ],
  })
  assert.equal(afterFollowup.convergenceNote, '导师已结合最新追问约束给出可执行清单。')

  const res = resultSchema.parse({
    sessionId: 'rt-fusion-test',
    headline: '建议先完成 2 周基线复现',
    highlightSpans: [{ text: '2 周基线复现', kind: 'action' }],
    reportSummary: { coreThesis: '先低成本验证科研适配度', verifiedEvidenceCount: 0, pendingEvidenceCount: 1 },
    effectiveConstraints: {
      weeklyHours: 4,
      excludedResources: ['实验室'],
      extraConstraints: ['仅周末可用'],
      hoursOverridden: true,
    },
    recommendations: [{
      id: 'rec-1',
      roleId: 'CompetencyCoachingAgent',
      turnId: 't2',
      text: '建议先完成 2 周基线复现并记录日志。',
      highlightSpans: [{ text: '2 周基线复现', kind: 'action' }],
      conditions: ['每周 4 小时', '无实验室'],
      kind: 'role_opinion',
      evidenceIds: ['ev-1'],
      pendingChecks: ['核对最新官网'],
    }],
    openQuestions: ['核对最新官网'],
    evidenceIndex: [evidenceSchema.parse({ id: 'ev-1', status: 'pending', label: '待核实来源' })],
  })
  assert.equal(res.recommendations[0].highlightSpans?.[0].text, '2 周基线复现')
  assert.equal(res.effectiveConstraints?.weeklyHours, 4)
  assert.equal(res.effectiveConstraints?.hoursOverridden, true)

  // Verify all 7 backend integration hooks & non-phone-frame entry are wired
  const liveSrc = readFileSync(new URL('../src/services/live.ts', import.meta.url), 'utf8')
  const setupSrc = readFileSync(new URL('../src/features/setup/SetupPage.vue', import.meta.url), 'utf8')
  const interviewSrc = readFileSync(new URL('../src/features/interview/InterviewPage.vue', import.meta.url), 'utf8')
  const mainSrc = readFileSync(new URL('../src/main.ts', import.meta.url), 'utf8')
  for (const endpoint of [
    '/models',
    '/personas/match',
    '/recommendations/teachers',
    '/recommendations/questions',
    '/pause',
    '/followup',
    '/resume',
  ]) {
    assert.ok(liveSrc.includes(endpoint), `live.ts 缺少后端联调接口：${endpoint}`)
  }
  assert.ok(setupSrc.includes('listLiveModels') && setupSrc.includes('matchLivePersonas') && setupSrc.includes('recommendLiveTeachers') && setupSrc.includes('recommendLiveQuestions'))
  assert.ok(interviewSrc.includes('handleLivePause') && interviewSrc.includes('handleLiveResume') && interviewSrc.includes('highlightSpans'))
  assert.match(mainSrc, /get\('view'\) === 'desktop'/, '桌面模式应有独立入口')
  assert.match(mainSrc, /!projection && innerWidth > 480/, '桌面模式不得套用手机预览框')

  // Regression guards for #50 E2E findings:
  // 1) EvidenceDialog must teleport to body & sit above topbar (z-index >= 2000)
  const evDialogSrc = readFileSync(new URL('../src/components/EvidenceDialog.vue', import.meta.url), 'utf8')
  const ragCssSrc = readFileSync(new URL('../src/styles/result-rag.css', import.meta.url), 'utf8')
  assert.ok(evDialogSrc.includes('<Teleport to="body">'), 'EvidenceDialog 必须 Teleport 到 body')
  assert.match(ragCssSrc, /dialog\.evidence-dialog\.rag-dialog\s*\{[^}]*z-index:\s*2000/, 'EvidenceDialog 必须高于顶栏 z-index')

  // 2) SpeechBlocks container & parts must enforce overflow-wrap & max-width: 100%
  const ivCssSrc = readFileSync(new URL('../src/styles/interview-stage.css', import.meta.url), 'utf8')
  assert.match(ivCssSrc, /\.iv-turn-blocks\s+\.speech-part\s*\{[^}]*overflow-wrap:\s*anywhere/, 'SpeechBlocks 必须防止横向溢出')
  assert.match(ivCssSrc, /\.iv-turn-blocks\s+\.speech-part\s*\{[^}]*max-width:\s*100%/, 'SpeechBlocks 宽度不得越界')

  // 3) formatServerModelShort must strip org prefix & -Instruct without mid-token truncation
  const smSrc = readFileSync(new URL('../src/services/serverMode.ts', import.meta.url), 'utf8')
  assert.ok(smSrc.includes("raw.slice(raw.lastIndexOf('/') + 1)"), '模型短名应去除组织前缀')
  assert.ok(smSrc.includes('instruct'), '模型短名应去除 -Instruct 后缀')

  // 4) Regression guards for #53: F5 reload persistence, no .slice(0, 18) mid-word cut, nowrap default tag
  const liveStorageSrc = readFileSync(new URL('../src/services/liveStorage.ts', import.meta.url), 'utf8')
  const resultSrc = readFileSync(new URL('../src/features/result/ResultPage.vue', import.meta.url), 'utf8')
  const useLiveSrc = readFileSync(new URL('../src/features/interview/useLiveInterview.ts', import.meta.url), 'utf8')
  const personasSrc = readFileSync(new URL('../src/services/personas.ts', import.meta.url), 'utf8')
  const setupCssSrc = readFileSync(new URL('../src/styles/setup-persona.css', import.meta.url), 'utf8')
  assert.ok(liveStorageSrc.includes('sessionStorage'), 'Web 刷新后需保留本会话访问凭据')
  assert.ok(resultSrc.includes('probeLiveBaseUrl') && useLiveSrc.includes('probeLiveBaseUrl'), 'Live 页刷新需自动探测并恢复连接')
  assert.ok(!personasSrc.includes('.slice(0, 18)'), '禁止对学生背景做硬切 18 字符半词截断')
  assert.match(setupCssSrc, /\.sp-model-default-tag\s*\{[^}]*white-space:\s*nowrap/, '模型「默认」徽章禁止折行')

  // 5) Regression guards for #57: mobile fullscreen sheet & role drawer must Teleport above topbar/bottom nav
  assert.ok(interviewSrc.includes('<Teleport to="body" :disabled="isDesktop">'), '手机全屏对话抽屉必须 Teleport 脱离主层叠上下文')
  assert.match(ivCssSrc, /\.iv-workbench\.is-mobile-sheet\s*\{[^}]*z-index:\s*120/, '手机全屏对话抽屉 z-index 必须高于顶栏与底栏')
})
