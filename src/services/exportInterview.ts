import { Capacitor } from '@capacitor/core'
import { Directory, Encoding, Filesystem } from '@capacitor/filesystem'
import { Share } from '@capacitor/share'
import type { Evidence, InterviewExport, Recommendation, SessionResult, SessionSnapshot } from '../domain/interview'
import { FEEDBACK_DIMENSIONS, type SessionFeedback } from './feedback'
import type { OrchestratorTrace } from './live'
import { getRoleTheme } from './roleTheme'

const folder = 'exports'
const expirationMs = 24 * 60 * 60 * 1000

export class ExportFileError extends Error {}

export interface MarkdownExportInput {
  title: string
  mode: 'live' | 'replay' | 'local'
  snapshot: SessionSnapshot
  result: SessionResult
  evidence: Evidence[]
  orchestratorTrace?: OrchestratorTrace | null
  feedback?: SessionFeedback | null
}

function gradeLabel(grade: number): string {
  return ['大一', '大二', '大三', '大四', '研一'][Math.max(0, Math.min(4, grade - 1))] ?? `第 ${grade} 年`
}

function modeLabel(mode: 'live' | 'replay' | 'local'): string {
  if (mode === 'live') return '实时服务'
  if (mode === 'replay') return '精选演示'
  return '本地模拟'
}

function kindLabel(kind: Recommendation['kind']): string {
  if (kind === 'fact') return '客观事实依据'
  if (kind === 'model_inference') return '综合画像推演'
  return '导师专业观点'
}

function formatIso(iso?: string): string {
  const date = iso ? new Date(iso) : new Date()
  if (Number.isNaN(date.getTime())) return new Date().toLocaleString('zh-CN')
  return date.toLocaleString('zh-CN', { hour12: false })
}

export function buildInterviewMarkdown(input: MarkdownExportInput): string {
  const { title, mode, snapshot, result, evidence, orchestratorTrace, feedback } = input
  const lines: string[] = []
  const roleMap = new Map(snapshot.roles.map((r) => [r.id, r]))
  const teachers = snapshot.roles.filter((r) => r.type === 'teacher')
  const turnRoundMap = new Map(snapshot.turns.map((t) => [t.id, t.round ?? t.seq]))

  // Build ordered evidence list merging result.evidenceIndex and provided pool
  const evidenceMap = new Map<string, Evidence>()
  for (const item of result.evidenceIndex) evidenceMap.set(item.id, item)
  for (const item of evidence) {
    const existing = evidenceMap.get(item.id)
    if (!existing || (!existing.excerpt && item.excerpt) || (!existing.sourceUrl && item.sourceUrl)) {
      evidenceMap.set(item.id, item)
    }
  }
  const orderedEvidence = [...evidenceMap.values()]
  const evidenceNumberMap = new Map(orderedEvidence.map((item, idx) => [item.id, idx + 1]))

  const rounds = snapshot.progress.completedRounds ?? snapshot.turns.length

  lines.push(`# ${title || '智晤圆桌 · 结案报告'}`)
  lines.push('')
  lines.push(`> 导出时间：${formatIso()} ｜ 运行模式：${modeLabel(mode)} ｜ 讨论轮次：${rounds} 轮 ｜ 参与导师：${teachers.length} 位 ｜ RAG 依据：${orderedEvidence.length} 份`)
  lines.push('')

  // 1. Student Profile & Goal
  lines.push('## 一、学生画像与核心议题')
  lines.push('')
  lines.push(`- **核心议题**：${snapshot.config.goal}`)
  lines.push(`- **专业与年级**：${snapshot.config.major} · ${gradeLabel(snapshot.config.grade)}`)
  const effHours = result.effectiveConstraints?.weeklyHours ?? snapshot.config.weeklyHours
  const hoursOverridden = Boolean(
    result.effectiveConstraints?.hoursOverridden ||
    (result.effectiveConstraints?.weeklyHours !== undefined && result.effectiveConstraints.weeklyHours !== snapshot.config.weeklyHours),
  )
  lines.push(`- **每周可投入时长**：${effHours} 小时${hoursOverridden ? '（已按追问更新）' : ''}`)
  if (snapshot.config.courses?.length) {
    lines.push(`- **已修核心课程**：${snapshot.config.courses.join('、')}`)
  }
  if (snapshot.config.background) {
    lines.push(`- **个人背景**：${snapshot.config.background}`)
  }
  const excludedRes = (result.effectiveConstraints?.excludedResources ?? [])
    .map((r) => r.trim())
    .filter(Boolean)
    .map((r) => (/^(?:无|没有|不能|零|禁用)/.test(r) ? r : `无${r}`))
  const extraCons = (result.effectiveConstraints?.extraConstraints ?? []).map((c) => c.trim()).filter(Boolean)
  const rawCons = Array.from(new Set([...excludedRes, ...extraCons, ...(snapshot.config.constraints ?? [])]))
  const finalCons = hoursOverridden
    ? rawCons.filter((c) => !/(?:每周\s*(?:仅|约|只有|最多|不超过)?\s*\d+(?:\.\d+)?\s*(?:小时|h)|(?:\d+(?:\.\d+)?)\s*(?:小时|h)\s*\/\s*周)/i.test(c))
    : rawCons
  if (finalCons.length) {
    lines.push(`- **现实约束**：`)
    for (const c of finalCons) lines.push(`  - ${c}`)
  }
  lines.push('')

  // 2. Multi-Teacher Perspectives
  lines.push('## 二、多导师立场分工与视角对比')
  lines.push('')
  for (const teacher of teachers) {
    const theme = getRoleTheme(teacher.id, teacher.name, teacher.expertise)
    const teacherTurns = snapshot.turns.filter((t) => t.roleId === teacher.id)
    const teacherRecs = result.recommendations.filter((r) => r.roleId === teacher.id)
    lines.push(`### ${teacher.name}（${theme.stanceTag}）`)
    lines.push(`- **核心切入视角**：${theme.angle}`)
    lines.push(`- **专业边界**：${teacher.knowledgeBoundary}`)
    lines.push(`- **本场贡献**：发言 ${teacherTurns.length} 次 · 输出建议 ${teacherRecs.length} 条`)
    if (teacherRecs[0]) {
      lines.push(`- **代表观点**：${teacherRecs[0].text}`)
    }
    lines.push('')
  }

  // 3. Roundtable Orchestration & State Changes
  const allStateChanges = snapshot.turns.flatMap((turn) =>
    turn.stateChanges.map((sc) => ({
      round: turn.round ?? turn.seq,
      roleName: roleMap.get(sc.roleId)?.name ?? sc.roleId,
      field: sc.field,
      before: typeof sc.before === 'string' ? sc.before : JSON.stringify(sc.before),
      after: typeof sc.after === 'string' ? sc.after : JSON.stringify(sc.after),
    })),
  )

  if (orchestratorTrace || allStateChanges.length) {
    lines.push('## 三、圆桌控场与画像认知演变')
    lines.push('')
    if (orchestratorTrace) {
      lines.push(`- **调度拓扑**：${orchestratorTrace.topology}（总步数 ${orchestratorTrace.steps}，${orchestratorTrace.converged ? '已收敛' : '按轮次结束'}）`)
      if (orchestratorTrace.speakerGateLog?.length) {
        lines.push(`- **发言门控评估**：共完成 ${orchestratorTrace.speakerGateLog.length} 次举手评估波次`)
      }
      if (orchestratorTrace.emotionEscalated) {
        lines.push('- **情绪护航状态**：本场触发情绪压力护航机制')
      }
      const metrics = (orchestratorTrace.parallelBatches ?? []).filter(
        (b) => typeof b.agreement === 'number' || typeof b.distinctness === 'number',
      )
      if (metrics.length) {
        const agreements = metrics.map((m) => m.agreement).filter((v): v is number => typeof v === 'number')
        const distincts = metrics.map((m) => m.distinctness).filter((v): v is number => typeof v === 'number')
        if (agreements.length) {
          const avgAg = Math.round((agreements.reduce((a, b) => a + b, 0) / agreements.length) * 100)
          lines.push(`- **多导师共识度（Agreement）**：${avgAg}%`)
        }
        if (distincts.length) {
          const avgDist = Math.round((distincts.reduce((a, b) => a + b, 0) / distincts.length) * 100)
          lines.push(`- **观点区分度（Distinctness）**：${avgDist}%`)
        }
      }
    }
    if (allStateChanges.length) {
      lines.push('- **画像认知更新轨迹**：')
      for (const sc of allStateChanges) {
        lines.push(`  - 第 ${sc.round} 轮 · ${sc.roleName} · **${sc.field}**：${sc.before} → ${sc.after}`)
      }
    }
    lines.push('')
  }

  // 4. Recommendations by Role & Kind
  lines.push('## 四、核心行动建议（按角色与依据类型）')
  lines.push('')
  result.recommendations.forEach((rec, idx) => {
    const teacher = roleMap.get(rec.roleId)
    const theme = getRoleTheme(rec.roleId, teacher?.name, teacher?.expertise)
    const roundNum = turnRoundMap.get(rec.turnId)
    const citeRefs = rec.evidenceIds
      .map((id) => evidenceNumberMap.get(id))
      .filter((n): n is number => typeof n === 'number')
      .map((n) => `[${n}]`)
      .join(' ')

    lines.push(`### ${idx + 1}. [${kindLabel(rec.kind)}] ${teacher?.name ?? rec.roleId}（${theme.stanceTag}）`)
    lines.push('')
    lines.push(`${rec.text}${citeRefs ? ` ${citeRefs}` : ''}`)
    lines.push('')
    if (rec.conditions.length) {
      lines.push(`- **适用条件**：${rec.conditions.join('；')}`)
    }
    if (rec.pendingChecks.length) {
      lines.push(`- **执行前待核实**：${rec.pendingChecks.join('；')}`)
    }
    if (roundNum !== undefined) {
      lines.push(`- **出处对话**：第 ${roundNum} 轮`)
    }
    lines.push('')
  })

  // 5. Open Questions
  lines.push('## 五、仍待核实的行动清单')
  lines.push('')
  if (result.openQuestions.length) {
    for (const q of result.openQuestions) {
      lines.push(`- [ ] ${q}`)
    }
  } else {
    lines.push('- 暂无遗留待核实事项。')
  }
  lines.push('')

  // 6. RAG Reference Table
  lines.push('## 六、RAG 参考文献与溯源清单')
  lines.push('')
  if (orderedEvidence.length) {
    orderedEvidence.forEach((item, idx) => {
      const num = idx + 1
      const isRestrictedExport = item.status === 'restricted' || item.exportStatus === 'restricted'
      const statusText = item.status === 'available'
        ? (isRestrictedExport ? '官方可溯源（导出脱敏）' : '官方可溯源')
        : item.status === 'restricted'
          ? '授权复核中（受限合规）'
          : '待核验'
      lines.push(`**[${num}] ${item.label || item.id}**（${statusText}）`)
      if (item.locator) lines.push(`- 出处定位：${item.locator}`)
      if (item.status === 'available' && !isRestrictedExport) {
        if (item.excerpt) lines.push(`- 原文摘录：${item.excerpt}`)
        if (item.sourceUrl) lines.push(`- 权威链接：${item.sourceUrl}`)
      } else if (isRestrictedExport) {
        lines.push('- 合规说明：本条资料受授权边界保护，导出文件中已脱敏，不附原文与外链。')
      }
      lines.push('')
    })
  } else {
    lines.push('本场报告基于参与角色经验综合推演，暂未绑定外部检索条目。')
    lines.push('')
  }

  // 7. User Feedback Summary
  if (feedback && feedback.submittedAt) {
    const scores = FEEDBACK_DIMENSIONS.map((d) => feedback.ratings[d.key])
    const avg = Math.round((scores.reduce((a, b) => a + b, 0) / scores.length) * 10) / 10
    lines.push('## 七、用户评测与反馈回执')
    lines.push('')
    lines.push(`- **综合评分**：${avg} / 5.0（提交于 ${formatIso(feedback.submittedAt)}）`)
    for (const dim of FEEDBACK_DIMENSIONS) {
      lines.push(`- **${dim.label}**：${feedback.ratings[dim.key]} / 5`)
    }
    if (feedback.tags.length) {
      lines.push(`- **评价标签**：${feedback.tags.join('、')}`)
    }
    if (feedback.comment.trim()) {
      lines.push(`- **补充意见**：${feedback.comment.trim()}`)
    }
    lines.push('')
  }

  return lines.join('\n')
}

async function saveOrShareFile(
  filename: string,
  data: string,
  mimeType: string,
  dialogTitle: string,
): Promise<'downloaded' | 'shared' | 'canceled'> {
  if (!Capacitor.isNativePlatform()) {
    const url = URL.createObjectURL(new Blob([data], { type: mimeType }))
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    document.body.appendChild(link)
    link.click()
    link.remove()
    window.setTimeout(() => URL.revokeObjectURL(url), 30000)
    return 'downloaded'
  }

  let uri: string
  try {
    const written = await Filesystem.writeFile({
      path: `${folder}/${filename}`,
      directory: Directory.Cache,
      encoding: Encoding.UTF8,
      recursive: true,
      data,
    })
    uri = written.uri
  } catch {
    throw new ExportFileError('无法写入导出文件，请检查设备存储后重试。')
  }
  try {
    await Share.share({ dialogTitle, files: [uri] })
    return 'shared'
  } catch (error) {
    const message = (error as { message?: string })?.message || String(error)
    if (/cancel(?:ed|led)/i.test(message)) return 'canceled'
    throw new ExportFileError('无法打开系统分享，请重试。')
  }
}

export async function exportInterviewMarkdown(
  input: MarkdownExportInput,
): Promise<'downloaded' | 'shared' | 'canceled'> {
  const safeId = input.snapshot.id.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64)
  const filename = `zhiwu-report-${safeId}-${Date.now()}.md`
  const markdown = buildInterviewMarkdown(input)
  return saveOrShareFile(filename, markdown, 'text/markdown;charset=utf-8', '分享访谈结案报告 (Markdown)')
}

export async function shareInterview(file: InterviewExport) {
  const safeId = file.session.id.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 64)
  const name = 'zhiwu-' + safeId + '-' + Date.now() + '.json'
  const data = JSON.stringify(file, null, 2) + '\n'
  return saveOrShareFile(name, data, 'application/json;charset=utf-8', '分享访谈 JSON')
}

export async function clearExpiredExports() {
  if (!Capacitor.isNativePlatform()) return
  try {
    const { files } = await Filesystem.readdir({ path: folder, directory: Directory.Cache })
    const expired = files.filter((file) =>
      file.type === 'file' && /^zhiwu-(?:report-)?[a-zA-Z0-9_-]+-\d+\.(?:json|md)$/.test(file.name) &&
      file.mtime !== undefined && Date.now() - file.mtime > expirationMs,
    )
    await Promise.allSettled(expired.map((file) => Filesystem.deleteFile({
      path: folder + '/' + file.name, directory: Directory.Cache,
    })))
  } catch {
    // The export directory is created on demand.
  }
}
