import { z } from 'zod'
import { configSchema, roleSchema } from './interview'
import type { InterviewConfig } from './interview'

const fieldRule = z.object({
  required: z.boolean(), min: z.number().optional(), max: z.number().optional(),
  minLength: z.int().nonnegative().optional(), maxLength: z.int().nonnegative().optional(),
})
const roleIds = z.array(z.string().min(1)).length(3)
export const createSchema = z.object({ caseId: z.string().min(1).optional(), config: configSchema, roleIds })
export const catalogSchema = z.object({
  presets: z.array(z.object({
    id: z.string().min(1), title: z.string().min(1), config: configSchema, roleIds,
  })),
  roles: z.array(roleSchema),
  fields: z.object({
    major: fieldRule, grade: fieldRule, goal: fieldRule, weeklyHours: fieldRule, maxTurns: fieldRule,
    courses: fieldRule.optional(), background: fieldRule.optional(), constraints: fieldRule.optional(),
  }),
})

export type Catalog = z.infer<typeof catalogSchema>
export type CreateSession = z.infer<typeof createSchema>
type FieldName = keyof InterviewConfig

export function catalogErrors(catalog: Catalog, config: InterviewConfig, selection: string[]) {
  const errors: Record<string, string> = {}
  for (const field of Object.keys(catalog.fields) as FieldName[]) {
    const rule = catalog.fields[field]
    const value = config[field]
    if (!rule) continue
    if ((value === undefined || value === '' || (Array.isArray(value) && !value.length)) && rule.required) {
      errors[field] = '请填写此项。'
    } else if (typeof value === 'number') {
      if (!Number.isFinite(value)) errors[field] = '请输入有效数字。'
      else if (rule.min !== undefined && value < rule.min) errors[field] = '须大于或等于 ' + rule.min + '。'
      else if (rule.max !== undefined && value > rule.max) errors[field] = '须小于或等于 ' + rule.max + '。'
    } else if (typeof value === 'string' || Array.isArray(value)) {
      if (rule.minLength !== undefined && value.length < rule.minLength) errors[field] = '长度至少为 ' + rule.minLength + '。'
      else if (rule.maxLength !== undefined && value.length > rule.maxLength) errors[field] = '长度不得超过 ' + rule.maxLength + '。'
    }
  }
  const [studentId, firstId, secondId] = selection
  const student = catalog.roles.find((role) => role.id === studentId && role.type === 'student')
  const first = catalog.roles.find((role) => role.id === firstId && role.type === 'teacher')
  const second = catalog.roles.find((role) => role.id === secondId && role.type === 'teacher')
  if (!student) errors.student = '请选择学生。'
  if (!first) errors.firstTeacher = '请选择第一位教师。'
  if (!second) errors.secondTeacher = '请选择第二位教师。'
  else if (first && (first.id === second.id || first.expertise.trim() === second.expertise.trim())) {
    errors.secondTeacher = '请选择专长与第一位教师不同的教师。'
  }
  return errors
}
