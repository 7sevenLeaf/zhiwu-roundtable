import type { RoleSnapshot } from '../domain/interview'
import { STUDENT_PERSONAS } from './personas'

// Only a presentation hint. Never add it to the session, catalog or export.
type SeatRole = RoleSnapshot & { campusPersonaId?: string }
const studentVariants = new Set(['stu-postgrad-intern', 'stu-freshman-explore', 'stu-paper-start'])
const teacherVariants = new Set([
  'teacher-postgrad',
  'teacher-mentor',
  'T01_positioning',
  'T07_advisor',
  'T08_language',
  'T10_wellbeing',
  'AcademicPositioningAgent',
  'TopicSupervisorAgent',
])

// The session catalog reuses one student ID across the built-in personas.
export function rolesForStage(roles: RoleSnapshot[], background?: string): SeatRole[] {
  const persona = STUDENT_PERSONAS.find((p) => p.background === background)
  if (!persona) return roles
  return roles.map(role => role.type === 'student' ? { ...role, campusPersonaId: persona.id } : role)
}

export function campusModel(role: SeatRole) {
  if (role.type === 'teacher') return teacherVariants.has(role.id) ? 'teacher-f' : 'teacher-m'
  const persona = role.campusPersonaId ??
    STUDENT_PERSONAS.find(p => p.background === role.knowledgeBoundary)?.id ?? role.id
  return studentVariants.has(persona) ? 'student-f' : 'student-m'
}
