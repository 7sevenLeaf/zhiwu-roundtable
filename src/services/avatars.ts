import type { RoleSnapshot } from '../domain/interview'
import student from '../assets/avatars/student.png'
import student2 from '../assets/avatars/student-2.jpg'
import student3 from '../assets/avatars/student-3.jpg'
import student4 from '../assets/avatars/student-4.jpg'
import teacherResearch from '../assets/avatars/teacher-research.png'
import teacherEngineering from '../assets/avatars/teacher-engineering.png'
import teacherPostgrad from '../assets/avatars/teacher-postgrad.png'
import teacherCareer from '../assets/avatars/teacher-career.png'
import teacherMentor from '../assets/avatars/teacher-mentor.jpg'

export const STUDENT_PORTRAITS = [
  student,
  student2,
  student3,
  student4,
  teacherCareer,
  student2,
]

const byRoleId: Record<string, string> = {
  stu: student,
  'stu-default': student,
  res: teacherResearch,
  'teacher-research': teacherResearch,
  eng: teacherEngineering,
  'teacher-engineering': teacherEngineering,
  'teacher-postgrad': teacherPostgrad,
  'teacher-career': teacherCareer,
  T01_positioning: teacherPostgrad,
  T02_recommendation: teacherMentor,
  T03_exam: teacherEngineering,
  T04_cross: teacherCareer,
  T05_research: teacherResearch,
  T06_interview: teacherMentor,
  T07_advisor: teacherPostgrad,
  T08_phd: teacherResearch,
  T09_career: teacherCareer,
  T10_wellbeing: student4,
  AcademicPositioningAgent: teacherPostgrad,
  PathwayStrategyAgent: teacherEngineering,
  CompetencyCoachingAgent: teacherResearch,
  TopicSupervisorAgent: teacherMentor,
}

export function studentPersonaAvatar(index: number) {
  return STUDENT_PORTRAITS[index % STUDENT_PORTRAITS.length]
}

// 实时目录下发的新角色没有本地画像时回退到文字头像。
export function avatarImage(role: RoleSnapshot | undefined) {
  return role ? byRoleId[role.id] : undefined
}
